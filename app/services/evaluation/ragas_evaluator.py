import asyncio
import logging

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = """Given the following question, answer, and context, evaluate whether
the answer is faithful to the context. A faithful answer only contains information that
can be verified from the context.

Question: {question}
Answer: {answer}
Context: {context}

Rate the faithfulness on a scale from 0.0 to 1.0:
- 1.0: Every claim in the answer is supported by the context
- 0.5: Some claims are supported, some are not
- 0.0: The answer contradicts or fabricates information not in the context

Respond with ONLY a number between 0.0 and 1.0."""

RELEVANCY_PROMPT = """Given the following question and answer, evaluate how relevant
the answer is to the question asked.

Question: {question}
Answer: {answer}

Rate the answer relevancy on a scale from 0.0 to 1.0:
- 1.0: The answer directly and completely addresses the question
- 0.5: The answer partially addresses the question
- 0.0: The answer is completely irrelevant to the question

Respond with ONLY a number between 0.0 and 1.0."""


class RAGASEvaluator:
    """Evaluates RAG responses for Faithfulness and Answer Relevancy.

    Uses LLM-as-judge approach inspired by the RAGAS framework.
    Runs both evaluations concurrently for efficiency.
    """

    def __init__(self, client: AsyncOpenAI, model: str = "gpt-4o-mini"):
        self.client = client
        self.model = model

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> dict:
        """Run both evaluation metrics concurrently.

        Args:
            question: The original user question
            answer: The generated answer
            contexts: List of retrieved context strings

        Returns:
            Dict with 'faithfulness' and 'answer_relevancy' scores (0.0-1.0)
        """
        faithfulness, relevancy = await asyncio.gather(
            self._score_faithfulness(question, answer, contexts),
            self._score_relevancy(question, answer),
        )

        return {
            "faithfulness": faithfulness,
            "answer_relevancy": relevancy,
        }

    async def _score_faithfulness(
        self, question: str, answer: str, contexts: list[str]
    ) -> float | None:
        """Score how faithful the answer is to the retrieved context."""
        try:
            context_str = "\n\n---\n\n".join(contexts)
            prompt = FAITHFULNESS_PROMPT.format(
                question=question, answer=answer, context=context_str
            )

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0,
            )

            score_text = response.choices[0].message.content.strip()
            score = float(score_text)
            return max(0.0, min(1.0, score))  # Clamp to [0, 1]
        except Exception as e:
            logger.error(f"Faithfulness scoring failed: {e}")
            return None

    async def _score_relevancy(self, question: str, answer: str) -> float | None:
        """Score how relevant the answer is to the question."""
        try:
            prompt = RELEVANCY_PROMPT.format(question=question, answer=answer)

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0,
            )

            score_text = response.choices[0].message.content.strip()
            score = float(score_text)
            return max(0.0, min(1.0, score))  # Clamp to [0, 1]
        except Exception as e:
            logger.error(f"Answer relevancy scoring failed: {e}")
            return None
