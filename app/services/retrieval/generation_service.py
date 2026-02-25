import logging

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a document intelligence assistant. Answer the user's question
based ONLY on the provided context. If the context does not contain enough information
to answer the question, say so explicitly — do not make up information.

Rules:
1. Cite your sources using [Source N] notation matching the source numbers in the context.
2. If the context includes table data, reference specific values and column names.
3. If the context includes image descriptions, reference what the image shows.
4. Be concise and factual. Provide a direct answer first, then supporting details.
5. If multiple sources support an answer, cite all relevant ones."""


class GenerationService:
    """Generates answers using GPT-4o with citation-aware prompting."""

    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "Context:\n{context}\n\nQuestion: {question}"),
            ]
        )
        self.chain = self.prompt | self.llm

    async def generate(self, question: str, context: str) -> str:
        """Generate an answer based on the provided context.

        Args:
            question: The user's natural language question
            context: Assembled context with numbered sources

        Returns:
            Generated answer text with source citations
        """
        logger.info(f"Generating answer for: {question[:100]}...")

        response = await self.chain.ainvoke(
            {"context": context, "question": question}
        )

        answer = response.content
        logger.info(f"Generated answer ({len(answer)} chars)")
        return answer
