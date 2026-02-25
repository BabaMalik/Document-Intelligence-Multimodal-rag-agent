import asyncio
import logging

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.core.dependencies import get_chroma_client, get_embeddings, get_llm
from app.models.schemas import QueryRequest, QueryResponse
from app.services.embedding.vector_store import VectorStoreManager
from app.services.retrieval.multi_collection_retriever import MultiCollectionRetriever
from app.services.retrieval.parent_retriever import ParentDocumentLookup
from app.services.retrieval.context_assembler import ContextAssembler
from app.services.retrieval.generation_service import GenerationService
from app.services.retrieval.query_pipeline import QueryPipeline

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])


def _build_query_pipeline() -> QueryPipeline:
    """Build the query pipeline with current dependencies."""
    vsm = VectorStoreManager(
        chroma_client=get_chroma_client(),
        embedding_function=get_embeddings(),
        sqlite_url=settings.sqlite_url,
    )

    multi_retriever = MultiCollectionRetriever(
        vector_store_manager=vsm,
        top_k_per_collection=settings.top_k_per_collection,
        top_k_final=settings.top_k_final,
    )

    parent_lookup = ParentDocumentLookup(doc_store=vsm.doc_store)
    context_assembler = ContextAssembler()
    generation_service = GenerationService(llm=get_llm())

    return QueryPipeline(
        multi_retriever=multi_retriever,
        parent_lookup=parent_lookup,
        context_assembler=context_assembler,
        generation_service=generation_service,
    )


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Query ingested documents with a natural language question.

    Returns an answer with source citations and optional RAGAS evaluation.
    """
    try:
        pipeline = _build_query_pipeline()
        result = await pipeline.execute(request.question, top_k=request.top_k)

        # Run RAGAS evaluation as background task if requested
        if request.include_evaluation:
            contexts = pipeline.get_last_contexts()
            asyncio.create_task(
                _run_evaluation(
                    result.query_id,
                    request.question,
                    result.answer,
                    contexts,
                )
            )

        return result

    except Exception as e:
        logger.error(f"Query failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


async def _run_evaluation(query_id: str, question: str, answer: str, contexts: list[str]):
    """Run RAGAS evaluation as a background task."""
    try:
        from app.services.evaluation.ragas_evaluator import RAGASEvaluator
        from app.services.evaluation.eval_store import EvaluationStore
        from app.core.dependencies import get_openai_async

        evaluator = RAGASEvaluator(client=get_openai_async())
        scores = await evaluator.evaluate(question, answer, contexts)

        eval_store = EvaluationStore(db_url=settings.sqlite_url)
        eval_store.save(
            query_id=query_id,
            question=question,
            answer=answer,
            faithfulness=scores.get("faithfulness"),
            answer_relevancy=scores.get("answer_relevancy"),
        )

        logger.info(f"Evaluation saved for query_id={query_id}: {scores}")
    except Exception as e:
        logger.error(f"Evaluation failed for query_id={query_id}: {e}", exc_info=True)
