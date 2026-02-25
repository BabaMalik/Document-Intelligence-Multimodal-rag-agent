import logging

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.models.schemas import EvaluationResult, EvaluationSummary
from app.services.evaluation.eval_store import EvaluationStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["evaluation"])


def _get_eval_store() -> EvaluationStore:
    return EvaluationStore(db_url=settings.sqlite_url)


@router.get("/evaluations/summary", response_model=EvaluationSummary)
async def get_evaluation_summary():
    """Get aggregate RAGAS metrics across all evaluated queries."""
    store = _get_eval_store()
    summary = store.get_summary()
    return EvaluationSummary(**summary)


@router.get("/evaluations/{query_id}", response_model=EvaluationResult)
async def get_evaluation(query_id: str):
    """Get evaluation result for a specific query."""
    store = _get_eval_store()
    result = store.get_by_query_id(query_id)
    if not result:
        raise HTTPException(
            status_code=404,
            detail=f"No evaluation found for query_id={query_id}",
        )
    return EvaluationResult(**result)
