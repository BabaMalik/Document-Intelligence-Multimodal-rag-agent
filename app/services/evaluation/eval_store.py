import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import create_engine, Column, String, Float, DateTime, Text, func
from sqlalchemy.orm import declarative_base, Session

logger = logging.getLogger(__name__)

Base = declarative_base()


class EvaluationRecord(Base):
    __tablename__ = "evaluations"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    query_id = Column(String, index=True, nullable=False)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    faithfulness = Column(Float, nullable=True)
    answer_relevancy = Column(Float, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


class EvaluationStore:
    """Persists RAGAS evaluation results to SQLite."""

    def __init__(self, db_url: str):
        self.engine = create_engine(db_url)
        Base.metadata.create_all(self.engine)

    def save(
        self,
        query_id: str,
        question: str,
        answer: str,
        faithfulness: float | None = None,
        answer_relevancy: float | None = None,
    ):
        """Save an evaluation result."""
        record = EvaluationRecord(
            query_id=query_id,
            question=question,
            answer=answer,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
        )
        with Session(self.engine) as session:
            session.add(record)
            session.commit()
        logger.info(f"Saved evaluation for query_id={query_id}")

    def get_by_query_id(self, query_id: str) -> dict | None:
        """Get evaluation result for a specific query."""
        with Session(self.engine) as session:
            record = (
                session.query(EvaluationRecord)
                .filter(EvaluationRecord.query_id == query_id)
                .first()
            )
            if not record:
                return None
            return {
                "query_id": record.query_id,
                "question": record.question,
                "faithfulness": record.faithfulness,
                "answer_relevancy": record.answer_relevancy,
                "created_at": record.created_at.isoformat() if record.created_at else None,
            }

    def get_summary(self) -> dict:
        """Get aggregate metrics across all evaluations."""
        with Session(self.engine) as session:
            total = session.query(func.count(EvaluationRecord.id)).scalar() or 0
            avg_faith = session.query(
                func.avg(EvaluationRecord.faithfulness)
            ).scalar()
            avg_rel = session.query(
                func.avg(EvaluationRecord.answer_relevancy)
            ).scalar()

            return {
                "total_queries": total,
                "avg_faithfulness": round(avg_faith, 4) if avg_faith else None,
                "avg_answer_relevancy": round(avg_rel, 4) if avg_rel else None,
            }
