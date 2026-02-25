from pydantic import BaseModel, Field


class IngestionResponse(BaseModel):
    doc_id: str
    filename: str
    text_chunks: int
    table_chunks: int
    image_chunks: int
    total_pages: int
    status: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language question")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of results to return")
    include_evaluation: bool = Field(
        default=False, description="Run RAGAS evaluation on the response"
    )


class SourceReference(BaseModel):
    content: str
    source_type: str  # "text" | "table" | "image"
    page: int | None = None
    source_file: str | None = None
    score: float | None = None


class QueryResponse(BaseModel):
    query_id: str
    answer: str
    sources: list[SourceReference]
    evaluation: dict | None = None


class EvaluationResult(BaseModel):
    query_id: str
    question: str
    faithfulness: float | None = None
    answer_relevancy: float | None = None


class EvaluationSummary(BaseModel):
    total_queries: int
    avg_faithfulness: float | None = None
    avg_answer_relevancy: float | None = None
