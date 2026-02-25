class IngestionError(Exception):
    """Base exception for document ingestion errors."""
    pass


class ExtractionError(IngestionError):
    """Error during PDF content extraction."""
    pass


class EmbeddingError(Exception):
    """Error during embedding generation."""
    pass


class RetrievalError(Exception):
    """Error during document retrieval."""
    pass


class EvaluationError(Exception):
    """Error during RAGAS evaluation."""
    pass
