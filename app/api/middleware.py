import logging
import time

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.utils.exceptions import (
    IngestionError,
    ExtractionError,
    EmbeddingError,
    RetrievalError,
    EvaluationError,
)

logger = logging.getLogger(__name__)


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """Global exception handler that converts known exceptions to structured responses."""

    async def dispatch(self, request: Request, call_next):
        start_time = time.time()

        try:
            response = await call_next(request)
            duration = time.time() - start_time
            logger.info(
                f"{request.method} {request.url.path} - {response.status_code} ({duration:.2f}s)"
            )
            return response

        except ExtractionError as e:
            logger.error(f"Extraction error: {e}", exc_info=True)
            return JSONResponse(
                status_code=422,
                content={"detail": f"PDF extraction failed: {str(e)}"},
            )

        except IngestionError as e:
            logger.error(f"Ingestion error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"detail": f"Document ingestion failed: {str(e)}"},
            )

        except EmbeddingError as e:
            logger.error(f"Embedding error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"detail": f"Embedding generation failed: {str(e)}"},
            )

        except RetrievalError as e:
            logger.error(f"Retrieval error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"detail": f"Document retrieval failed: {str(e)}"},
            )

        except EvaluationError as e:
            logger.error(f"Evaluation error: {e}", exc_info=True)
            return JSONResponse(
                status_code=500,
                content={"detail": f"Evaluation failed: {str(e)}"},
            )

        except Exception as e:
            duration = time.time() - start_time
            logger.error(
                f"{request.method} {request.url.path} - 500 ({duration:.2f}s): {e}",
                exc_info=True,
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error"},
            )
