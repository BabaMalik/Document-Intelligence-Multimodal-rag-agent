import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.dependencies import init_resources, shutdown_resources
from app.api.middleware import ErrorHandlerMiddleware
from app.api.routes import health, ingest, query, evaluate

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for resource initialization and cleanup."""
    logger.info("Starting Multimodal RAG Agent...")
    await init_resources()
    logger.info("Resources initialized successfully")
    yield
    logger.info("Shutting down...")
    await shutdown_resources()


app = FastAPI(
    title="Multimodal RAG Agent for Document Intelligence",
    description="Query unstructured PDFs containing text, tables, and charts using natural language",
    version="0.1.0",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(ErrorHandlerMiddleware)

# Register routes
app.include_router(health.router)
app.include_router(ingest.router, prefix="/api/v1")
app.include_router(query.router, prefix="/api/v1")
app.include_router(evaluate.router, prefix="/api/v1")
