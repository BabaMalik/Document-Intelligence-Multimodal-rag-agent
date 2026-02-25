import os
import uuid
import logging

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.core.config import settings
from app.core.dependencies import get_chroma_client, get_embeddings, get_openai_async
from app.models.schemas import IngestionResponse
from app.services.ingestion.pdf_processor import PDFProcessor
from app.services.ingestion.table_serializer import TableSerializer
from app.services.ingestion.image_summarizer import ImageSummarizer
from app.services.embedding.chunker import HierarchicalChunker
from app.services.embedding.vector_store import VectorStoreManager
from app.services.ingestion.ingestion_pipeline import IngestionPipeline

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingestion"])


@router.post("/ingest", response_model=IngestionResponse)
async def ingest_document(file: UploadFile = File(...)):
    """Upload and ingest a PDF document.

    Extracts text, tables, and images, then embeds and stores
    all content for retrieval.
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

    # Save uploaded file
    doc_id = str(uuid.uuid4())
    upload_dir = settings.upload_dir
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, f"{doc_id}.pdf")

    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    logger.info(f"Saved uploaded file to {file_path}")

    try:
        # Build the pipeline
        pdf_processor = PDFProcessor()
        chunker = HierarchicalChunker(
            parent_chunk_size=settings.parent_chunk_size,
            parent_chunk_overlap=settings.parent_chunk_overlap,
            child_chunk_size=settings.child_chunk_size,
            child_chunk_overlap=settings.child_chunk_overlap,
        )
        table_serializer = TableSerializer()
        image_summarizer = ImageSummarizer(
            client=get_openai_async(),
            model=settings.openai_model,
        )
        vsm = VectorStoreManager(
            chroma_client=get_chroma_client(),
            embedding_function=get_embeddings(),
            sqlite_url=settings.sqlite_url,
        )

        pipeline = IngestionPipeline(
            pdf_processor=pdf_processor,
            chunker=chunker,
            table_serializer=table_serializer,
            image_summarizer=image_summarizer,
            vector_store_manager=vsm,
        )

        # Run ingestion
        image_dir = os.path.join(settings.image_asset_dir, doc_id)
        result = await pipeline.ingest(file_path, image_dir, doc_id)

        return IngestionResponse(
            doc_id=result["doc_id"],
            filename=file.filename,
            text_chunks=result["text_chunks"],
            table_chunks=result["table_chunks"],
            image_chunks=result["image_chunks"],
            total_pages=result["total_pages"],
            status=result["status"],
        )

    except Exception as e:
        logger.error(f"Ingestion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
