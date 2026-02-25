import logging
import uuid

from app.services.ingestion.pdf_processor import PDFProcessor
from app.services.ingestion.table_serializer import TableSerializer
from app.services.ingestion.image_summarizer import ImageSummarizer
from app.services.embedding.chunker import HierarchicalChunker
from app.services.embedding.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates the full PDF ingestion flow:
    extract -> chunk -> embed -> store
    """

    def __init__(
        self,
        pdf_processor: PDFProcessor,
        chunker: HierarchicalChunker,
        table_serializer: TableSerializer,
        image_summarizer: ImageSummarizer,
        vector_store_manager: VectorStoreManager,
    ):
        self.pdf_processor = pdf_processor
        self.chunker = chunker
        self.table_serializer = table_serializer
        self.image_summarizer = image_summarizer
        self.vsm = vector_store_manager

    async def ingest(self, pdf_path: str, image_output_dir: str, doc_id: str | None = None) -> dict:
        """Ingest a PDF document end-to-end.

        1. Extract text, tables, and images from PDF
        2. Chunk text with parent-child hierarchy
        3. Serialize tables to searchable text
        4. Summarize images with GPT-4o Vision
        5. Embed and store all chunks in ChromaDB + SQLite

        Returns ingestion summary with chunk counts.
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())

        logger.info(f"Starting ingestion for {pdf_path} (doc_id={doc_id})")

        # Step 1: Extract all content
        content = self.pdf_processor.process(pdf_path, image_output_dir)

        text_parent_count = 0
        text_child_count = 0
        table_parent_count = 0
        table_child_count = 0
        image_parent_count = 0
        image_child_count = 0

        # Step 2: Process text chunks
        for page_data in content.text_by_page:
            if not page_data["markdown"].strip():
                continue

            metadata = {
                "source": content.source_filename,
                "doc_id_root": doc_id,
                "page": page_data["page"],
            }

            parents, children = self.chunker.chunk_text(page_data["markdown"], metadata)
            if parents:
                self.vsm.add_text_documents(parents, children)
                text_parent_count += len(parents)
                text_child_count += len(children)

        # Step 3: Process tables
        for table_data in content.tables:
            # Create searchable text from table
            nl_text = self.table_serializer.to_natural_language(
                table_data["dataframe"], caption=f"Page {table_data['page']}"
            )
            markdown_text = table_data["markdown"]

            # Use natural language version for embedding (more searchable)
            # but keep markdown as the parent content (more readable in context)
            metadata = {
                "source": content.source_filename,
                "doc_id_root": doc_id,
                "page": table_data["page"],
                "table_index": table_data["table_index"],
                "row_count": table_data["row_count"],
                "col_count": table_data["col_count"],
            }

            # Chunk using the combined text
            combined = f"{markdown_text}\n\n{nl_text}"
            parents, children = self.chunker.chunk_table(combined, metadata)
            if parents:
                self.vsm.add_table_documents(parents, children)
                table_parent_count += len(parents)
                table_child_count += len(children)

        # Step 4: Process images
        if content.images:
            image_paths = [img["path"] for img in content.images]
            descriptions = await self.image_summarizer.summarize_batch(image_paths)

            for img_data, description in zip(content.images, descriptions):
                metadata = {
                    "source": content.source_filename,
                    "doc_id_root": doc_id,
                    "page": img_data["page"],
                    "image_path": img_data["path"],
                    "image_ext": img_data["ext"],
                }

                parents, children = self.chunker.chunk_image_description(description, metadata)
                if parents:
                    self.vsm.add_image_documents(parents, children)
                    image_parent_count += len(parents)
                    image_child_count += len(children)

        summary = {
            "doc_id": doc_id,
            "filename": content.source_filename,
            "total_pages": content.total_pages,
            "text_chunks": text_child_count,
            "table_chunks": table_child_count,
            "image_chunks": image_child_count,
            "text_parents": text_parent_count,
            "table_parents": table_parent_count,
            "image_parents": image_parent_count,
            "status": "completed",
        }

        logger.info(f"Ingestion complete: {summary}")
        return summary
