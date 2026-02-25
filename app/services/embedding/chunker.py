import uuid
import logging

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)


class HierarchicalChunker:
    """Splits documents into parent-child chunk hierarchies.

    Small child chunks are embedded for precise retrieval.
    Large parent chunks are returned for sufficient LLM context.
    Children link to parents via 'parent_id' metadata.
    """

    def __init__(
        self,
        parent_chunk_size: int = 2000,
        parent_chunk_overlap: int = 200,
        child_chunk_size: int = 400,
        child_chunk_overlap: int = 50,
    ):
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            add_start_index=True,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            add_start_index=True,
        )
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "header_1"),
                ("##", "header_2"),
                ("###", "header_3"),
            ]
        )

    def chunk_text(self, markdown_text: str, metadata: dict) -> tuple[list[Document], list[Document]]:
        """Split markdown text into parent and child chunks.

        1. Split by markdown headers to preserve document structure
        2. Apply parent splitter to each section
        3. Apply child splitter to each parent
        4. Link children to parents via parent_id

        Returns (parent_documents, child_documents)
        """
        if not markdown_text.strip():
            return [], []

        # Step 1: Split by markdown headers
        header_splits = self.markdown_splitter.split_text(markdown_text)

        parents = []
        children = []

        for section in header_splits:
            section_metadata = {**metadata}
            # Add header info to metadata
            if hasattr(section, "metadata"):
                section_metadata.update(section.metadata)

            section_text = section.page_content if hasattr(section, "page_content") else str(section)

            # Step 2: Split into parent-sized chunks
            parent_docs = self.parent_splitter.create_documents(
                texts=[section_text],
                metadatas=[section_metadata],
            )

            for parent_doc in parent_docs:
                parent_id = str(uuid.uuid4())
                parent_doc.metadata["doc_id"] = parent_id
                parent_doc.metadata["content_type"] = "text"
                parents.append(parent_doc)

                # Step 3: Split each parent into child chunks
                child_docs = self.child_splitter.create_documents(
                    texts=[parent_doc.page_content],
                    metadatas=[{**parent_doc.metadata, "parent_id": parent_id}],
                )

                for child_doc in child_docs:
                    child_doc.metadata["content_type"] = "text"
                    children.append(child_doc)

        logger.info(f"Text chunking: {len(parents)} parents, {len(children)} children")
        return parents, children

    def chunk_table(self, table_markdown: str, metadata: dict) -> tuple[list[Document], list[Document]]:
        """Chunk a table. Tables are kept whole as parent documents.

        For small tables, the table IS both parent and child.
        For very large tables, child chunks are groups of rows.

        Returns (parent_documents, child_documents)
        """
        parent_id = str(uuid.uuid4())
        table_metadata = {
            **metadata,
            "doc_id": parent_id,
            "content_type": "table",
        }

        parent_doc = Document(page_content=table_markdown, metadata=table_metadata)

        # If table is small enough, use it directly as the child chunk too
        if len(table_markdown) <= self.child_splitter._chunk_size:
            child_doc = Document(
                page_content=table_markdown,
                metadata={**table_metadata, "parent_id": parent_id},
            )
            return [parent_doc], [child_doc]

        # For large tables, split into child chunks
        child_docs = self.child_splitter.create_documents(
            texts=[table_markdown],
            metadatas=[{**table_metadata, "parent_id": parent_id}],
        )

        logger.info(f"Table chunking: 1 parent, {len(child_docs)} children")
        return [parent_doc], child_docs

    def chunk_image_description(
        self, description: str, metadata: dict
    ) -> tuple[list[Document], list[Document]]:
        """Chunk an image description. Descriptions are typically short,
        so parent and child are the same document.

        Returns (parent_documents, child_documents)
        """
        parent_id = str(uuid.uuid4())
        image_metadata = {
            **metadata,
            "doc_id": parent_id,
            "content_type": "image",
        }

        parent_doc = Document(page_content=description, metadata=image_metadata)
        child_doc = Document(
            page_content=description,
            metadata={**image_metadata, "parent_id": parent_id},
        )

        return [parent_doc], [child_doc]
