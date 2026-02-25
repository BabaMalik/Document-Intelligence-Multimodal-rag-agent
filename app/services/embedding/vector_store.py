import json
import logging

import chromadb
from langchain_chroma import Chroma
from langchain_community.storage.sql import SQLStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)


class DocumentStoreWrapper:
    """Wraps SQLStore to handle Document <-> bytes serialization.

    SQLStore stores bytes, but we need to store/retrieve LangChain
    Document objects with their page_content and metadata.
    """

    def __init__(self, sql_store: SQLStore):
        self._store = sql_store
        self._store.create_schema()

    def mset(self, pairs: list[tuple[str, Document]]):
        """Store multiple Document objects, serialized as JSON bytes."""
        serialized = [
            (
                k,
                json.dumps(
                    {"page_content": v.page_content, "metadata": v.metadata}
                ).encode("utf-8"),
            )
            for k, v in pairs
        ]
        self._store.mset(serialized)

    def mget(self, keys: list[str]) -> list[Document | None]:
        """Retrieve multiple Document objects by key."""
        raw = self._store.mget(keys)
        results = []
        for item in raw:
            if item is None:
                results.append(None)
            else:
                data = json.loads(item.decode("utf-8") if isinstance(item, bytes) else item)
                results.append(
                    Document(
                        page_content=data["page_content"],
                        metadata=data["metadata"],
                    )
                )
        return results

    def yield_keys(self, prefix=None):
        yield from self._store.yield_keys(prefix=prefix)


class VectorStoreManager:
    """Manages ChromaDB collections and SQLite document store.

    Three separate ChromaDB collections for text, table, and image chunks.
    A shared SQLite-backed document store for parent documents.
    """

    def __init__(
        self,
        chroma_client: chromadb.PersistentClient,
        embedding_function: OpenAIEmbeddings,
        sqlite_url: str,
    ):
        self.client = chroma_client
        self.embedding_function = embedding_function

        # Three modality-specific collections
        self.text_store = Chroma(
            client=chroma_client,
            collection_name="text_chunks",
            embedding_function=embedding_function,
        )
        self.table_store = Chroma(
            client=chroma_client,
            collection_name="table_chunks",
            embedding_function=embedding_function,
        )
        self.image_store = Chroma(
            client=chroma_client,
            collection_name="image_chunks",
            embedding_function=embedding_function,
        )

        # Persistent parent document store
        sql_store = SQLStore(
            namespace="parent_docs",
            db_url=sqlite_url,
        )
        self.doc_store = DocumentStoreWrapper(sql_store)

        logger.info("VectorStoreManager initialized with 3 collections")

    def add_text_documents(self, parents: list[Document], children: list[Document]):
        """Store text parents in docstore, index children in ChromaDB."""
        if parents:
            self.doc_store.mset([(p.metadata["doc_id"], p) for p in parents])
        if children:
            self.text_store.add_documents(children)
        logger.info(f"Added {len(parents)} text parents, {len(children)} text children")

    def add_table_documents(self, parents: list[Document], children: list[Document]):
        """Store table parents in docstore, index children in ChromaDB."""
        if parents:
            self.doc_store.mset([(p.metadata["doc_id"], p) for p in parents])
        if children:
            self.table_store.add_documents(children)
        logger.info(f"Added {len(parents)} table parents, {len(children)} table children")

    def add_image_documents(self, parents: list[Document], children: list[Document]):
        """Store image parents in docstore, index children in ChromaDB."""
        if parents:
            self.doc_store.mset([(p.metadata["doc_id"], p) for p in parents])
        if children:
            self.image_store.add_documents(children)
        logger.info(f"Added {len(parents)} image parents, {len(children)} image children")

    def get_collection_stats(self) -> dict:
        """Return counts for each collection."""
        return {
            "text_chunks": self.text_store._collection.count(),
            "table_chunks": self.table_store._collection.count(),
            "image_chunks": self.image_store._collection.count(),
        }
