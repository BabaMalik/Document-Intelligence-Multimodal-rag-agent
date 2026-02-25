import logging
from collections import OrderedDict

from langchain_core.documents import Document

from app.services.embedding.vector_store import DocumentStoreWrapper

logger = logging.getLogger(__name__)


class ParentDocumentLookup:
    """Looks up parent documents for retrieved child chunks.

    Child chunks are small (for precise embedding match), but
    parent documents provide full context for LLM generation.
    """

    def __init__(self, doc_store: DocumentStoreWrapper):
        self.doc_store = doc_store

    def get_parents(self, child_docs: list[Document]) -> list[Document]:
        """Fetch parent documents for a list of child chunks.

        Deduplicates parent IDs while preserving relevance ordering
        from the child results.

        Returns parent documents in order of first child appearance.
        """
        # Collect unique parent IDs in order of first appearance
        seen_parent_ids = OrderedDict()
        for child in child_docs:
            parent_id = child.metadata.get("parent_id")
            if parent_id and parent_id not in seen_parent_ids:
                seen_parent_ids[parent_id] = child.metadata

        if not seen_parent_ids:
            logger.warning("No parent_ids found in child documents")
            return child_docs  # Fall back to children if no parents

        parent_ids = list(seen_parent_ids.keys())
        logger.info(f"Looking up {len(parent_ids)} parent documents")

        # Batch fetch from docstore
        parents = self.doc_store.mget(parent_ids)

        # Filter out None results and preserve order
        result = []
        for parent_id, parent_doc in zip(parent_ids, parents):
            if parent_doc is not None:
                # Carry over retrieval metadata from child
                child_meta = seen_parent_ids[parent_id]
                parent_doc.metadata["retrieval_source"] = child_meta.get("retrieval_source", "unknown")
                parent_doc.metadata["rrf_score"] = child_meta.get("rrf_score", 0.0)
                result.append(parent_doc)
            else:
                logger.warning(f"Parent document not found: {parent_id}")

        logger.info(f"Retrieved {len(result)} parent documents")
        return result
