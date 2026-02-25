import logging
from collections import defaultdict

from langchain_core.documents import Document

from app.services.embedding.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class MultiCollectionRetriever:
    """Searches all three ChromaDB collections and fuses results using
    Reciprocal Rank Fusion (RRF).

    RRF is rank-based (not score-based), which handles score
    incomparability across different collections.
    """

    def __init__(
        self,
        vector_store_manager: VectorStoreManager,
        top_k_per_collection: int = 5,
        top_k_final: int = 10,
    ):
        self.vsm = vector_store_manager
        self.top_k_per_collection = top_k_per_collection
        self.top_k_final = top_k_final

    def retrieve(self, query: str) -> list[Document]:
        """Search all collections and return fused, ranked results.

        1. Search text, table, and image collections independently
        2. Apply Reciprocal Rank Fusion across result sets
        3. Return top_k_final documents
        """
        result_sets = []

        # Search each collection
        for store_name, store in [
            ("text", self.vsm.text_store),
            ("table", self.vsm.table_store),
            ("image", self.vsm.image_store),
        ]:
            try:
                results = store.similarity_search_with_score(
                    query, k=self.top_k_per_collection
                )
                if results:
                    # Tag each result with its source collection
                    for doc, score in results:
                        doc.metadata["retrieval_source"] = store_name
                        doc.metadata["retrieval_score"] = score
                    result_sets.append(results)
                    logger.debug(f"{store_name}: {len(results)} results")
            except Exception as e:
                logger.warning(f"Search failed for {store_name}: {e}")

        if not result_sets:
            logger.warning("No results from any collection")
            return []

        # Fuse results using RRF
        fused = self._reciprocal_rank_fusion(result_sets)
        return fused[: self.top_k_final]

    def _reciprocal_rank_fusion(
        self,
        result_sets: list[list[tuple[Document, float]]],
        k: int = 60,
    ) -> list[Document]:
        """Merge multiple ranked result sets using Reciprocal Rank Fusion.

        For each document across all result sets:
          rrf_score = sum(1 / (k + rank)) for each list containing the doc

        Args:
            result_sets: List of result sets, each containing (Document, score) tuples
            k: RRF constant (default 60, standard value from the original paper)

        Returns:
            Documents sorted by RRF score descending
        """
        # Use page_content as dedup key since metadata may differ
        doc_scores: dict[str, float] = defaultdict(float)
        doc_map: dict[str, Document] = {}

        for result_set in result_sets:
            for rank, (doc, _score) in enumerate(result_set):
                # Create a content-based key for deduplication
                content_key = doc.page_content[:200]  # First 200 chars as key
                doc_scores[content_key] += 1.0 / (k + rank + 1)
                doc_map[content_key] = doc

        # Sort by RRF score
        sorted_keys = sorted(doc_scores.keys(), key=lambda x: doc_scores[x], reverse=True)

        results = []
        for key in sorted_keys:
            doc = doc_map[key]
            doc.metadata["rrf_score"] = doc_scores[key]
            results.append(doc)

        logger.info(f"RRF fusion: {len(results)} unique documents from {len(result_sets)} collections")
        return results
