import pytest
from langchain_core.documents import Document

from app.services.retrieval.multi_collection_retriever import MultiCollectionRetriever


class TestReciprocalRankFusion:
    """Tests for the RRF fusion algorithm."""

    def test_single_result_set(self):
        """Single result set should preserve original ordering."""
        doc_a = Document(page_content="Document A", metadata={})
        doc_b = Document(page_content="Document B", metadata={})

        result_sets = [[(doc_a, 0.9), (doc_b, 0.7)]]

        retriever = MultiCollectionRetriever.__new__(MultiCollectionRetriever)
        fused = retriever._reciprocal_rank_fusion(result_sets, k=60)

        assert len(fused) == 2
        assert fused[0].page_content == "Document A"
        assert fused[1].page_content == "Document B"

    def test_multiple_result_sets_boosts_shared_docs(self):
        """Documents appearing in multiple lists should rank higher."""
        doc_shared = Document(page_content="Shared document", metadata={})
        doc_only_text = Document(page_content="Only in text", metadata={})
        doc_only_table = Document(page_content="Only in table", metadata={})

        # Shared doc appears in both lists (rank 1 in each)
        text_results = [(doc_shared, 0.9), (doc_only_text, 0.5)]
        table_results = [(doc_shared, 0.8), (doc_only_table, 0.4)]

        retriever = MultiCollectionRetriever.__new__(MultiCollectionRetriever)
        fused = retriever._reciprocal_rank_fusion([text_results, table_results], k=60)

        # Shared document should be first (appears in both lists)
        assert fused[0].page_content == "Shared document"

    def test_empty_result_sets(self):
        """Empty result sets should return empty list."""
        retriever = MultiCollectionRetriever.__new__(MultiCollectionRetriever)
        fused = retriever._reciprocal_rank_fusion([], k=60)
        assert fused == []

    def test_rrf_score_assigned(self):
        """Each fused document should have an rrf_score in metadata."""
        doc = Document(page_content="Test doc", metadata={})
        result_sets = [[(doc, 0.9)]]

        retriever = MultiCollectionRetriever.__new__(MultiCollectionRetriever)
        fused = retriever._reciprocal_rank_fusion(result_sets, k=60)

        assert "rrf_score" in fused[0].metadata
        assert fused[0].metadata["rrf_score"] > 0

    def test_three_result_sets_fusion(self):
        """Fusion across three collections should work correctly."""
        doc1 = Document(page_content="Doc in all three", metadata={})
        doc2 = Document(page_content="Doc in two lists", metadata={})
        doc3 = Document(page_content="Doc in one list", metadata={})

        text_results = [(doc1, 0.9), (doc2, 0.7)]
        table_results = [(doc1, 0.8), (doc2, 0.6)]
        image_results = [(doc1, 0.7), (doc3, 0.5)]

        retriever = MultiCollectionRetriever.__new__(MultiCollectionRetriever)
        fused = retriever._reciprocal_rank_fusion(
            [text_results, table_results, image_results], k=60
        )

        # Doc in all three should rank highest
        assert fused[0].page_content == "Doc in all three"
        # Doc in two should rank second
        assert fused[1].page_content == "Doc in two lists"
