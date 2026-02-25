import os
import tempfile

import pytest
from langchain_core.documents import Document
from langchain_community.storage.sql import SQLStore

from app.services.embedding.vector_store import DocumentStoreWrapper


class TestDocumentStoreWrapper:
    """Tests for Document <-> bytes serialization bridge."""

    @pytest.fixture
    def wrapper(self, tmp_path):
        """Create a DocumentStoreWrapper with a temp SQLite DB."""
        db_url = f"sqlite:///{tmp_path}/test.db"
        sql_store = SQLStore(namespace="test", db_url=db_url)
        return DocumentStoreWrapper(sql_store)

    def test_mset_and_mget_roundtrip(self, wrapper):
        """Documents should survive serialization round-trip."""
        doc = Document(
            page_content="Test content",
            metadata={"source": "test.pdf", "page": 1, "type": "text"},
        )

        wrapper.mset([("key1", doc)])
        results = wrapper.mget(["key1"])

        assert len(results) == 1
        assert results[0] is not None
        assert results[0].page_content == "Test content"
        assert results[0].metadata["source"] == "test.pdf"
        assert results[0].metadata["page"] == 1

    def test_mget_missing_key_returns_none(self, wrapper):
        """Missing keys should return None."""
        results = wrapper.mget(["nonexistent"])
        assert results == [None]

    def test_multiple_documents(self, wrapper):
        """Multiple documents should be stored and retrieved correctly."""
        docs = [
            ("id1", Document(page_content="First", metadata={"idx": 1})),
            ("id2", Document(page_content="Second", metadata={"idx": 2})),
            ("id3", Document(page_content="Third", metadata={"idx": 3})),
        ]

        wrapper.mset(docs)
        results = wrapper.mget(["id1", "id2", "id3"])

        assert len(results) == 3
        assert results[0].page_content == "First"
        assert results[1].page_content == "Second"
        assert results[2].page_content == "Third"

    def test_mixed_existing_and_missing(self, wrapper):
        """Mixture of existing and missing keys should work."""
        wrapper.mset([("exists", Document(page_content="Here", metadata={}))])
        results = wrapper.mget(["exists", "missing"])

        assert results[0] is not None
        assert results[0].page_content == "Here"
        assert results[1] is None

    def test_metadata_with_nested_values(self, wrapper):
        """Metadata with various types should serialize correctly."""
        doc = Document(
            page_content="Content",
            metadata={
                "string": "value",
                "number": 42,
                "float": 3.14,
                "boolean": True,
                "list": [1, 2, 3],
            },
        )

        wrapper.mset([("key", doc)])
        result = wrapper.mget(["key"])[0]

        assert result.metadata["string"] == "value"
        assert result.metadata["number"] == 42
        assert result.metadata["float"] == 3.14
        assert result.metadata["boolean"] is True
        assert result.metadata["list"] == [1, 2, 3]
