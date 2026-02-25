import pytest

from app.services.embedding.chunker import HierarchicalChunker


class TestHierarchicalChunker:
    """Tests for parent-child document chunking."""

    def setup_method(self):
        self.chunker = HierarchicalChunker(
            parent_chunk_size=500,
            parent_chunk_overlap=50,
            child_chunk_size=100,
            child_chunk_overlap=10,
        )

    def test_chunk_text_creates_parents_and_children(self):
        """Chunking text should create both parent and child documents."""
        text = "## Introduction\n\n" + "This is a test paragraph. " * 50
        metadata = {"source": "test.pdf", "page": 0}

        parents, children = self.chunker.chunk_text(text, metadata)

        assert len(parents) > 0
        assert len(children) > 0
        assert len(children) >= len(parents)

    def test_children_have_parent_id(self):
        """Every child chunk should have a parent_id in metadata."""
        text = "## Section\n\n" + "Content here. " * 30
        metadata = {"source": "test.pdf", "page": 0}

        parents, children = self.chunker.chunk_text(text, metadata)

        for child in children:
            assert "parent_id" in child.metadata
            # parent_id should match one of the parents
            parent_ids = {p.metadata["doc_id"] for p in parents}
            assert child.metadata["parent_id"] in parent_ids

    def test_children_smaller_than_parents(self):
        """Child chunks should generally be shorter than parent chunks."""
        text = "## Test\n\n" + "Word " * 200
        metadata = {"source": "test.pdf", "page": 0}

        parents, children = self.chunker.chunk_text(text, metadata)

        avg_parent = sum(len(p.page_content) for p in parents) / len(parents)
        avg_child = sum(len(c.page_content) for c in children) / len(children)

        assert avg_child < avg_parent

    def test_chunk_text_empty_string(self):
        """Empty text should return empty lists."""
        parents, children = self.chunker.chunk_text("", {"source": "test.pdf"})
        assert parents == []
        assert children == []

    def test_chunk_table_small(self):
        """Small tables should produce one parent and one child."""
        table_md = "| Col A | Col B |\n|-------|-------|\n| val1  | val2  |"
        metadata = {"source": "test.pdf", "page": 1}

        parents, children = self.chunker.chunk_table(table_md, metadata)

        assert len(parents) == 1
        assert len(children) >= 1
        assert parents[0].metadata["content_type"] == "table"

    def test_chunk_image_description(self):
        """Image descriptions should produce one parent and one child."""
        desc = "A bar chart showing quarterly revenue growth from Q1 to Q4 2024."
        metadata = {"source": "test.pdf", "page": 3, "image_path": "/tmp/img.png"}

        parents, children = self.chunker.chunk_image_description(desc, metadata)

        assert len(parents) == 1
        assert len(children) == 1
        assert parents[0].metadata["content_type"] == "image"
        assert children[0].metadata["parent_id"] == parents[0].metadata["doc_id"]

    def test_content_type_preserved(self):
        """Content type should be set correctly for each modality."""
        text = "## Test\n\nSome text content here."
        metadata = {"source": "test.pdf", "page": 0}

        parents, children = self.chunker.chunk_text(text, metadata)
        for p in parents:
            assert p.metadata["content_type"] == "text"
        for c in children:
            assert c.metadata["content_type"] == "text"
