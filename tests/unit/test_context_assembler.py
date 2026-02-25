import pytest
from langchain_core.documents import Document

from app.services.retrieval.context_assembler import ContextAssembler


class TestContextAssembler:
    """Tests for context assembly with source numbering."""

    def setup_method(self):
        self.assembler = ContextAssembler()

    def test_basic_assembly(self):
        """Should create numbered source context from documents."""
        docs = [
            Document(
                page_content="Revenue grew 25% in Q3.",
                metadata={"content_type": "text", "page": 1, "source": "report.pdf"},
            ),
            Document(
                page_content="| Q3 | $3M |\n| Q4 | $3.5M |",
                metadata={"content_type": "table", "page": 2, "source": "report.pdf"},
            ),
        ]

        context, sources = self.assembler.assemble(docs)

        assert "[Source 1]" in context
        assert "[Source 2]" in context
        assert "Revenue grew 25%" in context
        assert len(sources) == 2

    def test_source_references_structure(self):
        """Source references should have required fields."""
        docs = [
            Document(
                page_content="Some content",
                metadata={"content_type": "image", "page": 3, "source": "doc.pdf"},
            ),
        ]

        _, sources = self.assembler.assemble(docs)

        assert len(sources) == 1
        assert sources[0]["source_type"] == "image"
        assert sources[0]["page"] == 3
        assert sources[0]["source_file"] == "doc.pdf"

    def test_max_context_length(self):
        """Assembly should respect max context length."""
        long_content = "Word " * 2000  # ~10000 chars
        docs = [
            Document(
                page_content=long_content,
                metadata={"content_type": "text", "page": 1, "source": "big.pdf"},
            ),
            Document(
                page_content="Short content",
                metadata={"content_type": "text", "page": 2, "source": "big.pdf"},
            ),
        ]

        context, sources = self.assembler.assemble(docs, max_context_length=500)

        assert len(context) <= 600  # Allow some overhead for headers

    def test_empty_docs(self):
        """Empty doc list should return empty context."""
        context, sources = self.assembler.assemble([])
        assert context == ""
        assert sources == []

    def test_content_type_labels(self):
        """Different content types should have appropriate labels."""
        docs = [
            Document(page_content="text", metadata={"content_type": "text", "page": 0, "source": "f.pdf"}),
            Document(page_content="table", metadata={"content_type": "table", "page": 1, "source": "f.pdf"}),
            Document(page_content="image", metadata={"content_type": "image", "page": 2, "source": "f.pdf"}),
        ]

        context, _ = self.assembler.assemble(docs)

        assert "Text" in context
        assert "Table" in context
        assert "Image Description" in context
