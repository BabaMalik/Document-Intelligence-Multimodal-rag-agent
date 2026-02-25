import pandas as pd
import pytest

from app.services.ingestion.table_serializer import TableSerializer


class TestTableSerializer:
    """Tests for table text serialization."""

    def setup_method(self):
        self.serializer = TableSerializer()
        self.df = pd.DataFrame({
            "Quarter": ["Q1", "Q2", "Q3", "Q4"],
            "Revenue": ["$2.1M", "$2.5M", "$3.0M", "$3.2M"],
            "Growth": ["10%", "19%", "20%", "7%"],
        })

    def test_to_markdown_includes_data(self):
        """Markdown output should contain table data."""
        result = self.serializer.to_markdown(self.df, caption="Revenue by Quarter")

        assert "Revenue by Quarter" in result
        assert "Q1" in result
        assert "$2.1M" in result
        assert "Q4" in result

    def test_to_markdown_no_caption(self):
        """Markdown without caption should not have header."""
        result = self.serializer.to_markdown(self.df)
        assert "Table:" not in result
        assert "Q1" in result

    def test_to_natural_language_creates_sentences(self):
        """Natural language output should have row-by-row descriptions."""
        result = self.serializer.to_natural_language(self.df, caption="Revenue")

        assert "Revenue" in result
        assert "Row 1" in result
        assert "Quarter is Q1" in result

    def test_to_metadata_structure(self):
        """Metadata should describe table structure."""
        meta = self.serializer.to_metadata(self.df)

        assert meta["row_count"] == 4
        assert meta["col_count"] == 3
        assert "Quarter" in meta["columns"]
        assert "Revenue" in meta["columns"]
        assert "Quarter" in meta["sample_values"]

    def test_empty_dataframe(self):
        """Empty DataFrame should not raise errors."""
        empty_df = pd.DataFrame(columns=["A", "B"])

        md = self.serializer.to_markdown(empty_df)
        assert "A" in md

        nl = self.serializer.to_natural_language(empty_df)
        assert isinstance(nl, str)

        meta = self.serializer.to_metadata(empty_df)
        assert meta["row_count"] == 0
