import pytest

from app.services.ingestion.pdf_processor import PDFProcessor, ExtractedContent


class TestPDFProcessor:
    """Tests for PDF content extraction."""

    def setup_method(self):
        self.processor = PDFProcessor()

    def test_extract_text_returns_pages(self, sample_pdf_path):
        """Text extraction should return markdown content for each page."""
        pages = self.processor.extract_text(sample_pdf_path)

        assert len(pages) > 0
        assert all("markdown" in p for p in pages)
        assert all("page" in p for p in pages)

        # First page should have content
        assert len(pages[0]["markdown"]) > 0

    def test_extract_text_contains_expected_content(self, sample_pdf_path):
        """Extracted text should contain known content from the test PDF."""
        pages = self.processor.extract_text(sample_pdf_path)
        all_text = " ".join(p["markdown"] for p in pages)

        # These strings are in our test PDF
        assert "revenue" in all_text.lower() or "report" in all_text.lower()

    def test_extract_tables_returns_list(self, sample_pdf_path):
        """Table extraction should return a list (possibly empty for text-only PDFs)."""
        tables = self.processor.extract_tables(sample_pdf_path)
        assert isinstance(tables, list)

    def test_extract_images_returns_list(self, sample_pdf_path, tmp_output_dir):
        """Image extraction should return a list (possibly empty)."""
        images = self.processor.extract_images(sample_pdf_path, tmp_output_dir)
        assert isinstance(images, list)

    def test_process_returns_extracted_content(self, sample_pdf_path, tmp_output_dir):
        """Full processing should return an ExtractedContent with all fields."""
        content = self.processor.process(sample_pdf_path, tmp_output_dir)

        assert isinstance(content, ExtractedContent)
        assert content.total_pages > 0
        assert len(content.text_by_page) > 0
        assert content.source_filename.endswith(".pdf")

    def test_extract_tables_with_data(self, sample_pdf_path):
        """If tables exist, they should have dataframe and markdown fields."""
        tables = self.processor.extract_tables(sample_pdf_path)
        for table in tables:
            assert "dataframe" in table
            assert "markdown" in table
            assert "page" in table
            assert table["row_count"] > 0
