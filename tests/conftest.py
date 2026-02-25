import os
import tempfile
import shutil

import pytest

from app.core.config import Settings


@pytest.fixture
def test_settings(tmp_path):
    """Settings with temporary directories for test isolation."""
    return Settings(
        openai_api_key="sk-test-key-not-real",
        chroma_persist_dir=str(tmp_path / "chromadb"),
        sqlite_url=f"sqlite:///{tmp_path}/docstore.db",
        upload_dir=str(tmp_path / "uploads"),
        image_asset_dir=str(tmp_path / "images"),
    )


@pytest.fixture
def sample_pdf_path():
    """Path to a sample PDF for testing.

    If data/samples/ contains a PDF, use that.
    Otherwise, create a minimal test PDF.
    """
    samples_dir = os.path.join(os.path.dirname(__file__), "..", "data", "samples")
    if os.path.exists(samples_dir):
        pdfs = [f for f in os.listdir(samples_dir) if f.endswith(".pdf")]
        if pdfs:
            return os.path.join(samples_dir, pdfs[0])

    # Create a minimal test PDF using pymupdf
    import fitz

    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    doc = fitz.open()

    # Page 1: Text content
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "# Annual Report 2024\n\nThis is a test document for the Multimodal RAG system.\n"
        "The company achieved record revenue of $10 million in Q3 2024.\n"
        "Growth was driven primarily by the enterprise segment.",
        fontsize=11,
    )

    # Page 2: More text
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "## Financial Summary\n\nRevenue increased by 25% year-over-year.\n"
        "Operating margin improved to 18% from 15% in the prior year.\n"
        "The company plans to expand into three new markets in 2025.",
        fontsize=11,
    )

    doc.save(tmp.name)
    doc.close()
    tmp.close()

    yield tmp.name

    # Cleanup
    os.unlink(tmp.name)


@pytest.fixture
def tmp_output_dir():
    """Temporary directory for test output files."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)
