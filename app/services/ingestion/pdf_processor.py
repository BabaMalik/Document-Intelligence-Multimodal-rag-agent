import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # pymupdf
import pymupdf4llm
import pdfplumber
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ExtractedContent:
    """Container for all content extracted from a PDF."""
    text_by_page: list[dict] = field(default_factory=list)
    tables: list[dict] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    source_filename: str = ""
    total_pages: int = 0


class PDFProcessor:
    """Extracts text, tables, and images from PDF documents."""

    def extract_text(self, pdf_path: str) -> list[dict]:
        """Extract text as Markdown from each page using PyMuPDF4LLM.

        Returns list of dicts with page number and markdown content.
        """
        logger.info(f"Extracting text from {pdf_path}")
        pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)

        text_by_page = []
        for page_data in pages:
            text_by_page.append({
                "page": page_data.get("metadata", {}).get("page", 0),
                "markdown": page_data.get("text", ""),
                "metadata": page_data.get("metadata", {}),
            })

        logger.info(f"Extracted text from {len(text_by_page)} pages")
        return text_by_page

    def extract_tables(self, pdf_path: str) -> list[dict]:
        """Extract tables using pdfplumber with line-based detection.

        Falls back to text-based strategy if no tables found with lines.
        Returns list of dicts with page, table_index, DataFrame, and markdown.
        """
        logger.info(f"Extracting tables from {pdf_path}")
        tables = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                # Try line-based detection first
                page_tables = page.extract_tables(
                    table_settings={
                        "vertical_strategy": "lines",
                        "horizontal_strategy": "lines",
                        "snap_tolerance": 5,
                    }
                )

                # Fallback to text-based if no tables found
                if not page_tables:
                    page_tables = page.extract_tables(
                        table_settings={
                            "vertical_strategy": "text",
                            "horizontal_strategy": "text",
                        }
                    )

                for idx, table_data in enumerate(page_tables):
                    if not table_data or len(table_data) < 2:
                        continue

                    # First row as headers, rest as data
                    headers = [str(h).strip() if h else f"col_{i}" for i, h in enumerate(table_data[0])]
                    rows = table_data[1:]

                    # Clean cell values
                    cleaned_rows = [
                        [str(cell).strip() if cell else "" for cell in row]
                        for row in rows
                    ]

                    df = pd.DataFrame(cleaned_rows, columns=headers)

                    tables.append({
                        "page": page_num,
                        "table_index": idx,
                        "dataframe": df,
                        "markdown": df.to_markdown(index=False),
                        "row_count": len(df),
                        "col_count": len(df.columns),
                    })

        logger.info(f"Extracted {len(tables)} tables")
        return tables

    def extract_images(self, pdf_path: str, output_dir: str) -> list[dict]:
        """Extract images from PDF using PyMuPDF.

        Saves images to output_dir and returns metadata.
        Filters out very small images (likely icons/artifacts).
        """
        logger.info(f"Extracting images from {pdf_path}")
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        images = []
        doc = fitz.open(pdf_path)
        doc_stem = Path(pdf_path).stem

        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                except Exception as e:
                    logger.warning(f"Failed to extract image xref={xref}: {e}")
                    continue

                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                width = base_image.get("width", 0)
                height = base_image.get("height", 0)

                # Skip tiny images (icons, bullets, etc.)
                if width < 50 or height < 50:
                    continue

                filename = f"{doc_stem}_p{page_num}_img{img_idx}.{image_ext}"
                filepath = output_path / filename

                with open(filepath, "wb") as f:
                    f.write(image_bytes)

                images.append({
                    "page": page_num,
                    "image_index": img_idx,
                    "path": str(filepath),
                    "ext": image_ext,
                    "width": width,
                    "height": height,
                    "size_bytes": len(image_bytes),
                })

        doc.close()
        logger.info(f"Extracted {len(images)} images")
        return images

    def process(self, pdf_path: str, image_output_dir: str) -> ExtractedContent:
        """Process a PDF and extract all content types."""
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        doc.close()

        return ExtractedContent(
            text_by_page=self.extract_text(pdf_path),
            tables=self.extract_tables(pdf_path),
            images=self.extract_images(pdf_path, image_output_dir),
            source_filename=Path(pdf_path).name,
            total_pages=total_pages,
        )
