"""
Module: extractor.py
Purpose: Extract text and page metadata from PDF files using PyMuPDF (fitz).
"""

import os
from pathlib import Path
from typing import List, Dict, Union
import pymupdf  # PyMuPDF C-based library


def extract_text_from_pdf(
    pdf_source: Union[str, Path, bytes]
) -> List[Dict[str, Union[int, str]]]:
    """
    Extracts plain text page-by-page from a PDF file or in-memory byte stream.

    Args:
        pdf_source: Path to the PDF file (str/Path) OR raw bytes (e.g., from Streamlit file uploader).

    Returns:
        List of dictionaries containing:
            - 'page_number': 1-indexed page number (int)
            - 'text': Extracted plain text content (str)

    Raises:
        FileNotFoundError: If the provided file path does not exist.
        ValueError: If the file is not a valid PDF, is encrypted, or has no pages.
    """
    doc = None
    try:
        # 1. Handle in-memory bytes (Streamlit upload) vs file path on disk
        if isinstance(pdf_source, (str, Path)):
            file_path = Path(pdf_source)
            if not file_path.exists():
                raise FileNotFoundError(f"PDF file not found at: {file_path}")
            if file_path.suffix.lower() != ".pdf":
                raise ValueError(f"Invalid file format: '{file_path.suffix}'. Expected a .pdf file.")
            doc = pymupdf.open(file_path)
        elif isinstance(pdf_source, (bytes, bytearray)):
            if len(pdf_source) == 0:
                raise ValueError("Uploaded PDF byte stream is empty.")
            doc = pymupdf.open(stream=pdf_source, filetype="pdf")
        else:
            raise TypeError(f"Unsupported pdf_source type: {type(pdf_source)}. Expected str, Path, or bytes.")

        # 2. Check for encryption / password protection
        if doc.is_encrypted:
            raise ValueError("The provided PDF is encrypted or password-protected. Please provide a decrypted PDF.")

        # 3. Check for empty documents (0 pages)
        if doc.page_count == 0:
            raise ValueError("The provided PDF has 0 pages.")

        extracted_pages: List[Dict[str, Union[int, str]]] = []

        # 4. Extract text page-by-page to retain page metadata for citations
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            raw_text = page.get_text("text")

            # Clean and normalize excessive whitespace while preserving paragraph structure
            cleaned_text = " ".join(raw_text.split())

            extracted_pages.append({
                "page_number": page_index + 1,  # 1-indexed for human-readable citations
                "text": cleaned_text
            })

        return extracted_pages

    finally:
        # 5. Always close the document to free native C memory buffers
        if doc is not None:
            doc.close()
