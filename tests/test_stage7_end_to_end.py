"""
Stage 7 Verification Script: Comprehensive End-to-End Regression & Edge Case Testing
"""

import sys
import os
import shutil
from pathlib import Path
import pymupdf
import numpy as np

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.extractor import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.generator import GeminiGenerator


def create_edge_case_pdfs(test_dir: Path):
    """Generates edge case PDFs: blank PDF and Unicode text PDF."""
    test_dir.mkdir(parents=True, exist_ok=True)

    # 1. Blank / Image-only simulation PDF (0 characters)
    blank_pdf = test_dir / "blank_sample.pdf"
    doc_blank = pymupdf.open()
    doc_blank.new_page()  # Page with no text
    doc_blank.save(str(blank_pdf))
    doc_blank.close()

    # 2. Unicode / Non-ASCII PDF (Mathematical & International text)
    unicode_pdf = test_dir / "unicode_sample.pdf"
    doc_uni = pymupdf.open()
    p = doc_uni.new_page()
    text = (
        "Quantum Computing & Vector Arithmetic: ||v|| = 1. "
        "Global Research Initiative: Artificial Intelligence (人工智能 / 人工知能). "
        "Mathematics: Distance metric d(u, v) = sqrt(sum((u_i - v_i)^2))."
    )
    p.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
    doc_uni.save(str(unicode_pdf))
    doc_uni.close()

    return blank_pdf, unicode_pdf


def test_end_to_end_and_edge_cases():
    print("=" * 60)
    print("STAGE 7: COMPREHENSIVE END-TO-END REGRESSION & EDGE CASES")
    print("=" * 60)

    test_data_dir = project_root / "data" / "edge_cases"
    blank_pdf, unicode_pdf = create_edge_case_pdfs(test_data_dir)

    # Edge Case 1: Blank / Zero-Text PDF
    print("[1] Edge Case 1: Blank / Image-only PDF Handling:")
    blank_pages = extract_text_from_pdf(blank_pdf)
    assert len(blank_pages) == 1
    blank_chunks = chunk_text(blank_pages, chunk_size=400, chunk_overlap=50)
    assert len(blank_chunks) == 0, f"Expected 0 chunks for blank page, got {len(blank_chunks)}"
    print("    -> Blank PDF handled gracefully: 0 empty chunks created.")

    # Edge Case 2: Unicode & Special Characters
    print("\n[2] Edge Case 2: Unicode & International Symbols:")
    uni_pages = extract_text_from_pdf(unicode_pdf)
    assert "Quantum Computing" in uni_pages[0]["text"]
    uni_chunks = chunk_text(uni_pages, chunk_size=300, chunk_overlap=50)
    assert len(uni_chunks) >= 1
    print(f"    -> Unicode text extracted and chunked cleanly ({len(uni_chunks)} chunks).")

    # Edge Case 3: Invalid / Non-PDF file validation
    print("\n[3] Edge Case 3: Invalid File Extension Defense:")
    fake_file = test_data_dir / "fake_document.docx"
    fake_file.write_text("This is not a pdf file.", encoding="utf-8")
    try:
        extract_text_from_pdf(fake_file)
        assert False, "Should raise ValueError on non-pdf extension."
    except ValueError as e:
        print(f"    -> Caught expected validation error: {e}")

    # Edge Case 4: Extreme Chunker Parameters
    print("\n[4] Edge Case 4: Chunker Parameter Boundary Guards:")
    try:
        chunk_text(uni_pages, chunk_size=100, chunk_overlap=100)
        assert False, "Should raise ValueError when overlap == size."
    except ValueError:
        print("    -> Overlap == Size guard: PASSED.")

    try:
        chunk_text(uni_pages, chunk_size=-50, chunk_overlap=10)
        assert False, "Should raise ValueError on negative chunk size."
    except ValueError:
        print("    -> Negative chunk size guard: PASSED.")

    # End-to-End Regression Pipeline
    print("\n[5] End-to-End Regression Pipeline (Full Stack):")
    sample_pdf = project_root / "data" / "test_sample.pdf"
    assert sample_pdf.exists()

    # Step 1: Extraction
    pages = extract_text_from_pdf(sample_pdf)
    # Step 2: Chunking
    chunks = chunk_text(pages, chunk_size=400, chunk_overlap=80)
    # Step 3: Embedding
    embedder = Embedder()
    chunk_embeddings = embedder.embed_texts([c["text"] for c in chunks], normalize=True)
    # Step 4: Indexing
    store = VectorStore(dimension=embedder.embedding_dim, metric="l2")
    store.add_chunks(chunks, chunk_embeddings)
    assert store.total_vectors == len(chunks)
    # Step 5: Querying
    q = "What is Retrieval-Augmented Generation?"
    q_vec = embedder.embed_query(q, normalize=True)
    results = store.search(q_vec, top_k=2)
    assert len(results) == 2
    assert results[0]["page_number"] == 2
    assert "Retrieval-Augmented Generation" in results[0]["text"]
    # Step 6: Grounded Prompt Assembly
    gen = GeminiGenerator(api_key="AIzaSyDummyKey_12345")
    prompt = gen.format_prompt(q, results)
    assert "[Source: Page 2]" in prompt
    assert q in prompt

    print("    -> Ingestion -> Chunking -> Embeddings -> FAISS -> Grounded Prompt: 100% PASSED.")

    # Clean up edge cases temp directory
    if test_data_dir.exists():
        shutil.rmtree(test_data_dir)

    print("=" * 60)
    print("RESULT: STAGE 7 REGRESSION & EDGE CASES SUCCESSFUL - Full Pipeline Robust!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_end_to_end_and_edge_cases()
    sys.exit(0 if success else 1)
