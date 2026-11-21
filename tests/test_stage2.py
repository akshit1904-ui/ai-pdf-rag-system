"""
Stage 2 Verification Script: PDF Text Extraction and Text Chunking
"""

import sys
from pathlib import Path
import pymupdf

# Add project root to sys.path so src imports work reliably
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.extractor import extract_text_from_pdf
from src.chunker import chunk_text


def create_sample_pdf(file_path: Path):
    """Creates a 2-page synthetic PDF for automated testing."""
    doc = pymupdf.open()

    # Page 1: Short overview (under 500 characters)
    page1 = doc.new_page()
    text_page1 = (
        "Artificial Intelligence and Machine Learning Overview. "
        "Machine learning algorithms build a model based on sample data, known as training data, "
        "in order to make predictions or decisions without being explicitly programmed to do so. "
        "Supervised learning algorithms build a mathematical model of a set of data that contains both the inputs and the desired outputs."
    )
    # Using insert_textbox wraps multi-line paragraphs cleanly within the page boundaries
    page1.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text_page1, fontsize=11)

    # Page 2: Detailed RAG Architecture explanation (over 1000 characters to test multi-chunk slicing)
    page2 = doc.new_page()
    text_page2 = (
        "Retrieval-Augmented Generation (RAG) Architecture and Mechanics. "
        "RAG is a technique that optimizes the output of a Large Language Model (LLM) with targeted information from external knowledge bases. "
        "In a standard RAG pipeline, the input documents are first converted into plain text and partitioned into smaller semantic chunks. "
        "Each chunk is subsequently transformed into a high-dimensional dense vector embedding using a transformer neural network. "
        "These vector representations are indexed into a similarity search structure such as Meta FAISS or an Approximate Nearest Neighbor index. "
        "When an end-user submits a query, the query is also converted into a dense vector using the exact same embedding model. "
        "A nearest-neighbor search retrieves the top-k most relevant chunks based on vector distance metrics like Euclidean distance or Cosine similarity. "
        "Finally, the original user question is combined with the retrieved chunks into an augmented grounding prompt, which is fed to the LLM. "
        "This ensures that the model produces factual, up-to-date responses grounded in source documents without requiring expensive retraining."
    )
    page2.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text_page2, fontsize=11)

    file_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(file_path)
    doc.close()


def test_extraction_and_chunking():
    print("=" * 60)
    print("STAGE 2 VERIFICATION REPORT")
    print("=" * 60)

    sample_pdf_path = project_root / "data" / "test_sample.pdf"
    create_sample_pdf(sample_pdf_path)
    print(f"[1] Generated synthetic test PDF at: {sample_pdf_path.name}")

    # 1. Test extraction from file path
    pages = extract_text_from_pdf(sample_pdf_path)
    assert len(pages) == 2, f"Expected 2 pages, got {len(pages)}"
    assert pages[0]["page_number"] == 1
    assert pages[1]["page_number"] == 2
    assert "Supervised learning" in pages[0]["text"]
    assert "Retrieval-Augmented Generation" in pages[1]["text"]
    print(f"    -> Extracted {len(pages)} pages successfully from disk path.")

    # 2. Test extraction from in-memory bytes (Streamlit simulation)
    with open(sample_pdf_path, "rb") as f:
        pdf_bytes = f.read()
    byte_pages = extract_text_from_pdf(pdf_bytes)
    assert len(byte_pages) == 2
    assert byte_pages[0]["text"] == pages[0]["text"]
    print("    -> Extracted successfully from in-memory byte stream.")

    # 3. Test extraction error handling
    try:
        extract_text_from_pdf("non_existent_file.pdf")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        print("    -> Non-existent file error handling verified.")

    try:
        extract_text_from_pdf(b"")
        assert False, "Should have raised ValueError on empty bytes"
    except ValueError:
        print("    -> Empty byte stream validation verified.")

    # 4. Test Chunking
    chunk_size = 350
    chunk_overlap = 80
    chunks = chunk_text(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    print(f"\n[2] Chunking Results (chunk_size={chunk_size}, overlap={chunk_overlap}):")
    print(f"    -> Total Chunks Produced: {len(chunks)}")
    assert len(chunks) >= 3, f"Expected at least 3 chunks, got {len(chunks)}"

    # Validate individual chunk properties
    for c in chunks:
        assert len(c["text"]) <= chunk_size, f"Chunk {c['chunk_id']} exceeded chunk_size!"
        assert "chunk_id" in c and "page_number" in c and "char_start" in c and "char_end" in c
        print(f"    -> Chunk #{c['chunk_id']} (Page {c['page_number']}, {len(c['text'])} chars): \"{c['text'][:50]}...\"")

    # 5. Validate Overlap Continuity on Page 2 Chunks
    page2_chunks = [c for c in chunks if c["page_number"] == 2]
    assert len(page2_chunks) >= 2, "Page 2 should produce multiple chunks."
    
    # Check that end of chunk 0 overlaps with start of chunk 1
    chunk_a = page2_chunks[0]["text"]
    chunk_b = page2_chunks[1]["text"]
    overlap_snippet = chunk_a[-40:]
    assert overlap_snippet in chunk_b, (
        f"Overlap check failed between chunk {page2_chunks[0]['chunk_id']} and {page2_chunks[1]['chunk_id']}"
    )
    print("    -> Chunk overlap continuity mathematically verified.")

    # 6. Test Chunking Edge Cases
    try:
        chunk_text(pages, chunk_size=100, chunk_overlap=150)
        assert False, "Should have raised ValueError for overlap >= size"
    except ValueError:
        print("    -> Invalid chunk overlap validation verified.")

    empty_chunks = chunk_text([{"page_number": 1, "text": "   "}])
    assert len(empty_chunks) == 0
    print("    -> Blank page handling verified (0 empty chunks generated).")

    print("=" * 60)
    print("RESULT: STAGE 2 VERIFICATION SUCCESSFUL - All extraction & chunking tests passed!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_extraction_and_chunking()
    sys.exit(0 if success else 1)
