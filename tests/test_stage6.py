"""
Stage 6 Verification Script: Full System Integration & Streamlit App Validation
"""

import sys
import py_compile
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.extractor import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.generator import GeminiGenerator


def test_full_pipeline_integration():
    print("=" * 60)
    print("STAGE 6 VERIFICATION REPORT: FULL SYSTEM INTEGRATION")
    print("=" * 60)

    # 1. Compile Check on app.py
    app_file = project_root / "app.py"
    assert app_file.exists(), "app.py does not exist!"
    py_compile.compile(str(app_file), doraise=True)
    print("[1] app.py syntax and compilation check: PASSED.")

    # 2. Simulate Upload & In-Memory Ingestion
    print("\n[2] Simulating Streamlit Upload & Ingestion Pipeline:")
    sample_pdf = project_root / "data" / "test_sample.pdf"
    assert sample_pdf.exists(), "test_sample.pdf missing!"

    # Simulate uploaded_file.read()
    with open(sample_pdf, "rb") as f:
        pdf_bytes = f.read()

    pages = extract_text_from_pdf(pdf_bytes)
    assert len(pages) == 2
    print(f"    -> Step A: In-memory extraction succeeded ({len(pages)} pages).")

    chunks = chunk_text(pages, chunk_size=450, chunk_overlap=80)
    assert len(chunks) >= 3
    print(f"    -> Step B: Chunking succeeded ({len(chunks)} chunks produced).")

    embedder = Embedder()
    chunk_texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(chunk_texts, normalize=True)
    assert embeddings.shape == (len(chunks), 384)
    print(f"    -> Step C: Batch vector embedding succeeded (Shape: {embeddings.shape}).")

    store = VectorStore(dimension=embedder.embedding_dim, metric="l2")
    store.add_chunks(chunks, embeddings)
    assert store.total_vectors == len(chunks)
    print(f"    -> Step D: FAISS index created and populated ({store.total_vectors} vectors).")

    # 3. Simulate Query & Top-k Retrieval
    print("\n[3] Simulating User Query & Similarity Search:")
    user_query = "How does RAG optimize large language models with external knowledge?"
    query_vec = embedder.embed_query(user_query, normalize=True)
    retrieved_chunks = store.search(query_vec, top_k=2)

    assert len(retrieved_chunks) == 2
    top_chunk = retrieved_chunks[0]
    print(f"    -> Query: '{user_query}'")
    print(f"    -> Top Hit [Page {top_chunk['page_number']}, L2 Dist: {top_chunk['score']:.4f}]:")
    print(f"       \"{top_chunk['text'][:90]}...\"")
    assert top_chunk["page_number"] == 2
    assert "Retrieval-Augmented Generation" in top_chunk["text"] or "external knowledge" in top_chunk["text"]
    print("    -> Retrieval accuracy: PASSED.")

    # 4. Simulate Grounded Prompt Synthesis
    print("\n[4] Simulating Grounded Prompt Construction:")
    generator = GeminiGenerator(api_key="AIzaSyDummyKeyForIntegrationTest_12345")
    prompt = generator.format_prompt(user_query, retrieved_chunks)

    assert "[Source: Page 2]" in prompt
    assert user_query in prompt
    print("    -> Grounded prompt generation: PASSED.")

    print("=" * 60)
    print("RESULT: STAGE 6 VERIFICATION SUCCESSFUL - Complete RAG System Integrated!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_full_pipeline_integration()
    sys.exit(0 if success else 1)
