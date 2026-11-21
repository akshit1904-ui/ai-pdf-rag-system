"""
Stage 4 Verification Script: FAISS Vector Indexing & Similarity-Based Retrieval
"""

import sys
import shutil
from pathlib import Path
import numpy as np

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.extractor import extract_text_from_pdf
from src.chunker import chunk_text
from src.embedder import Embedder
from src.vector_store import VectorStore


def test_vector_store():
    print("=" * 60)
    print("STAGE 4 VERIFICATION REPORT")
    print("=" * 60)

    # 1. Prepare Document Chunks & Embeddings from Sample PDF
    pdf_path = project_root / "data" / "test_sample.pdf"
    assert pdf_path.exists(), "Sample PDF missing! Run Stage 2 first."

    pages = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(pages, chunk_size=350, chunk_overlap=80)
    print(f"[1] Document Ingestion: Extracted {len(pages)} pages into {len(chunks)} chunks.")

    embedder = Embedder()
    chunk_texts = [c["text"] for c in chunks]
    chunk_embeddings = embedder.embed_texts(chunk_texts, normalize=True)
    assert chunk_embeddings.shape == (len(chunks), 384)
    print(f"    -> Generated embeddings matrix: {chunk_embeddings.shape}")

    # 2. Initialize FAISS VectorStore
    store = VectorStore(dimension=384, metric="l2")
    assert store.total_vectors == 0
    store.add_chunks(chunks, chunk_embeddings)
    assert store.total_vectors == len(chunks)
    print(f"\n[2] FAISS Index populated with {store.total_vectors} vectors.")

    # 3. Test Retrieval: Query 1 (Should target Page 1 concepts)
    query_1 = "Explain supervised learning and training data with inputs and outputs."
    q1_embedding = embedder.embed_query(query_1, normalize=True)
    results_1 = store.search(q1_embedding, top_k=2)

    print(f"\n[3] Query 1: '{query_1}'")
    for r in results_1:
        print(f"    -> Rank {r['rank']} [L2 Dist: {r['score']:.4f}, Page {r['page_number']}]: \"{r['text'][:65]}...\"")

    assert len(results_1) == 2
    assert results_1[0]["page_number"] == 1, "Expected top chunk to come from Page 1."
    assert "Supervised learning" in results_1[0]["text"] or "training data" in results_1[0]["text"]
    print("    -> Query 1 retrieval accuracy verified (Page 1 hit).")

    # 4. Test Retrieval: Query 2 (Should target Page 2 concepts)
    query_2 = "How are vector embeddings indexed and searched using FAISS?"
    q2_embedding = embedder.embed_query(query_2, normalize=True)
    results_2 = store.search(q2_embedding, top_k=2)

    print(f"\n[4] Query 2: '{query_2}'")
    for r in results_2:
        print(f"    -> Rank {r['rank']} [L2 Dist: {r['score']:.4f}, Page {r['page_number']}]: \"{r['text'][:65]}...\"")

    assert len(results_2) == 2
    assert results_2[0]["page_number"] == 2, "Expected top chunk to come from Page 2."
    assert "FAISS" in results_2[0]["text"] or "nearest" in results_2[0]["text"]
    print("    -> Query 2 retrieval accuracy verified (Page 2 hit).")

    # 5. Test Index Serialization & Deserialization
    save_dir = project_root / "data" / "test_index_persistence"
    store.save(save_dir)
    print(f"\n[5] Saved FAISS index and metadata to: {save_dir.name}/")
    assert (save_dir / "index.faiss").exists()
    assert (save_dir / "metadata.json").exists()

    loaded_store = VectorStore.load(save_dir)
    assert loaded_store.total_vectors == store.total_vectors
    assert loaded_store.dimension == store.dimension
    
    # Query loaded store and compare results
    loaded_results_1 = loaded_store.search(q1_embedding, top_k=2)
    assert loaded_results_1[0]["text"] == results_1[0]["text"]
    assert np.isclose(loaded_results_1[0]["score"], results_1[0]["score"], atol=1e-5)
    print("    -> Index persistence verified: Loaded store returned identical search results.")

    # Clean up test index folder
    if save_dir.exists():
        shutil.rmtree(save_dir)

    # 6. Test Edge Cases & Input Validation
    print("\n[6] Edge Case Validations:")
    empty_store = VectorStore(dimension=384)
    try:
        empty_store.search(q1_embedding)
        assert False, "Should raise ValueError on empty index search."
    except ValueError:
        print("    -> Empty index search guard verified.")

    # Requesting top_k greater than index capacity
    large_k_results = store.search(q1_embedding, top_k=999)
    assert len(large_k_results) == store.total_vectors
    print(f"    -> Oversized top_k capped gracefully ({len(large_k_results)} returned for top_k=999).")

    # Dimension mismatch check
    try:
        wrong_dim_vec = np.random.randn(1, 128).astype(np.float32)
        store.search(wrong_dim_vec)
        assert False, "Should raise ValueError on dimension mismatch."
    except ValueError:
        print("    -> Dimension mismatch guard verified.")

    print("=" * 60)
    print("RESULT: STAGE 4 VERIFICATION SUCCESSFUL - FAISS VectorStore is fully functional!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_vector_store()
    sys.exit(0 if success else 1)
