"""
Stage 3 Verification Script: Embedding Generation with Sentence Transformers
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.embedder import Embedder


def test_embedding_pipeline():
    print("=" * 60)
    print("STAGE 3 VERIFICATION REPORT")
    print("=" * 60)

    # 1. Initialize Embedder
    print("[1] Initializing SentenceTransformer model (all-MiniLM-L6-v2)...")
    embedder = Embedder()
    print(f"    -> Model loaded successfully on device: '{embedder.device}'")
    print(f"    -> Embedding dimension: {embedder.embedding_dim}")
    assert embedder.embedding_dim == 384, f"Expected 384 dimensions, got {embedder.embedding_dim}"

    # 2. Batch Embedding Test
    sample_texts = [
        "Retrieval-Augmented Generation bridges external memory with LLM reasoning.",
        "Meta FAISS performs high-speed vector similarity searches.",
        "Deep neural networks learn hierarchical representations from training data."
    ]
    embeddings = embedder.embed_texts(sample_texts, normalize=True)
    print("\n[2] Batch Embedding Properties:")
    print(f"    -> Output matrix shape: {embeddings.shape} (Expected: ({len(sample_texts)}, 384))")
    print(f"    -> Data type: {embeddings.dtype} (Expected: float32 for FAISS compatibility)")
    assert embeddings.shape == (3, 384)
    assert embeddings.dtype == np.float32

    # 3. L2 Normalization Verification
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"    -> Vector L2 Norms: {norms}")
    for i, norm in enumerate(norms):
        assert np.isclose(norm, 1.0, atol=1e-5), f"Vector {i} is not L2-normalized! Norm: {norm}"
    print("    -> L2 Normalization mathematically verified (||v|| = 1.0).")

    # 4. Query Embedding Test
    query_text = "How does vector search work in RAG systems?"
    query_vec = embedder.embed_query(query_text, normalize=True)
    print("\n[3] Single Query Embedding:")
    print(f"    -> Query shape: {query_vec.shape}")
    print(f"    -> Query vector norm: {np.linalg.norm(query_vec):.4f}")
    assert query_vec.shape == (1, 384)
    assert np.isclose(np.linalg.norm(query_vec), 1.0, atol=1e-5)

    # 5. Semantic Preserving Geometric Property (Cosine Similarity via Dot Product)
    print("\n[4] Semantic Similarity & Latent Space Geometry Verification:")
    anchor = "Supervised machine learning algorithms require labeled training data."
    similar_text = "In supervised learning, models are trained on datasets with ground-truth labels."
    dissimilar_text = "Chocolate chip cookies taste best when baked at 350 degrees Fahrenheit."

    emb_anchor = embedder.embed_query(anchor)[0]
    emb_similar = embedder.embed_query(similar_text)[0]
    emb_dissimilar = embedder.embed_query(dissimilar_text)[0]

    # For unit-normalized vectors: cosine_similarity(u, v) = u . v (dot product)
    sim_related = float(np.dot(emb_anchor, emb_similar))
    sim_unrelated = float(np.dot(emb_anchor, emb_dissimilar))

    print(f"    -> Cosine Sim (Anchor vs Related Text)   : {sim_related:.4f}")
    print(f"    -> Cosine Sim (Anchor vs Unrelated Text) : {sim_unrelated:.4f}")
    assert sim_related > 0.65, f"Expected high similarity for related texts, got {sim_related}"
    assert sim_unrelated < 0.25, f"Expected low similarity for unrelated texts, got {sim_unrelated}"
    assert sim_related - sim_unrelated > 0.40
    print("    -> Semantic separation check PASSED: Related text scored significantly higher.")

    # 6. Error Handling & Validation
    print("\n[5] Error Handling & Validation:")
    try:
        embedder.embed_texts([])
        assert False, "Should have raised ValueError on empty texts list."
    except ValueError:
        print("    -> Empty text list check verified.")

    try:
        embedder.embed_query("   ")
        assert False, "Should have raised ValueError on blank query."
    except ValueError:
        print("    -> Blank query check verified.")

    print("=" * 60)
    print("RESULT: STAGE 3 VERIFICATION SUCCESSFUL - Embedder is production ready!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_embedding_pipeline()
    sys.exit(0 if success else 1)
