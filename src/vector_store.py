"""
Module: vector_store.py
Purpose: Manage FAISS vector indexing, k-NN similarity search, and metadata persistence.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union
import faiss
import numpy as np


class VectorStore:
    """
    In-memory vector store backed by Meta's FAISS (Facebook AI Similarity Search).

    FAISS Architecture Note:
    FAISS operates purely on dense mathematical matrices of shape (N, D). It does NOT
    store strings or metadata. Therefore, this class maintains a parallel metadata lookup list
    where the FAISS vector at internal row index `i` maps directly to `self.metadata[i]`.
    """

    def __init__(self, dimension: int = 384, metric: str = "l2"):
        """
        Initializes an empty FAISS index.

        Args:
            dimension: Dimensionality of the vector space (default: 384 for all-MiniLM-L6-v2).
            metric: 'l2' for Euclidean distance (IndexFlatL2) or 'ip' for Inner Product (IndexFlatIP).
        """
        self.dimension = dimension
        self.metric = metric.lower()

        # Choose FAISS index type based on metric
        if self.metric == "l2":
            self.index = faiss.IndexFlatL2(self.dimension)
        elif self.metric == "ip":
            self.index = faiss.IndexFlatIP(self.dimension)
        else:
            raise ValueError(f"Unsupported metric: '{metric}'. Expected 'l2' or 'ip'.")

        # Parallel metadata storage: index row `i` corresponds to metadata[i]
        self.metadata: List[Dict[str, Any]] = []

    @property
    def total_vectors(self) -> int:
        """Returns the number of vectors currently stored in the index."""
        return self.index.ntotal

    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """
        Adds text chunks and their corresponding embedding vectors to the FAISS index.

        Args:
            chunks: List of chunk metadata dictionaries (from chunker.py).
            embeddings: 2D numpy array of shape (N, dimension) and dtype float32.

        Raises:
            ValueError: If lengths do not match or embeddings shape is invalid.
        """
        if len(chunks) == 0:
            raise ValueError("Cannot add empty chunks list to vector store.")

        if embeddings.ndim != 2:
            raise ValueError(f"Embeddings must be 2D array (N, D). Got shape: {embeddings.shape}")

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                f"Mismatch: Got {len(chunks)} chunks but {embeddings.shape[0]} embedding vectors."
            )

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension mismatch: Index expects {self.dimension}, got {embeddings.shape[1]}."
            )

        # Enforce float32 C-contiguous array (FAISS C++ requirement)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        if not embeddings.flags["C_CONTIGUOUS"]:
            embeddings = np.ascontiguousarray(embeddings)

        # 1. Add vectors to the FAISS C++ index
        self.index.add(embeddings)

        # 2. Store chunk metadata at identical row indices
        self.metadata.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieves the top-k most semantically similar chunks for a given query vector.

        Args:
            query_embedding: Query vector of shape (1, dimension) or (dimension,).
            top_k: Number of nearest neighbors to retrieve.

        Returns:
            List of retrieved chunk dicts, each augmented with:
                - 'score': Distance or similarity score (float)
                - 'rank': Rank from 1 to top_k (int)

        Raises:
            ValueError: If index is empty or top_k <= 0.
        """
        if self.total_vectors == 0:
            raise ValueError("Vector store is empty. Please add chunks before searching.")

        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer. Got: {top_k}")

        # Reshape to (1, dimension) if passed as a 1D vector
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError(
                f"Query dimension {query_embedding.shape[1]} does not match index {self.dimension}."
            )

        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)

        if not query_embedding.flags["C_CONTIGUOUS"]:
            query_embedding = np.ascontiguousarray(query_embedding)

        # Cap top_k to the number of available vectors in the index
        effective_k = min(top_k, self.total_vectors)

        # FAISS search: returns distances matrix of shape (1, effective_k)
        # and indices matrix of shape (1, effective_k)
        distances, indices = self.index.search(query_embedding, effective_k)

        results: List[Dict[str, Any]] = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
            if idx == -1:
                # FAISS returns -1 if fewer neighbors than k are found
                continue

            chunk_data = dict(self.metadata[idx])
            chunk_data["score"] = float(dist)
            chunk_data["rank"] = rank
            results.append(chunk_data)

        return results

    def save(self, directory: Union[str, Path]) -> None:
        """
        Persists the FAISS index binary and metadata JSON to disk.

        Args:
            directory: Directory path where 'index.faiss' and 'metadata.json' will be saved.
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        index_file = out_dir / "index.faiss"
        metadata_file = out_dir / "metadata.json"

        # Write FAISS native binary
        faiss.write_index(self.index, str(index_file))

        # Write metadata JSON
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump({
                "dimension": self.dimension,
                "metric": self.metric,
                "metadata": self.metadata
            }, f, indent=2)

    @classmethod
    def load(cls, directory: Union[str, Path]) -> "VectorStore":
        """
        Loads a persisted FAISS index and its metadata from disk.

        Args:
            directory: Directory path containing 'index.faiss' and 'metadata.json'.

        Returns:
            VectorStore instance ready for querying.
        """
        in_dir = Path(directory)
        index_file = in_dir / "index.faiss"
        metadata_file = in_dir / "metadata.json"

        if not index_file.exists():
            raise FileNotFoundError(f"FAISS index file missing at: {index_file}")
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file missing at: {metadata_file}")

        with open(metadata_file, "r", encoding="utf-8") as f:
            meta_data = json.load(f)

        store = cls(dimension=meta_data["dimension"], metric=meta_data["metric"])
        store.index = faiss.read_index(str(index_file))
        store.metadata = meta_data["metadata"]

        return store
