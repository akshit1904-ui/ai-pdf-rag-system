"""
Module: embedder.py
Purpose: Generate dense vector embeddings from text chunks and user queries using Sentence Transformers.
"""

from typing import List, Union
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    """
    A wrapper around Sentence Transformers to generate normalized dense vector representations.
    
    Default Model: 'sentence-transformers/all-MiniLM-L6-v2'
    - Output dimensions: 384
    - Sequence length: 256 tokens
    - Size: ~80 MB (runs fast on CPU)
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = None):
        """
        Initializes the SentenceTransformer model.

        Args:
            model_name: HuggingFace model identifier.
            device: 'cuda', 'cpu', or None (auto-detects GPU if available, else CPU).
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=self.device)

    @property
    def embedding_dim(self) -> int:
        """Returns the dimensionality of the generated vector embeddings (e.g., 384)."""
        if hasattr(self.model, "get_embedding_dimension"):
            return self.model.get_embedding_dimension()
        return self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str], batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """
        Converts a list of text strings into a 2D numpy array of vector embeddings.

        Args:
            texts: List of strings (e.g. document chunks).
            batch_size: Number of texts to process concurrently through the neural network.
            normalize: If True, normalizes vectors to unit length (L2 norm = 1.0).
                       Crucial for FAISS: inner product on normalized vectors is identical to Cosine Similarity.

        Returns:
            np.ndarray of shape (N, embedding_dim) with dtype float32 (required by FAISS).

        Raises:
            ValueError: If texts is empty.
        """
        if not texts or len(texts) == 0:
            raise ValueError("Input texts list cannot be empty.")

        # Ensure all items are strings
        sanitized_texts = [str(t).strip() for t in texts]

        # Generate embeddings
        # convert_to_numpy=True gives a numpy array directly
        # normalize_embeddings=True computes L2 normalization: v / ||v||
        embeddings = self.model.encode(
            sanitized_texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize
        )

        # FAISS strictly requires float32 precision
        return embeddings.astype(np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """
        Converts a single user query string into a 1D or 2D vector embedding.

        Args:
            query: The user's question string.
            normalize: Whether to apply L2 normalization.

        Returns:
            np.ndarray of shape (1, embedding_dim) with dtype float32.

        Raises:
            ValueError: If query is blank.
        """
        if not query or not query.strip():
            raise ValueError("Query string cannot be empty or whitespace.")

        embedding = self.model.encode(
            [query.strip()],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize
        )

        return embedding.astype(np.float32)
