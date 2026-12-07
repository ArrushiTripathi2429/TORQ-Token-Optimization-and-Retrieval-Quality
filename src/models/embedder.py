"""
src/models/embedder.py

Single shared wrapper for the embedding model. Both embed_and_index.py
(offline) and retrieval_node.py (runtime) should call this instead of
loading SentenceTransformer themselves, so the two can never drift
apart on model choice.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME

_model = None


def _load_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: list, batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
    """Embeds a list of strings, returns float32 array (FAISS requires float32)."""
    model = _load_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")


def embed_query(query: str) -> np.ndarray:
    """Embeds one query, returns shape (1, dim)."""
    return embed_texts([query])