"""Embedding generation and vector normalization service."""
from functools import lru_cache
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from service.app.config import settings

_model = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def embed_documents(texts: List[str], batch_size: int = 64) -> List[List[float]]:
    """Generates normalized vector embeddings for a list of document strings."""
    if not texts:
        return []
    model = get_embedding_model()
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
    return embeddings.tolist()


@lru_cache(maxsize=1000)
def embed_query_cached(query: str) -> tuple:
    """Generates normalized vector embedding for a single query with prefix."""
    model = get_embedding_model()
    use_prefix = "bge" in settings.embedding_model.lower()
    text = settings.bge_query_prefix + query if use_prefix else query
    emb = model.encode([text], show_progress_bar=False, normalize_embeddings=True)[0]
    return tuple(emb.tolist())


def embed_query(query: str) -> List[float]:
    """Public helper returning list[float] from cached tuple."""
    return list(embed_query_cached(query))
