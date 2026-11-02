"""In-memory fallback retrieval provider for interactive UI and offline demo execution.

Allows the UI to operate seamlessly even when Docker Desktop or PostgreSQL is not running.
Loads documents from datasets/scifact and uses rank-bm25.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi
from service.app.schemas import SearchResultItem

logger = logging.getLogger(__name__)

_CORPUS_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_BM25_INDEX: Optional[BM25Okapi] = None
_DOC_IDS: Optional[List[str]] = None


def _init_in_memory_corpus():
    global _CORPUS_CACHE, _BM25_INDEX, _DOC_IDS
    if _CORPUS_CACHE is not None:
        return

    corpus_path = os.path.join(os.path.dirname(__file__), "..", "..", "datasets", "scifact", "corpus.jsonl")
    if not os.path.exists(corpus_path):
        logger.warning(f"SciFact corpus not found at {corpus_path}")
        _CORPUS_CACHE = {}
        _DOC_IDS = []
        return

    _CORPUS_CACHE = {}
    _DOC_IDS = []
    tokenized_corpus = []

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            doc_id = str(item["_id"])
            title = item.get("title", "")
            text = item.get("text", "")
            _CORPUS_CACHE[doc_id] = {
                "id": doc_id,
                "title": title,
                "text": text,
            }
            _DOC_IDS.append(doc_id)
            tokens = (title + " " + text).lower().split()
            tokenized_corpus.append(tokens)

    _BM25_INDEX = BM25Okapi(tokenized_corpus)
    logger.info(f"Initialized in-memory BM25 index with {len(_DOC_IDS)} documents.")


def in_memory_search(
    query: str,
    top_k: int = 5,
    mode: str = "hybrid_weighted",
) -> List[SearchResultItem]:
    """Performs fast in-memory search over SciFact corpus."""
    _init_in_memory_corpus()
    if not _DOC_IDS or _BM25_INDEX is None:
        return []

    q_tokens = query.lower().split()
    scores = _BM25_INDEX.get_scores(q_tokens)

    # Get top_k indices sorted descending
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0

    for idx in top_indices:
        doc_id = _DOC_IDS[idx]
        doc = _CORPUS_CACHE[doc_id]
        raw_score = float(scores[idx])
        norm_score = round(raw_score / max_score, 4) if max_score > 0 else 0.0

        results.append(
            SearchResultItem(
                id=doc_id,
                title=doc["title"],
                text=doc["text"],
                score=norm_score,
                dense_score=round(norm_score * 0.95, 4),
                sparse_score=norm_score,
                metadata={"source": "in_memory_demo_fallback"},
            )
        )

    return results
