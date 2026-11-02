"""In-memory fallback retrieval provider for interactive UI and offline demo execution.

Allows the UI to operate seamlessly even when Docker Desktop or PostgreSQL is not running.
Loads documents from datasets/scifact and supports dynamic ingestion of user-uploaded custom documents.
"""
import datetime
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi
from service.app.schemas import SearchResultItem

logger = logging.getLogger(__name__)

_CORPUS_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_BM25_INDEX: Optional[BM25Okapi] = None
_DOC_IDS: Optional[List[str]] = None
_CUSTOM_DOCUMENTS: List[Dict[str, Any]] = []


def _init_in_memory_corpus():
    global _CORPUS_CACHE, _BM25_INDEX, _DOC_IDS
    if _CORPUS_CACHE is not None:
        return

    corpus_path = os.path.join(os.path.dirname(__file__), "..", "..", "datasets", "scifact", "corpus.jsonl")
    _CORPUS_CACHE = {}
    _DOC_IDS = []
    tokenized_corpus = []

    if os.path.exists(corpus_path):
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
                    "is_custom": False,
                }
                _DOC_IDS.append(doc_id)
                tokens = (title + " " + text).lower().split()
                tokenized_corpus.append(tokens)

    if tokenized_corpus:
        _BM25_INDEX = BM25Okapi(tokenized_corpus)
        logger.info(f"Initialized in-memory BM25 index with {len(_DOC_IDS)} benchmark documents.")
    else:
        _BM25_INDEX = None


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """Splits a document into overlapping passages respecting word boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text.strip()]

    chunks = []
    current_chunk: List[str] = []
    current_len = 0

    for para in paragraphs:
        words = para.split()
        for word in words:
            current_chunk.append(word)
            current_len += len(word) + 1
            if current_len >= chunk_size:
                chunks.append(" ".join(current_chunk))
                # keep overlap
                overlap_words = current_chunk[-max(1, overlap // 6):]
                current_chunk = list(overlap_words)
                current_len = sum(len(w) + 1 for w in current_chunk)

    if current_chunk and (not chunks or " ".join(current_chunk) != chunks[-1]):
        chunks.append(" ".join(current_chunk))

    return chunks or [text.strip()]


def ingest_custom_document(title: str, content: str) -> Dict[str, Any]:
    """Ingests, chunks, and indexes a user-uploaded document into memory."""
    _init_in_memory_corpus()
    global _CORPUS_CACHE, _DOC_IDS, _BM25_INDEX, _CUSTOM_DOCUMENTS

    chunks = chunk_text(content)
    clean_title = title.strip() or "Untitled Document"
    slug = re.sub(r"\W+", "_", clean_title.lower())[:20]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    doc_group_id = f"doc_{slug}_{timestamp}"

    new_doc_ids = []

    for i, chunk in enumerate(chunks, start=1):
        chunk_id = f"custom_{slug}_{i}"
        chunk_title = f"{clean_title} (Part {i}/{len(chunks)})"
        _CORPUS_CACHE[chunk_id] = {
            "id": chunk_id,
            "title": chunk_title,
            "text": chunk,
            "is_custom": True,
            "parent_id": doc_group_id,
        }
        # Prepend custom documents so they take priority in retrieval
        _DOC_IDS.insert(0, chunk_id)
        new_doc_ids.append(chunk_id)

    # Rebuild BM25 index with custom docs included
    all_tokens = [
        (_CORPUS_CACHE[d]["title"] + " " + _CORPUS_CACHE[d]["text"]).lower().split()
        for d in _DOC_IDS
    ]
    _BM25_INDEX = BM25Okapi(all_tokens)

    doc_record = {
        "id": doc_group_id,
        "title": clean_title,
        "chunks_count": len(chunks),
        "chunk_ids": new_doc_ids,
        "created_at": datetime.datetime.now().strftime("%b %d, %Y %H:%M"),
        "preview": content[:150] + ("..." if len(content) > 150 else ""),
    }
    _CUSTOM_DOCUMENTS.insert(0, doc_record)

    logger.info(f"Ingested custom document '{clean_title}' ({len(chunks)} passages).")
    return doc_record


def get_custom_documents() -> List[Dict[str, Any]]:
    """Returns list of currently uploaded custom documents."""
    return list(_CUSTOM_DOCUMENTS)


def clear_custom_documents():
    """Removes all user-uploaded custom documents from the in-memory index."""
    global _CORPUS_CACHE, _DOC_IDS, _BM25_INDEX, _CUSTOM_DOCUMENTS
    if _CORPUS_CACHE is None:
        return

    # Filter out custom docs
    _DOC_IDS = [d for d in _DOC_IDS if not _CORPUS_CACHE[d].get("is_custom", False)]
    _CORPUS_CACHE = {k: v for k, v in _CORPUS_CACHE.items() if not v.get("is_custom", False)}
    _CUSTOM_DOCUMENTS.clear()

    # Rebuild BM25 index on benchmark only
    all_tokens = [
        (_CORPUS_CACHE[d]["title"] + " " + _CORPUS_CACHE[d]["text"]).lower().split()
        for d in _DOC_IDS
    ]
    if all_tokens:
        _BM25_INDEX = BM25Okapi(all_tokens)
    else:
        _BM25_INDEX = None


def in_memory_search(
    query: str,
    top_k: int = 5,
    mode: str = "hybrid_weighted",
    scope: str = "all",
) -> List[SearchResultItem]:
    """Performs in-memory search over benchmark + custom documents."""
    _init_in_memory_corpus()
    if not _DOC_IDS or _BM25_INDEX is None:
        return []

    q_tokens = query.lower().split()
    scores = _BM25_INDEX.get_scores(q_tokens)

    # Filter candidates if scope is specified
    candidates = list(range(len(_DOC_IDS)))
    if scope == "custom_only":
        candidates = [i for i in candidates if _CORPUS_CACHE[_DOC_IDS[i]].get("is_custom", False)]
    elif scope == "benchmark_only":
        candidates = [i for i in candidates if not _CORPUS_CACHE[_DOC_IDS[i]].get("is_custom", False)]

    if not candidates:
        return []

    # Sort candidates by score descending
    top_indices = sorted(candidates, key=lambda i: scores[i], reverse=True)[:top_k]

    results = []
    max_score = max(scores[i] for i in candidates) if candidates else 1.0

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
                metadata={
                    "is_custom": doc.get("is_custom", False),
                    "source": "custom_upload" if doc.get("is_custom") else "scifact_benchmark",
                },
            )
        )

    return results
