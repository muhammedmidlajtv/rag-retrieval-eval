"""BM25, dense, hybrid (RRF / weighted) retrievers and an optional cross-encoder reranker.

Every retriever exposes search(query, k) -> list[(doc_id, score)] sorted best-first.
"""
import re
import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    name = "bm25"

    def __init__(self, doc_ids, texts):
        self.doc_ids = list(doc_ids)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]


class DenseRetriever:
    """`encode(list[str], is_query: bool) -> np.ndarray` keeps this testable without a model."""
    name = "dense"

    def __init__(self, doc_ids, texts=None, encode=None, embeddings=None):
        self.doc_ids = list(doc_ids)
        self.encode = encode
        self._query_cache = {}
        if embeddings is not None:
            emb = np.asarray(embeddings, dtype=np.float32)
        else:
            if texts is None or encode is None:
                raise ValueError("Must provide either precomputed embeddings or texts and encode function")
            emb = np.asarray(encode(list(texts), False), dtype=np.float32)
        self.emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    def search(self, query, k=10):
        if query in self._query_cache:
            q = self._query_cache[query]
        else:
            q = np.asarray(self.encode([query], True), dtype=np.float32)[0]
            q = q / (np.linalg.norm(q) + 1e-12)
            self._query_cache[query] = q
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]


def rrf_fuse(result_lists, k=10, rrf_k=60):
    """Reciprocal Rank Fusion: score = sum(1 / (rrf_k + rank))."""
    fused = {}
    for results in result_lists:
        for rank, (doc_id, _) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])[:k]


def _minmax(results):
    if not results:
        return {}
    scores = [s for _, s in results]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) or 1.0
    return {d: (s - lo) / span for d, s in results}


def weighted_fuse(result_lists, weights, k=10):
    """Min-max normalise each list's scores, then take the weighted sum."""
    fused = {}
    for results, w in zip(result_lists, weights):
        for d, s in _minmax(results).items():
            fused[d] = fused.get(d, 0.0) + w * s
    return sorted(fused.items(), key=lambda x: -x[1])[:k]


class HybridRetriever:
    def __init__(self, retrievers, method="rrf", weights=None, depth=100, rrf_k=60):
        self.retrievers = retrievers
        self.method = method
        self.weights = weights or [1.0 / len(retrievers)] * len(retrievers)
        self.depth = depth
        self.rrf_k = rrf_k
        self.name = f"hybrid_{method}"

    def search(self, query, k=10):
        lists = [r.search(query, self.depth) for r in self.retrievers]
        if self.method == "rrf":
            return rrf_fuse(lists, k, self.rrf_k)
        return weighted_fuse(lists, self.weights, k)


class Reranked:
    """Wraps a retriever; re-scores its top `depth` with a cross-encoder."""

    def __init__(self, base, doc_text, cross_encoder, depth=50):
        self.base, self.doc_text, self.ce, self.depth = base, doc_text, cross_encoder, depth
        self.name = f"{base.name}+rerank"

    def search(self, query, k=10):
        cands = self.base.search(query, self.depth)
        scores = self.ce.predict([(query, self.doc_text[d]) for d, _ in cands])
        order = np.argsort(-np.asarray(scores))[:k]
        return [(cands[i][0], float(scores[i])) for i in order]
