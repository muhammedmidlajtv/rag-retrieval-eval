import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hybrid_rag.metrics import recall_at_k, mrr_at_k, ndcg_at_k
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, rrf_fuse, weighted_fuse


def test_metrics():
    rels = {"a": 1, "b": 1}
    assert recall_at_k(["x", "a", "y"], rels, 3) == 0.5
    assert mrr_at_k(["x", "a", "y"], rels, 3) == 0.5
    assert mrr_at_k(["x", "y"], rels, 2) == 0.0
    assert abs(ndcg_at_k(["a", "b"], rels, 2) - 1.0) < 1e-9
    assert ndcg_at_k(["x", "y"], rels, 2) == 0.0


def test_rrf_prefers_docs_in_both_lists():
    a = [("d1", 9), ("d2", 8), ("d3", 7)]
    b = [("d3", 5), ("d1", 4), ("d4", 3)]
    fused = [d for d, _ in rrf_fuse([a, b], k=4)]
    assert fused[0] == "d1"
    assert set(fused[:2]) == {"d1", "d3"}


def test_weighted_fuse_respects_weights():
    a = [("d1", 1.0), ("d2", 0.0)]
    b = [("d2", 1.0), ("d1", 0.0)]
    assert weighted_fuse([a, b], [0.9, 0.1], k=1)[0][0] == "d1"
    assert weighted_fuse([a, b], [0.1, 0.9], k=1)[0][0] == "d2"


def _fake_encode(batch, is_query):
    # bag-of-letters embedding: deterministic stand-in for a real model
    out = np.zeros((len(batch), 26), dtype=np.float32)
    for i, t in enumerate(batch):
        for ch in t.lower():
            if "a" <= ch <= "z":
                out[i, ord(ch) - 97] += 1
    return out


def test_end_to_end_small_corpus():
    ids = ["cat", "dog", "car"]
    texts = ["the cat sat on the mat", "a dog barked loudly", "the red car drove fast"]
    bm25 = BM25Retriever(ids, texts)
    dense = DenseRetriever(ids, texts, _fake_encode)
    hybrid = HybridRetriever([bm25, dense], method="rrf", depth=3)
    assert bm25.search("dog barked", 1)[0][0] == "dog"
    assert hybrid.search("dog barked", 1)[0][0] == "dog"
    assert len(hybrid.search("anything", 3)) <= 3
