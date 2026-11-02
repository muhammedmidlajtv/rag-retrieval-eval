"""Hyperparameter tuning of hybrid fusion weights on FiQA dev split, evaluated on test split.

Protocol:
1. Sweep BM25 weight w in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
   where Dense weight = 1.0 - w.
2. Select optimal w* maximizing nDCG@10 on FiQA DEV split.
3. Evaluate tuned retriever with w* on FiQA TEST split.
4. Run paired bootstrap significance test (tuned hybrid vs dense) on test split.
"""
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hybrid_rag.metrics import recall_at_k, mrr_at_k, ndcg_at_k
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever, weighted_fuse
from hybrid_rag.significance import paired_bootstrap

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def main():
    dataset = "fiqa"
    cache_dir = os.path.join("datasets", "cache")
    emb_path = os.path.join(cache_dir, f"{dataset}_BAAI_bge-small-en-v1.5_corpus_emb.npy")
    doc_ids_path = os.path.join(cache_dir, f"{dataset}_doc_ids.json")

    if not os.path.exists(emb_path):
        print(f"Error: Cached embeddings not found at {emb_path}.")
        return

    print("Loading BEIR FiQA dataset (both dev and test splits)...")
    from beir.datasets.data_loader import GenericDataLoader
    dataset_path = os.path.join("datasets", dataset)
    corpus, dev_queries, dev_qrels = GenericDataLoader(dataset_path).load(split="dev")
    _, test_queries, test_qrels = GenericDataLoader(dataset_path).load(split="test")

    doc_ids = list(corpus.keys())
    doc_text = {d: (corpus[d].get("title", "") + " " + corpus[d]["text"]).strip() for d in doc_ids}
    texts = [doc_text[d] for d in doc_ids]

    print(f"Loading cached corpus embeddings from {emb_path}...")
    corpus_emb = np.load(emb_path)

    print("Initializing SentenceTransformer for query encoding...")
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("BAAI/bge-small-en-v1.5")

    def encode(batch, is_query):
        if is_query:
            batch = [BGE_QUERY_PREFIX + b for b in batch]
        return st.encode(batch, batch_size=64, show_progress_bar=False)

    print("Building BM25 and Dense indexes in memory...")
    bm25 = BM25Retriever(doc_ids, texts)
    dense = DenseRetriever(doc_ids, texts=None, encode=encode, embeddings=corpus_emb)

    # Pre-retrieve top-100 candidates for dev queries to make weight sweep instantaneous
    print(f"\nRetrieving top-100 candidates for {len(dev_queries)} DEV queries...")
    dev_bm25_top = {}
    dev_dense_top = {}
    valid_dev_qids = [q for q in dev_queries if q in dev_qrels]
    for qid in valid_dev_qids:
        qtext = dev_queries[qid]
        dev_bm25_top[qid] = bm25.search(qtext, k=100)
        dev_dense_top[qid] = dense.search(qtext, k=100)

    # 1. Sweep weights on DEV split
    weights_to_try = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    dev_results = []

    print("\n--- Sweeping BM25 Weight on FiQA DEV Split ---")
    for w_bm25 in weights_to_try:
        w_dense = round(1.0 - w_bm25, 2)
        ndcgs, recalls, mrrs = [], [], []
        for qid in valid_dev_qids:
            b_list = dev_bm25_top[qid]
            d_list = dev_dense_top[qid]
            if w_bm25 == 0.0:
                ranked = [d for d, _ in d_list[:10]]
            else:
                fused = weighted_fuse([b_list, d_list], [w_bm25, w_dense], k=10)
                ranked = [d for d, _ in fused]
            q_rels = dev_qrels[qid]
            ndcgs.append(ndcg_at_k(ranked, q_rels, 10))
            recalls.append(recall_at_k(ranked, q_rels, 10))
            mrrs.append(mrr_at_k(ranked, q_rels, 10))

        mean_ndcg = float(np.mean(ndcgs))
        mean_rec = float(np.mean(recalls))
        mean_mrr = float(np.mean(mrrs))
        dev_results.append({
            "w_bm25": w_bm25,
            "w_dense": w_dense,
            "ndcg@10": round(mean_ndcg, 4),
            "recall@10": round(mean_rec, 4),
            "mrr@10": round(mean_mrr, 4),
        })
        print(f"Weight [BM25: {w_bm25:4.2f} / Dense: {w_dense:4.2f}] -> nDCG@10: {mean_ndcg:.4f} | Recall@10: {mean_rec:.4f} | MRR@10: {mean_mrr:.4f}")

    best_dev = max(dev_results, key=lambda x: x["ndcg@10"])
    opt_w_bm25 = best_dev["w_bm25"]
    opt_w_dense = best_dev["w_dense"]
    print(f"\n🏆 Optimal Weights on DEV Split: BM25 = {opt_w_bm25}, Dense = {opt_w_dense} (nDCG@10 = {best_dev['ndcg@10']})")

    # 2. Evaluate on TEST split
    print(f"\nEvaluating optimal weights strictly ONCE on TEST split ({len(test_queries)} queries)...")
    valid_test_qids = [q for q in test_queries if q in test_qrels]
    test_dense_scores = {"ndcg": [], "recall": [], "mrr": []}
    test_tuned_scores = {"ndcg": [], "recall": [], "mrr": []}

    for qid in valid_test_qids:
        qtext = test_queries[qid]
        b_list = bm25.search(qtext, k=100)
        d_list = dense.search(qtext, k=100)

        # Baseline: pure dense (w=0.0)
        ranked_dense = [d for d, _ in d_list[:10]]
        # Tuned hybrid: opt_w
        if opt_w_bm25 == 0.0:
            ranked_tuned = ranked_dense
        else:
            fused = weighted_fuse([b_list, d_list], [opt_w_bm25, opt_w_dense], k=10)
            ranked_tuned = [d for d, _ in fused]

        q_rels = test_qrels[qid]
        test_dense_scores["ndcg"].append(ndcg_at_k(ranked_dense, q_rels, 10))
        test_dense_scores["recall"].append(recall_at_k(ranked_dense, q_rels, 10))
        test_dense_scores["mrr"].append(mrr_at_k(ranked_dense, q_rels, 10))

        test_tuned_scores["ndcg"].append(ndcg_at_k(ranked_tuned, q_rels, 10))
        test_tuned_scores["recall"].append(recall_at_k(ranked_tuned, q_rels, 10))
        test_tuned_scores["mrr"].append(mrr_at_k(ranked_tuned, q_rels, 10))

    # 3. Significance test on TEST split
    sig_test = paired_bootstrap(test_tuned_scores["ndcg"], test_dense_scores["ndcg"], n_samples=10000)
    sig_rec = paired_bootstrap(test_tuned_scores["recall"], test_dense_scores["recall"], n_samples=10000)
    sig_mrr = paired_bootstrap(test_tuned_scores["mrr"], test_dense_scores["mrr"], n_samples=10000)

    # 4. Format Report
    report = [
        "# FiQA Fusion Weight Sweep & Generalization Analysis",
        "",
        "To prevent data leakage, fusion weights were swept across `[0.0, 0.5]` on the **FiQA DEV split**.",
        f"The optimal hyperparameter was selected based on dev nDCG@10, and evaluated strictly once on the **TEST split**.",
        "",
        "## 1. DEV Split Sweep Results",
        "| BM25 Weight | Dense Weight | nDCG@10 | Recall@10 | MRR@10 |",
        "|---|---|---|---|---|",
    ]
    for r in dev_results:
        mark = " 🏆 (Best)" if r["w_bm25"] == opt_w_bm25 else ""
        report.append(f"| {r['w_bm25']:.2f} | {r['w_dense']:.2f} | {r['ndcg@10']:.4f}{mark} | {r['recall@10']:.4f} | {r['mrr@10']:.4f} |")

    report.extend([
        "",
        f"## 2. TEST Split Generalization (Optimal Weights: BM25 {opt_w_bm25} / Dense {opt_w_dense})",
        "| Metric | Pure Dense (Baseline) | Tuned Hybrid | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Statistically Significant (p < 0.05)? |",
        "|---|---|---|---|---|---|---|",
        f"| ndcg@10 | {sig_test['mean_b']:.4f} | {sig_test['mean_a']:.4f} | {sig_test['delta']:+.4f} | [{sig_test['ci_95'][0]:+.4f}, {sig_test['ci_95'][1]:+.4f}] | {sig_test['p_value']:.4f} | {'Yes' if sig_test['is_significant_05'] else 'No'} |",
        f"| recall@10 | {sig_rec['mean_b']:.4f} | {sig_rec['mean_a']:.4f} | {sig_rec['delta']:+.4f} | [{sig_rec['ci_95'][0]:+.4f}, {sig_rec['ci_95'][1]:+.4f}] | {sig_rec['p_value']:.4f} | {'Yes' if sig_rec['is_significant_05'] else 'No'} |",
        f"| mrr@10 | {sig_mrr['mean_b']:.4f} | {sig_mrr['mean_a']:.4f} | {sig_mrr['delta']:+.4f} | [{sig_mrr['ci_95'][0]:+.4f}, {sig_mrr['ci_95'][1]:+.4f}] | {sig_mrr['p_value']:.4f} | {'Yes' if sig_mrr['is_significant_05'] else 'No'} |",
        "",
        "## 3. Engineering Conclusion",
        f"- **Hyperparameter Selection:** On the dev set, the optimal balance was BM25 = {opt_w_bm25} / Dense = {opt_w_dense}.",
        f"- **Generalization to Test:** On the test set, the tuned hybrid yielded an nDCG delta of {sig_test['delta']:+.4f} with p = {sig_test['p_value']:.4f}.",
    ])

    out_file = os.path.join("results", "fiqa_tuning.md")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nWrote tuning report to {out_file}")


if __name__ == "__main__":
    main()
