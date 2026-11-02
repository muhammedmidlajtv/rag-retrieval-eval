"""Run the retrieval ablation on a BEIR dataset and write results/ (json + markdown table).

Usage:
    python run_eval.py --dataset scifact
    python run_eval.py --dataset fiqa --rerank
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from hybrid_rag.metrics import recall_at_k, mrr_at_k, ndcg_at_k
from hybrid_rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, Reranked
from hybrid_rag.significance import paired_bootstrap

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_beir(name, split):
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
    path = util.download_and_unzip(url, "datasets")
    return GenericDataLoader(path).load(split=split)  # corpus, queries, qrels


def evaluate(retriever, queries, qrels, k=10):
    rec, mrr, ndcg, lat = [], [], [], []
    per_query = {}
    for qid, qtext in queries.items():
        if qid not in qrels:
            continue
        t0 = time.perf_counter()
        ranked = [d for d, _ in retriever.search(qtext, k)]
        lat_ms = (time.perf_counter() - t0) * 1000
        q_rec = recall_at_k(ranked, qrels[qid], k)
        q_mrr = mrr_at_k(ranked, qrels[qid], k)
        q_ndcg = ndcg_at_k(ranked, qrels[qid], k)
        lat.append(lat_ms)
        rec.append(q_rec)
        mrr.append(q_mrr)
        ndcg.append(q_ndcg)
        per_query[qid] = {
            "recall@10": round(float(q_rec), 4),
            "mrr@10": round(float(q_mrr), 4),
            "ndcg@10": round(float(q_ndcg), 4),
            "latency_ms": round(float(lat_ms), 2),
            "ranked": ranked,
        }
    return {
        "retriever": retriever.name,
        "recall@10": round(float(np.mean(rec)), 4),
        "mrr@10": round(float(np.mean(mrr)), 4),
        "ndcg@10": round(float(np.mean(ndcg)), 4),
        "p50_ms": round(float(np.percentile(lat, 50)), 1),
        "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "n_queries": len(lat),
        "per_query": per_query,
    }


def run_significance_tests(per_query_by_sys, baseline_name="dense", candidate_name="hybrid_weighted"):
    if baseline_name not in per_query_by_sys or candidate_name not in per_query_by_sys:
        return None
    qids = sorted(per_query_by_sys[baseline_name].keys())
    sig_report = []
    for metric in ["ndcg@10", "recall@10", "mrr@10"]:
        scores_base = [per_query_by_sys[baseline_name][q][metric] for q in qids]
        scores_cand = [per_query_by_sys[candidate_name][q][metric] for q in qids]
        res = paired_bootstrap(scores_cand, scores_base)
        sig_report.append({
            "metric": metric,
            "candidate": candidate_name,
            "baseline": baseline_name,
            "cand_mean": res["mean_a"],
            "base_mean": res["mean_b"],
            "delta": res["delta"],
            "ci_95": res["ci_95"],
            "p_value": res["p_value"],
            "p_value_one_sided": res["p_value_one_sided"],
            "significant_05": res["is_significant_05"],
        })
    return sig_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--reranker_model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--no_cache", action="store_true")
    args = ap.parse_args()

    corpus, queries, qrels = load_beir(args.dataset, args.split)
    doc_ids = list(corpus.keys())
    doc_text = {d: (corpus[d].get("title", "") + " " + corpus[d]["text"]).strip() for d in doc_ids}
    texts = [doc_text[d] for d in doc_ids]

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(args.model)
    use_prefix = "bge" in args.model.lower()

    def encode(batch, is_query):
        if is_query and use_prefix:
            batch = [BGE_QUERY_PREFIX + b for b in batch]
        return st.encode(batch, batch_size=64, show_progress_bar=not is_query)

    # Embedding disk caching
    cache_dir = os.path.join("datasets", "cache")
    os.makedirs(cache_dir, exist_ok=True)
    model_slug = args.model.replace("/", "_")
    emb_path = os.path.join(cache_dir, f"{args.dataset}_{model_slug}_corpus_emb.npy")
    doc_ids_path = os.path.join(cache_dir, f"{args.dataset}_doc_ids.json")

    corpus_emb = None
    if not args.no_cache and os.path.exists(emb_path) and os.path.exists(doc_ids_path):
        with open(doc_ids_path, "r") as f:
            cached_ids = json.load(f)
        if cached_ids == doc_ids:
            print(f"Loading cached embeddings from {emb_path}...")
            corpus_emb = np.load(emb_path)

    if corpus_emb is None:
        print(f"Encoding {len(doc_ids)} docs with {args.model}...")
        corpus_emb = encode(texts, is_query=False)
        np.save(emb_path, corpus_emb)
        with open(doc_ids_path, "w") as f:
            json.dump(doc_ids, f)
        print(f"Saved cached embeddings to {emb_path}")

    print(f"{len(doc_ids)} docs, {len(queries)} queries. Indexing...")
    bm25 = BM25Retriever(doc_ids, texts)
    dense = DenseRetriever(doc_ids, texts=None, encode=encode, embeddings=corpus_emb)

    systems = [
        bm25,
        dense,
        HybridRetriever([bm25, dense], method="rrf"),
        HybridRetriever([bm25, dense], method="weighted", weights=[0.3, 0.7]),
    ]
    if args.rerank:
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(args.reranker_model)
        systems.append(Reranked(systems[2], doc_text, ce))

    eval_outputs = [evaluate(s, queries, qrels) for s in systems]

    # Separate per_query data from summary metrics
    results_summary = []
    per_query_by_sys = {}
    for out in eval_outputs:
        per_query_by_sys[out["retriever"]] = out["per_query"]
        summary = {k: v for k, v in out.items() if k != "per_query"}
        results_summary.append(summary)

    os.makedirs("results", exist_ok=True)
    with open(f"results/{args.dataset}.json", "w") as f:
        json.dump({"model": args.model, "results": results_summary}, f, indent=2)

    with open(f"results/{args.dataset}_per_query.json", "w") as f:
        json.dump({"model": args.model, "per_query": per_query_by_sys}, f, indent=2)

    cols = ["retriever", "recall@10", "mrr@10", "ndcg@10", "p50_ms", "p95_ms"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in results_summary]
    table = "\n".join(lines)
    with open(f"results/{args.dataset}.md", "w") as f:
        f.write(table + "\n")
    print("\n" + table)

    # Paired Bootstrap Significance Testing
    print("\nRunning Paired Bootstrap Significance Tests (10,000 resamples)...")
    sig_report = run_significance_tests(per_query_by_sys, baseline_name="dense", candidate_name="hybrid_weighted")
    if sig_report:
        sig_lines = [
            "\n### Statistical Significance: hybrid_weighted vs dense (Paired Bootstrap)",
            "| Metric | dense (Baseline) | hybrid_weighted | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Significant (p<0.05)? |",
            "|---|---|---|---|---|---|---|",
        ]
        for s in sig_report:
            sig_mark = "Yes (p < 0.05)" if s["significant_05"] else "No"
            ci_str = f"[{s['ci_95'][0]:+.4f}, {s['ci_95'][1]:+.4f}]"
            delta_str = f"{s['delta']:+.4f}"
            sig_lines.append(f"| {s['metric']} | {s['base_mean']:.4f} | {s['cand_mean']:.4f} | {delta_str} | {ci_str} | {s['p_value']:.4f} | {sig_mark} |")
        sig_table = "\n".join(sig_lines)
        with open(f"results/{args.dataset}_significance.md", "w", encoding="utf-8") as f:
            f.write(sig_table + "\n")
        print(sig_table)



if __name__ == "__main__":
    main()
