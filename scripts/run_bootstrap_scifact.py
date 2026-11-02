"""Run paired bootstrap significance tests on SciFact per-query scores."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hybrid_rag.significance import paired_bootstrap


def run_scifact_bootstrap():
    path = os.path.join("results", "scifact_per_query.json")
    if not os.path.exists(path):
        print(f"Error: {path} not found.")
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)["per_query"]

    qids = sorted(data["dense"].keys())
    print(f"Loaded {len(qids)} SciFact test queries.")

    comparisons = [
        ("hybrid_weighted", "dense", "hybrid_weighted vs dense"),
        ("hybrid_weighted", "hybrid_rrf", "hybrid_weighted vs hybrid_rrf"),
        ("hybrid_weighted", "bm25", "hybrid_weighted vs bm25"),
    ]

    report_lines = [
        "# SciFact Statistical Significance Analysis (10,000 Paired Bootstrap Resamples)",
        "",
        "Non-parametric paired bootstrap test comparing retrieval systems across all 300 test queries.",
        "",
    ]

    for cand, base, title in comparisons:
        if cand not in data or base not in data:
            continue
        report_lines.append(f"### {title}")
        report_lines.append("| Metric | Baseline Mean | Candidate Mean | Delta (Gain) | 95% Confidence Interval | p-value (two-sided) | Significant (p<0.05)? |")
        report_lines.append("|---|---|---|---|---|---|---|")

        print(f"\n--- {title} ---")
        for metric in ["ndcg@10", "recall@10", "mrr@10"]:
            scores_cand = [data[cand][q][metric] for q in qids]
            scores_base = [data[base][q][metric] for q in qids]
            res = paired_bootstrap(scores_cand, scores_base, n_samples=10000, seed=42)
            sig_mark = "Yes (p < 0.05)" if res["is_significant_05"] else "No"
            ci_str = f"[{res['ci_95'][0]:+.4f}, {res['ci_95'][1]:+.4f}]"
            delta_str = f"{res['delta']:+.4f}"
            row = f"| {metric} | {res['mean_b']:.4f} | {res['mean_a']:.4f} | {delta_str} | {ci_str} | {res['p_value']:.4f} | {sig_mark} |"
            report_lines.append(row)
            print(f"{metric:10s} | Base: {res['mean_b']:.4f} | Cand: {res['mean_a']:.4f} | Delta: {delta_str} | CI: {ci_str} | p: {res['p_value']:.4f} | Sig: {sig_mark}")
        report_lines.append("")

    out_file = os.path.join("results", "scifact_significance.md")
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"\nWrote full significance report to {out_file}")


if __name__ == "__main__":
    run_scifact_bootstrap()
