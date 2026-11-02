"""Paired bootstrap significance testing for Information Retrieval metrics.

Implements the standard non-parametric paired bootstrap test (Smucker et al., CIKM 2007).
"""
import numpy as np


def paired_bootstrap(scores_a, scores_b, n_samples=10000, seed=42):
    """
    Computes paired bootstrap significance test between System A (candidate) and System B (baseline).

    Args:
        scores_a: list or array of metric scores for System A across N queries.
        scores_b: list or array of metric scores for System B across the SAME N queries.
        n_samples: number of bootstrap resamples (default: 10,000).
        seed: random seed for reproducibility.

    Returns:
        dict:
            mean_a: float, mean score for system A
            mean_b: float, mean score for system B
            delta: float, mean_a - mean_b
            ci_95: tuple (float, float), 95% bootstrap confidence interval of delta
            p_value: float, two-sided p-value
            p_value_one_sided: float, one-sided p-value (H1: A > B if delta > 0)
            is_significant_05: bool, p_value < 0.05
            is_significant_01: bool, p_value < 0.01
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"Lengths must match: len(scores_a)={len(a)}, len(scores_b)={len(b)}")
    n = len(a)
    if n == 0:
        raise ValueError("Cannot run bootstrap on empty score lists.")

    diff = a - b
    delta_obs = float(np.mean(diff))

    rng = np.random.default_rng(seed)
    # Generate bootstrap sample indices: (n_samples, n)
    indices = rng.integers(0, n, size=(n_samples, n))
    # Compute mean difference for each bootstrap sample
    boot_diffs = np.mean(diff[indices], axis=1)

    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    # Empirical p-value
    # Proportion of bootstrap iterations where delta is on the null side
    if delta_obs > 0:
        p_one_sided = float(np.mean(boot_diffs <= 0))
    elif delta_obs < 0:
        p_one_sided = float(np.mean(boot_diffs >= 0))
    else:
        p_one_sided = 0.5

    p_two_sided = min(1.0, 2.0 * p_one_sided)

    return {
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "delta": round(delta_obs, 4),
        "ci_95": (round(float(ci_low), 4), round(float(ci_high), 4)),
        "p_value": round(p_two_sided, 4),
        "p_value_one_sided": round(p_one_sided, 4),
        "is_significant_05": p_two_sided < 0.05,
        "is_significant_01": p_two_sided < 0.01,
    }


def compare_systems(per_query_data, sys_a, sys_b, metrics=("ndcg@10", "recall@10", "mrr@10")):
    """
    Compares two systems from per_query_data across multiple metrics.

    per_query_data: {
        "retriever_name": { "qid_1": {"ndcg@10": 0.8, ...}, ... },
        ...
    }
    """
    results = {}
    qids = sorted(per_query_data[sys_a].keys())
    for metric in metrics:
        scores_a = [per_query_data[sys_a][qid][metric] for qid in qids]
        scores_b = [per_query_data[sys_b][qid][metric] for qid in qids]
        results[metric] = paired_bootstrap(scores_a, scores_b)
    return results
