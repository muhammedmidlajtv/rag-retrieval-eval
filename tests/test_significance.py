import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hybrid_rag.significance import paired_bootstrap, compare_systems


def test_paired_bootstrap_identical():
    scores = [0.5, 0.7, 0.9, 0.2, 0.8]
    res = paired_bootstrap(scores, scores)
    assert res["delta"] == 0.0
    assert res["ci_95"] == (0.0, 0.0)
    assert res["p_value"] == 1.0


def test_paired_bootstrap_strictly_better():
    # System A is consistently better than B
    a = [0.8, 0.9, 0.85, 0.75, 0.95, 0.88, 0.92, 0.87, 0.91, 0.89]
    b = [0.4, 0.5, 0.45, 0.35, 0.55, 0.48, 0.52, 0.47, 0.51, 0.49]
    res = paired_bootstrap(a, b, n_samples=1000)
    assert res["delta"] > 0.35
    assert res["ci_95"][0] > 0.3
    assert res["p_value"] < 0.01
    assert res["is_significant_05"] is True


def test_compare_systems():
    data = {
        "sys1": {"q1": {"ndcg@10": 1.0}, "q2": {"ndcg@10": 0.8}},
        "sys2": {"q1": {"ndcg@10": 0.5}, "q2": {"ndcg@10": 0.4}},
    }
    comp = compare_systems(data, "sys1", "sys2", metrics=["ndcg@10"])
    assert "ndcg@10" in comp
    assert comp["ndcg@10"]["delta"] > 0
