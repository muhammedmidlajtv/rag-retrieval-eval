"""Unit tests for Phase 4: Interactive Web UI endpoints and in-memory demo fallback."""
import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from service.app.main import app
from service.app.in_memory import in_memory_search


def test_ui_index_served():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Hybrid RAG Explorer" in resp.text
    assert "RAG Playground" in resp.text


def test_ui_benchmarks_endpoint():
    client = TestClient(app)
    resp = client.get("/api/v1/ui/benchmarks")
    assert resp.status_code == 200
    data = resp.json()
    assert "scifact" in data
    assert "fiqa" in data
    assert "generation_eval" in data


def test_in_memory_search_fallback():
    results = in_memory_search("cardiovascular disease and cholesterol", top_k=3)
    assert len(results) > 0
    assert results[0].score > 0.0
    assert len(results[0].text) > 0


def test_generate_endpoint_with_fallback():
    client = TestClient(app)
    payload = {
        "query": "Does LDL cholesterol cause cardiovascular disease?",
        "mode": "hybrid_weighted",
        "top_k": 3,
        "bm25_weight": 0.25,
        "dense_weight": 0.75,
        "evaluate_faithfulness": True,
    }
    resp = client.post("/api/v1/generate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == payload["query"]
    assert len(data["answer"]) > 0
    assert len(data["sources"]) > 0
    assert data["evaluation"] is not None
    assert "faithfulness_score" in data["evaluation"]

