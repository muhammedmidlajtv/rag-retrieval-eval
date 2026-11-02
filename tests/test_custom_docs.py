"""Unit tests for user custom document ingestion, indexing, and scoped RAG generation."""
import os
import sys
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from service.app.main import app
from service.app.in_memory import clear_custom_documents


@pytest.fixture(autouse=True)
def cleanup():
    yield
    clear_custom_documents()


def test_custom_document_upload_and_query():
    client = TestClient(app)

    # 1. Upload custom document
    sample_text = """
    Project Chronos is a next-generation decentralized time-series ledger developed by Acme Corp in 2026.
    The consensus mechanism relies on Proof-of-Elapsed-Duration (PoED) rather than traditional Proof-of-Work.
    Throughput benchmarks achieve up to 85,000 transactions per second under peak distributed network load.
    The primary encryption standard utilized is Post-Quantum Lattice Kyber-768.
    """

    upload_payload = {
        "title": "Project Chronos Whitepaper",
        "content": sample_text.strip(),
    }

    upload_resp = client.post("/api/v1/documents/custom", json=upload_payload)
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    assert upload_data["title"] == "Project Chronos Whitepaper"
    assert upload_data["chunks_count"] >= 1

    # 2. List custom documents
    list_resp = client.get("/api/v1/documents/custom")
    assert list_resp.status_code == 200
    docs = list_resp.json()
    assert len(docs) == 1
    assert docs[0]["title"] == "Project Chronos Whitepaper"

    # 3. Query custom document with scope='custom_only'
    gen_payload = {
        "query": "What consensus mechanism does Project Chronos use?",
        "mode": "hybrid_weighted",
        "scope": "custom_only",
        "top_k": 3,
        "evaluate_faithfulness": True,
    }

    gen_resp = client.post("/api/v1/generate", json=gen_payload)
    assert gen_resp.status_code == 200
    gen_data = gen_resp.json()

    assert len(gen_data["sources"]) > 0
    # Sources should be from custom document
    assert any("Chronos" in s["title"] for s in gen_data["sources"])
    assert "Proof-of-Elapsed-Duration" in gen_data["sources"][0]["text"]
    assert "answer" in gen_data
    assert len(gen_data["citations"]) > 0
    assert gen_data["evaluation"] is not None

    # 4. Clear custom documents
    del_resp = client.delete("/api/v1/documents/custom")
    assert del_resp.status_code == 200

    list_after = client.get("/api/v1/documents/custom").json()
    assert len(list_after) == 0
