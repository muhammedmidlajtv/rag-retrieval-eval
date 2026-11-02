"""Unit tests for FastAPI schemas, configurations, and endpoint routing."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient
import pytest
from service.app.config import settings
from service.app.main import app
from service.app.schemas import (
    DocumentCreate,
    SearchMode,
    SearchRequest,
    SearchResultItem,
)


def test_search_request_defaults():
    req = SearchRequest(query="cardiovascular disease")
    assert req.mode == SearchMode.HYBRID_WEIGHTED
    assert req.top_k == 10
    assert req.candidate_depth == 100
    assert req.bm25_weight == 0.25
    assert req.dense_weight == 0.75


def test_document_create_schema():
    doc = DocumentCreate(id="doc_1", title="Title", text="Sample text", metadata={"tag": "science"})
    assert doc.id == "doc_1"
    assert doc.text == "Sample text"
    assert doc.metadata["tag"] == "science"


def test_search_result_item_schema():
    item = SearchResultItem(
        id="doc_1",
        title="Title",
        text="Sample text",
        score=0.8521,
        dense_score=0.9123,
        sparse_score=0.6432,
    )
    assert item.score == 0.8521
    assert item.dense_score == 0.9123


def test_config_settings():
    assert settings.embedding_dim == 384
    assert "bge" in settings.embedding_model.lower()
    assert settings.default_bm25_weight == 0.25
    assert settings.default_dense_weight == 0.75
