"""Unit tests for Phase 3: RAG generation, citation extraction, and faithfulness evaluation."""
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hybrid_rag.generation import (
    FaithfulnessEvaluator,
    MockLLMProvider,
    RAGPipeline,
    extract_citations,
    format_rag_prompt,
    get_llm_provider,
)
from hybrid_rag.generation.evaluator import ClaimVerdict, clean_json_response
from service.app.schemas import GenerateRequest, SearchMode


def test_mock_llm_provider_generation():
    provider = MockLLMProvider()
    prompt = """CONTEXT SOURCES:
[1] (ID: doc123 | Title: Cardiology Study)
Elevated LDL cholesterol is directly linked to increased arterial plaque formation.

---
USER QUESTION:
What causes arterial plaque?
"""
    answer = provider.generate(prompt)
    assert len(answer) > 0
    assert "[1]" in answer
    assert "LDL cholesterol" in answer or "arterial plaque" in answer


def test_mock_llm_provider_hallucination_simulation():
    provider = MockLLMProvider(simulate_hallucination=True)
    prompt = """CONTEXT SOURCES:
[1] (ID: doc1)
Hypertension increases risk of stroke.

---
USER QUESTION:
What does hypertension increase?
"""
    answer = provider.generate(prompt)
    assert "coffee cures all viral mutations" in answer


def test_format_rag_prompt():
    docs = [
        {"id": "doc1", "title": "Study A", "text": "Passage one text."},
        {"id": "doc2", "title": "Study B", "text": "Passage two text."},
    ]
    prompt = format_rag_prompt("What is happening?", docs)
    assert "[1] (ID: doc1 | Title: Study A)" in prompt
    assert "[2] (ID: doc2 | Title: Study B)" in prompt
    assert "USER QUESTION:\nWhat is happening?" in prompt


def test_extract_citations():
    text1 = "Statement one [1]. Statement two with multiple sources [1, 2]."
    cits1 = extract_citations(text1)
    assert cits1 == [1, 2]

    text2 = "No citations here."
    assert extract_citations(text2) == []

    text3 = "Complex citation [3, 4] and [1]."
    assert extract_citations(text3) == [1, 3, 4]


def test_clean_json_response():
    raw_md = '```json\n{"faithfulness_score": 0.95}\n```'
    assert clean_json_response(raw_md) == '{"faithfulness_score": 0.95}'


def test_faithfulness_evaluator_grounded_answer():
    evaluator = FaithfulnessEvaluator()
    docs = [
        {
            "id": "doc1",
            "title": "Oncology",
            "text": "BRCA1 mutations significantly increase susceptibility to breast and ovarian cancer.",
        }
    ]
    # Grounded answer directly using context words
    grounded_answer = "BRCA1 mutations increase susceptibility to breast and ovarian cancer. [1]"
    report = evaluator.evaluate_heuristic(docs, grounded_answer)

    assert report.faithfulness_score >= 0.8
    assert report.hallucination_rate <= 0.2
    assert report.verdict == "FAITHFUL"
    assert report.citations_valid is True
    assert 1 in report.citations_found


def test_faithfulness_evaluator_hallucinated_answer():
    evaluator = FaithfulnessEvaluator()
    docs = [
        {
            "id": "doc1",
            "title": "Oncology",
            "text": "BRCA1 mutations significantly increase susceptibility to breast and ovarian cancer.",
        }
    ]
    # Completely unsupported statement
    hallucinated_answer = "Quantum computing algorithms completely eradicate dark matter from cosmological simulations. [1]"
    report = evaluator.evaluate_heuristic(docs, hallucinated_answer)

    assert report.faithfulness_score < 0.5
    assert report.hallucination_rate > 0.5
    assert report.verdict == "HALLUCINATED"


def test_rag_pipeline_end_to_end():
    provider = MockLLMProvider()
    evaluator = FaithfulnessEvaluator()
    pipeline = RAGPipeline(llm_provider=provider, evaluator=evaluator)

    docs = [
        {
            "id": "doc_99",
            "title": "Genomics",
            "text": "CRISPR-Cas9 enables targeted genome modifications in eukaryotic cells.",
        }
    ]

    rag_ans = pipeline.generate(
        query="What enables targeted genome modifications?",
        documents=docs,
        evaluate_faithfulness=True,
    )

    assert rag_ans.query == "What enables targeted genome modifications?"
    assert len(rag_ans.citations) > 0
    assert rag_ans.citations[0].doc_id == "doc_99"
    assert rag_ans.evaluation is not None
    assert "generation_ms" in rag_ans.latency_ms


def test_generate_request_schema():
    req = GenerateRequest(query="Explain mRNA vaccines", mode=SearchMode.HYBRID_WEIGHTED, top_k=3)
    assert req.top_k == 3
    assert req.evaluate_faithfulness is True
    assert req.bm25_weight == 0.25
    assert req.dense_weight == 0.75
