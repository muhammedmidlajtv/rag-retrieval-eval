"""End-to-end RAG pipeline chaining retrieval, answer generation, citation resolution, and faithfulness eval."""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from hybrid_rag.generation.evaluator import EvaluationReport, FaithfulnessEvaluator, extract_citations
from hybrid_rag.generation.prompts import RAG_SYSTEM_PROMPT, format_rag_prompt
from hybrid_rag.generation.provider import BaseLLMProvider, get_llm_provider


@dataclass
class CitationLink:
    index: int
    doc_id: str
    title: Optional[str]
    excerpt: str


@dataclass
class RAGAnswer:
    query: str
    answer: str
    citations: List[CitationLink]
    sources: List[Dict[str, Any]]
    evaluation: Optional[EvaluationReport] = None
    latency_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "citations": [
                {
                    "index": c.index,
                    "doc_id": c.doc_id,
                    "title": c.title,
                    "excerpt": c.excerpt,
                }
                for c in self.citations
            ],
            "sources": self.sources,
            "evaluation": self.evaluation.to_dict() if self.evaluation else None,
            "latency_ms": self.latency_ms,
        }


class RAGPipeline:
    """Production RAG execution pipeline."""

    def __init__(
        self,
        llm_provider: Optional[BaseLLMProvider] = None,
        evaluator: Optional[FaithfulnessEvaluator] = None,
    ):
        self.llm_provider = llm_provider or get_llm_provider()
        self.evaluator = evaluator or FaithfulnessEvaluator()

    def _resolve_citations(
        self, answer: str, documents: List[Dict[str, Any]]
    ) -> List[CitationLink]:
        indices = extract_citations(answer)
        links = []
        for idx in indices:
            if 1 <= idx <= len(documents):
                doc = documents[idx - 1]
                text = doc.get("text", "")
                excerpt = text[:200] + ("..." if len(text) > 200 else "")
                links.append(
                    CitationLink(
                        index=idx,
                        doc_id=doc.get("id", str(idx)),
                        title=doc.get("title"),
                        excerpt=excerpt,
                    )
                )
        return links

    def generate(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        evaluate_faithfulness: bool = True,
        temperature: float = 0.0,
    ) -> RAGAnswer:
        """Synchronously generate an answer from retrieved documents and evaluate it."""
        t0 = time.perf_counter()
        prompt = format_rag_prompt(query, documents)

        t_gen_start = time.perf_counter()
        raw_answer = self.llm_provider.generate(
            prompt=prompt,
            system_instruction=RAG_SYSTEM_PROMPT,
            temperature=temperature,
        )
        t_gen_end = time.perf_counter()
        gen_ms = (t_gen_end - t_gen_start) * 1000.0

        citations = self._resolve_citations(raw_answer, documents)

        eval_ms = 0.0
        evaluation: Optional[EvaluationReport] = None
        if evaluate_faithfulness:
            t_eval_start = time.perf_counter()
            evaluation = self.evaluator.evaluate(
                documents=documents,
                answer=raw_answer,
                llm_provider=self.llm_provider,
            )
            eval_ms = (time.perf_counter() - t_eval_start) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0

        return RAGAnswer(
            query=query,
            answer=raw_answer,
            citations=citations,
            sources=documents,
            evaluation=evaluation,
            latency_ms={
                "generation_ms": round(gen_ms, 2),
                "evaluation_ms": round(eval_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )

    async def async_generate(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        evaluate_faithfulness: bool = True,
        temperature: float = 0.0,
    ) -> RAGAnswer:
        """Asynchronously generate an answer from retrieved documents and evaluate it."""
        t0 = time.perf_counter()
        prompt = format_rag_prompt(query, documents)

        t_gen_start = time.perf_counter()
        raw_answer = await self.llm_provider.async_generate(
            prompt=prompt,
            system_instruction=RAG_SYSTEM_PROMPT,
            temperature=temperature,
        )
        t_gen_end = time.perf_counter()
        gen_ms = (t_gen_end - t_gen_start) * 1000.0

        citations = self._resolve_citations(raw_answer, documents)

        eval_ms = 0.0
        evaluation: Optional[EvaluationReport] = None
        if evaluate_faithfulness:
            t_eval_start = time.perf_counter()
            # If using mock or heuristic, synchronous is instantaneous; otherwise can wrap
            evaluation = self.evaluator.evaluate(
                documents=documents,
                answer=raw_answer,
                llm_provider=self.llm_provider,
            )
            eval_ms = (time.perf_counter() - t_eval_start) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0

        return RAGAnswer(
            query=query,
            answer=raw_answer,
            citations=citations,
            sources=documents,
            evaluation=evaluation,
            latency_ms={
                "generation_ms": round(gen_ms, 2),
                "evaluation_ms": round(eval_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )

