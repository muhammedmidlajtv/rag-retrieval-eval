"""Faithfulness, Groundedness, and Hallucination Evaluator for RAG."""
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set
from hybrid_rag.generation.prompts import FAITHFULNESS_JUDGE_PROMPT

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CITATION_PATTERN = re.compile(r"\[(\d+(?:,\s*\d+)*)\]")
_TOKEN_PATTERN = re.compile(r"\b\w{3,}\b")


@dataclass
class ClaimVerdict:
    claim: str
    supported: bool
    citation_index: Optional[int] = None
    reasoning: str = ""


@dataclass
class EvaluationReport:
    faithfulness_score: float
    hallucination_rate: float
    total_claims: int
    supported_claims: int
    verdict: str  # "FAITHFUL", "PARTIALLY_FAITHFUL", "HALLUCINATED"
    claims: List[ClaimVerdict] = field(default_factory=list)
    citations_found: List[int] = field(default_factory=list)
    citations_valid: bool = True
    context_utilization: float = 0.0
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["claims"] = [asdict(c) for c in self.claims]
        return d


def extract_citations(text: str) -> List[int]:
    """Extracts all referenced numeric citation indices from answer text."""
    indices: Set[int] = set()
    for match in _CITATION_PATTERN.finditer(text):
        group = match.group(1)
        for part in group.split(","):
            part = part.strip()
            if part.isdigit():
                indices.add(int(part))
    return sorted(indices)


def clean_json_response(raw_text: str) -> str:
    """Strips markdown code fences and cleans raw text for JSON parsing."""
    text = raw_text.strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    return text


class FaithfulnessEvaluator:
    """Evaluates answer faithfulness and hallucination rate."""

    def __init__(self, default_tolerance: float = 0.35):
        self.default_tolerance = default_tolerance

    def evaluate_with_llm(
        self,
        documents: List[Dict[str, Any]],
        answer: str,
        llm_provider: Any,
    ) -> EvaluationReport:
        """Evaluates groundedness using an LLM-as-a-judge."""
        # Format sources
        source_texts = []
        for idx, doc in enumerate(documents, start=1):
            source_texts.append(f"[{idx}] {doc.get('title', '')}\n{doc.get('text', '')}")
        sources_str = "\n\n".join(source_texts)

        prompt = FAITHFULNESS_JUDGE_PROMPT.format(sources=sources_str, answer=answer)
        raw_response = llm_provider.generate(prompt=prompt, temperature=0.0)
        cleaned = clean_json_response(raw_response)

        try:
            data = json.loads(cleaned)
            claims_data = data.get("claims", [])
            claims = [
                ClaimVerdict(
                    claim=c.get("claim", ""),
                    supported=bool(c.get("supported", False)),
                    citation_index=c.get("citation_index"),
                    reasoning=c.get("reasoning", ""),
                )
                for c in claims_data
            ]
            total = len(claims)
            supported = sum(1 for c in claims if c.supported)
            score = float(data.get("faithfulness_score", (supported / total) if total > 0 else 1.0))
            score = max(0.0, min(1.0, score))
            verdict = data.get("verdict", "FAITHFUL" if score >= 0.8 else "PARTIALLY_FAITHFUL" if score >= 0.5 else "HALLUCINATED")

            citations = extract_citations(answer)
            valid_citations = all(1 <= c <= len(documents) for c in citations)
            utilization = (len(set(citations)) / len(documents)) if documents else 0.0

            return EvaluationReport(
                faithfulness_score=round(score, 4),
                hallucination_rate=round(1.0 - score, 4),
                total_claims=total,
                supported_claims=supported,
                verdict=verdict,
                claims=claims,
                citations_found=citations,
                citations_valid=valid_citations,
                context_utilization=round(utilization, 4),
                summary=data.get("summary", ""),
            )
        except Exception as e:
            logger.warning(f"LLM judge JSON parse failed ({e}); falling back to heuristic evaluation.")
            return self.evaluate_heuristic(documents, answer)

    def evaluate_heuristic(
        self,
        documents: List[Dict[str, Any]],
        answer: str,
    ) -> EvaluationReport:
        """Deterministic lexical & overlap heuristic evaluator for offline/testing use."""
        citations = extract_citations(answer)
        valid_citations = all(1 <= c <= len(documents) for c in citations)
        utilization = (len(set(citations)) / len(documents)) if documents else 0.0

        # Split answer into candidate claim sentences
        raw_sentences = [
            s.strip() for s in _SENTENCE_SPLIT.split(answer) if len(s.strip()) > 10
        ]
        if not raw_sentences:
            return EvaluationReport(
                faithfulness_score=1.0,
                hallucination_rate=0.0,
                total_claims=0,
                supported_claims=0,
                verdict="FAITHFUL",
                citations_found=citations,
                citations_valid=valid_citations,
                context_utilization=round(utilization, 4),
                summary="Empty or trivial answer.",
            )

        # Build token sets for each document
        doc_tokens = []
        all_context_tokens: Set[str] = set()
        for doc in documents:
            tokens = set(_TOKEN_PATTERN.findall((doc.get("title", "") + " " + doc.get("text", "")).lower()))
            doc_tokens.append(tokens)
            all_context_tokens.update(tokens)

        claims = []
        supported_count = 0

        for sentence in raw_sentences:
            sent_citations = extract_citations(sentence)
            sent_clean = _CITATION_PATTERN.sub("", sentence).strip()
            sent_tokens = set(_TOKEN_PATTERN.findall(sent_clean.lower()))

            if not sent_tokens:
                continue

            # If the sentence explicitly cites documents, check against cited documents
            if sent_citations:
                target_tokens: Set[str] = set()
                for c in sent_citations:
                    if 1 <= c <= len(doc_tokens):
                        target_tokens.update(doc_tokens[c - 1])
                target_tokens = target_tokens or all_context_tokens
                cit_idx = sent_citations[0]
            else:
                target_tokens = all_context_tokens
                cit_idx = None

            overlap = sent_tokens.intersection(target_tokens)
            overlap_ratio = len(overlap) / len(sent_tokens) if sent_tokens else 0.0

            # Sentence is considered supported if >= 45% of its informative tokens are in target context
            is_supported = overlap_ratio >= 0.45
            if is_supported:
                supported_count += 1
                reason = f"Supported by context (token overlap: {overlap_ratio:.1%})."
            else:
                reason = f"Possible hallucination/unsupported claim (token overlap: {overlap_ratio:.1%})."

            claims.append(
                ClaimVerdict(
                    claim=sent_clean,
                    supported=is_supported,
                    citation_index=cit_idx,
                    reasoning=reason,
                )
            )

        total_claims = len(claims)
        score = (supported_count / total_claims) if total_claims > 0 else 1.0
        if score >= 0.8:
            verdict = "FAITHFUL"
        elif score >= 0.5:
            verdict = "PARTIALLY_FAITHFUL"
        else:
            verdict = "HALLUCINATED"

        summary = (
            f"Heuristic evaluation: {supported_count}/{total_claims} claims substantiated "
            f"by context ({score:.1%} faithfulness)."
        )

        return EvaluationReport(
            faithfulness_score=round(score, 4),
            hallucination_rate=round(1.0 - score, 4),
            total_claims=total_claims,
            supported_claims=supported_count,
            verdict=verdict,
            claims=claims,
            citations_found=citations,
            citations_valid=valid_citations,
            context_utilization=round(utilization, 4),
            summary=summary,
        )

    def evaluate(
        self,
        documents: List[Dict[str, Any]],
        answer: str,
        llm_provider: Optional[Any] = None,
    ) -> EvaluationReport:
        """Evaluates using LLM judge if available; otherwise falls back to heuristic."""
        from hybrid_rag.generation.provider import MockLLMProvider

        if llm_provider is not None and not isinstance(llm_provider, MockLLMProvider):
            try:
                return self.evaluate_with_llm(documents, answer, llm_provider)
            except Exception as e:
                logger.warning(f"LLM evaluation failed ({e}); falling back to heuristic.")

        return self.evaluate_heuristic(documents, answer)

