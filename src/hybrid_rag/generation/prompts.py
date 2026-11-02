"""Prompt engineering templates for RAG generation and LLM-as-a-judge evaluation."""
from typing import Any, Dict, List, Optional


RAG_SYSTEM_PROMPT = """You are a rigorous, fact-based AI assistant.
Your task is to answer the user's question using ONLY the factual evidence provided in the context sources.

Guidelines:
1. Grounding: Every assertion you make must be directly backed by the provided sources. Do not extrapolate, assume, or use prior knowledge beyond what is explicitly stated.
2. Inline Citations: Every statement or claim in your response MUST include an inline citation indicating its source index, formatted as [1], [2], or [1, 2].
3. Missing Information: If the provided sources do not contain sufficient evidence to answer the question, clearly state: "The provided context does not contain sufficient information to answer this question."
4. Conciseness: Be direct, clear, and objective. Avoid conversational filler.
"""


def format_rag_prompt(
    query: str,
    documents: List[Dict[str, Any]],
    max_text_chars: int = 1500,
) -> str:
    """Formats retrieved context passages and user query into a clean, cited prompt.
    
    Args:
        query: User search query or question.
        documents: List of retrieved dicts containing 'id', 'text', and optionally 'title'.
        max_text_chars: Truncate document text if excessively long.
    """
    context_blocks = []
    for idx, doc in enumerate(documents, start=1):
        title = doc.get("title", "")
        text = doc.get("text", "").strip()
        if len(text) > max_text_chars:
            text = text[:max_text_chars] + "..."
        header = f"[{idx}] (ID: {doc.get('id', 'unknown')}"
        if title:
            header += f" | Title: {title}"
        header += ")"
        context_blocks.append(f"{header}\n{text}")

    formatted_context = "\n\n".join(context_blocks)
    if not formatted_context:
        formatted_context = "No documents found."

    prompt = f"""CONTEXT SOURCES:
{formatted_context}

---
USER QUESTION:
{query}

ANSWER (with inline citations [1], [2]):"""
    return prompt


CLAIM_EXTRACTION_PROMPT = """You are an expert NLP analyst decomposing a passage into atomic factual claims.
Given the following answer, extract all discrete, self-contained factual claims.

Answer:
{answer}

Respond ONLY with a JSON list of strings, for example:
[
  "First atomic claim.",
  "Second atomic claim."
]
"""


FAITHFULNESS_JUDGE_PROMPT = """You are an objective evaluation judge assessing the factual faithfulness (groundedness) of an AI-generated answer against the provided reference sources.

Your objective:
1. Examine each atomic claim made in the candidate answer.
2. Check whether that claim is strictly entailed (directly supported) by the reference sources.
   - If a claim makes assertions, numbers, causal relationships, or mechanisms NOT present in the sources, mark supported = false.
   - If a claim accurately reflects facts in the source, mark supported = true.
3. Compute the overall faithfulness_score as: (supported claims count) / (total claims count).

REFERENCE SOURCES:
{sources}

CANDIDATE ANSWER TO EVALUATE:
{answer}

You must return a valid JSON object matching this schema:
{{
  "claims": [
    {{
      "claim": "The exact factual assertion being checked.",
      "citation_index": 1,
      "supported": true,
      "reasoning": "Directly stated in Source [1]: '...'"
    }},
    {{
      "claim": "Another assertion.",
      "citation_index": null,
      "supported": false,
      "reasoning": "The reference sources make no mention of this."
    }}
  ],
  "faithfulness_score": 0.5,
  "verdict": "FAITHFUL | PARTIALLY_FAITHFUL | HALLUCINATED",
  "summary": "Brief 1-2 sentence overall summary."
}}
"""


ANSWER_RELEVANCE_PROMPT = """You are an objective judge evaluating answer relevance.
Does the candidate answer directly and helpfully address the user question without superfluous drift?

QUESTION:
{query}

CANDIDATE ANSWER:
{answer}

Return a valid JSON object:
{{
  "relevance_score": 0.95,
  "directly_answers": true,
  "reasoning": "Brief justification."
}}
"""

