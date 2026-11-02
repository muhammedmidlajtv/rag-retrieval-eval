"""Generation and Faithfulness Evaluation module for Hybrid RAG."""
from hybrid_rag.generation.provider import (
    BaseLLMProvider,
    GeminiProvider,
    OpenAIProvider,
    OllamaProvider,
    MockLLMProvider,
    get_llm_provider,
)
from hybrid_rag.generation.prompts import (
    RAG_SYSTEM_PROMPT,
    format_rag_prompt,
    CLAIM_EXTRACTION_PROMPT,
    FAITHFULNESS_JUDGE_PROMPT,
)
from hybrid_rag.generation.evaluator import (
    FaithfulnessEvaluator,
    EvaluationReport,
    ClaimVerdict,
    extract_citations,
)
from hybrid_rag.generation.rag_pipeline import RAGPipeline, RAGAnswer

__all__ = [
    "BaseLLMProvider",
    "GeminiProvider",
    "OpenAIProvider",
    "OllamaProvider",
    "MockLLMProvider",
    "get_llm_provider",
    "RAG_SYSTEM_PROMPT",
    "format_rag_prompt",
    "CLAIM_EXTRACTION_PROMPT",
    "FAITHFULNESS_JUDGE_PROMPT",
    "FaithfulnessEvaluator",
    "EvaluationReport",
    "ClaimVerdict",
    "extract_citations",
    "RAGPipeline",
    "RAGAnswer",
]
