"""Pydantic schemas for request validation and response serialization."""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SearchMode(str, Enum):
    HYBRID_WEIGHTED = "hybrid_weighted"
    HYBRID_RRF = "hybrid_rrf"
    DENSE = "dense"
    SPARSE = "sparse"


class DocumentCreate(BaseModel):
    id: str = Field(..., description="Unique document ID (e.g. passage ID)")
    title: Optional[str] = Field(None, description="Optional title")
    text: str = Field(..., description="Full text content of document")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Arbitrary metadata")


class DocumentResponse(BaseModel):
    id: str
    title: Optional[str] = None
    text: str
    metadata: Dict[str, Any]
    created_at: Optional[datetime] = None


class DocumentBatchCreate(BaseModel):
    documents: List[DocumentCreate] = Field(..., description="List of documents to ingest")


class IngestionResponse(BaseModel):
    ingested_count: int
    duration_ms: float
    message: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query string")
    mode: SearchMode = Field(SearchMode.HYBRID_WEIGHTED, description="Retrieval strategy to use")
    top_k: int = Field(10, ge=1, le=100, description="Number of results to return")
    candidate_depth: int = Field(100, ge=10, le=500, description="Candidates retrieved per sub-retriever before fusion")
    bm25_weight: Optional[float] = Field(0.25, ge=0.0, le=1.0, description="BM25 weight for weighted fusion")
    dense_weight: Optional[float] = Field(0.75, ge=0.0, le=1.0, description="Dense vector weight for weighted fusion")
    scope: Optional[str] = Field("all", description="Search target: 'all', 'custom_only', or 'benchmark_only'")


class SearchResultItem(BaseModel):
    id: str
    title: Optional[str] = None
    text: str
    score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    mode: str
    total_results: int
    latency_ms: float
    results: List[SearchResultItem]


class StatsResponse(BaseModel):
    total_documents: int
    embedding_dim: int
    embedding_model: str
    database_status: str


class CitationItem(BaseModel):
    index: int = Field(..., description="1-based citation index corresponding to source")
    doc_id: str = Field(..., description="Unique document ID in database")
    title: Optional[str] = None
    excerpt: str = Field(..., description="Snippet of cited passage")


class ClaimEvaluationItem(BaseModel):
    claim: str
    supported: bool
    citation_index: Optional[int] = None
    reasoning: str = ""


class EvaluationResponse(BaseModel):
    faithfulness_score: float = Field(..., ge=0.0, le=1.0, description="Fraction of claims supported by context")
    hallucination_rate: float = Field(..., ge=0.0, le=1.0, description="1.0 - faithfulness_score")
    total_claims: int
    supported_claims: int
    verdict: str = Field(..., description="FAITHFUL | PARTIALLY_FAITHFUL | HALLUCINATED")
    citations_found: List[int]
    citations_valid: bool
    context_utilization: float
    summary: str
    claims: List[ClaimEvaluationItem] = Field(default_factory=list)


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question for the RAG system to answer")
    mode: SearchMode = Field(SearchMode.HYBRID_WEIGHTED, description="Retrieval strategy to fetch context")
    top_k: int = Field(5, ge=1, le=20, description="Number of passages to provide as context")
    candidate_depth: int = Field(50, ge=10, le=200, description="Retrieval depth before fusion")
    bm25_weight: Optional[float] = Field(0.25, ge=0.0, le=1.0, description="BM25 weight for hybrid retrieval")
    dense_weight: Optional[float] = Field(0.75, ge=0.0, le=1.0, description="Dense weight for hybrid retrieval")
    scope: Optional[str] = Field("all", description="Search target: 'all', 'custom_only', or 'benchmark_only'")
    evaluate_faithfulness: bool = Field(True, description="Whether to evaluate groundedness and hallucination")
    temperature: float = Field(0.0, ge=0.0, le=1.0, description="LLM sampling temperature")


class GenerateResponse(BaseModel):
    query: str
    answer: str
    mode: str
    citations: List[CitationItem]
    sources: List[SearchResultItem]
    evaluation: Optional[EvaluationResponse] = None
    latency_ms: Dict[str, float]


class CustomDocumentUpload(BaseModel):
    title: str = Field(..., min_length=1, max_length=200, description="Document title")
    content: str = Field(..., min_length=10, description="Full text body of the document")


class CustomDocumentResponse(BaseModel):
    id: str
    title: str
    chunks_count: int
    created_at: str
    preview: str


