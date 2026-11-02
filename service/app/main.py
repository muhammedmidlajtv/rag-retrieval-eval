"""FastAPI application for Hybrid Retrieval microservice."""
import os
import sys
import time
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from contextlib import asynccontextmanager
from typing import List
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from service.app.config import settings
from service.app.database import engine, get_db
from service.app.embedding import embed_documents, embed_query, get_embedding_model
from service.app.in_memory import (
    clear_custom_documents,
    get_custom_documents,
    in_memory_search,
    ingest_custom_document,
)
from service.app.models import Document
from service.app.schemas import (
    CitationItem,
    ClaimEvaluationItem,
    CustomDocumentResponse,
    CustomDocumentUpload,
    DocumentBatchCreate,
    DocumentCreate,
    DocumentResponse,
    EvaluationResponse,
    GenerateRequest,
    GenerateResponse,
    IngestionResponse,
    SearchMode,
    SearchRequest,
    SearchResponse,
    StatsResponse,
)
from service.app.search import (
    search_dense,
    search_hybrid_rrf,
    search_hybrid_weighted,
    search_sparse,
)
from hybrid_rag.generation import RAGPipeline, get_llm_provider


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes models and warm-up on startup."""
    print(f"Starting {settings.app_name} v{settings.app_version}...")
    # Pre-load embedding model into memory on startup
    get_embedding_model()
    yield
    print("Shutting down service...")
    await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Production-grade hybrid retrieval microservice combining pgvector HNSW and PostgreSQL full-text search.",
    lifespan=lifespan,
)

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
async def serve_ui():
    """Serves the interactive Phase 4 RAG Explorer web interface."""
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return HTMLResponse("<h1>Hybrid RAG Explorer</h1><p>UI static files missing.</p>")


@app.get("/api/v1/ui/benchmarks", tags=["UI"])
async def get_benchmark_data():
    """Returns benchmark tables and generation metrics from Phase 1, 2, and 3."""
    import json
    base_results = os.path.join(os.path.dirname(__file__), "..", "..", "results")
    data = {}
    for name in ["scifact", "fiqa", "generation_eval"]:
        p = os.path.join(base_results, f"{name}.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data[name] = json.load(f)
    return data



@app.get("/health", tags=["System"])
async def health_check(db: AsyncSession = Depends(get_db)):
    """Health check verifying database connection and embedding model readiness."""
    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
    except Exception as e:
        db_ok = False
        return {"status": "degraded", "database": str(e)}

    return {
        "status": "healthy",
        "database": "connected",
        "embedding_model": settings.embedding_model,
        "version": settings.app_version,
    }


@app.post("/api/v1/search", response_model=SearchResponse, tags=["Retrieval"])
async def search_endpoint(req: SearchRequest, db: AsyncSession = Depends(get_db)):
    """
    Search documents using dense semantic search, sparse lexical search, or hybrid fusion.
    """
    t0 = time.perf_counter()

    if db is None or req.scope == "custom_only":
        results = in_memory_search(req.query, top_k=req.top_k, mode=req.mode.value, scope=req.scope or "all")
    else:
        try:
            # Generate query embedding if needed
            query_vector = None
            if req.mode in (SearchMode.HYBRID_WEIGHTED, SearchMode.HYBRID_RRF, SearchMode.DENSE):
                query_vector = embed_query(req.query)

            if req.mode == SearchMode.HYBRID_WEIGHTED:
                results = await search_hybrid_weighted(
                    db,
                    query_vector=query_vector,
                    query_text=req.query,
                    top_k=req.top_k,
                    candidate_depth=req.candidate_depth,
                    bm25_weight=req.bm25_weight or settings.default_bm25_weight,
                    dense_weight=req.dense_weight or settings.default_dense_weight,
                )
            elif req.mode == SearchMode.HYBRID_RRF:
                results = await search_hybrid_rrf(
                    db,
                    query_vector=query_vector,
                    query_text=req.query,
                    top_k=req.top_k,
                    candidate_depth=req.candidate_depth,
                    rrf_k=settings.default_rrf_k,
                )
            elif req.mode == SearchMode.DENSE:
                results = await search_dense(db, query_vector=query_vector, top_k=req.top_k)
            elif req.mode == SearchMode.SPARSE:
                results = await search_sparse(db, query_text=req.query, top_k=req.top_k)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported search mode: {req.mode}")
        except Exception:
            # Fallback to fast in-memory SciFact search when DB is offline
            results = in_memory_search(req.query, top_k=req.top_k, mode=req.mode.value, scope=req.scope or "all")

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    return SearchResponse(
        query=req.query,
        mode=req.mode.value,
        total_results=len(results),
        latency_ms=latency_ms,
        results=results,
    )


@app.post("/api/v1/generate", response_model=GenerateResponse, tags=["RAG Generation"])
async def generate_rag_answer(req: GenerateRequest, db: AsyncSession = Depends(get_db)):
    """End-to-end RAG answer generation with cited sources and automated faithfulness evaluation.
    
    1. Retrieves top-K context passages from PostgreSQL using selected mode (Hybrid, Dense, Sparse).
    2. Feeds context and question into the LLM provider.
    3. Resolves inline citations [1], [2] to specific document IDs.
    4. Evaluates answer groundedness and calculates hallucination rate.
    """
    t_start = time.perf_counter()

    # Step 1: Retrieval
    if db is None or req.scope == "custom_only":
        search_results = in_memory_search(req.query, top_k=req.top_k, mode=req.mode.value, scope=req.scope or "all")
    else:
        try:
            query_vector = embed_query(req.query)
            if req.mode == SearchMode.HYBRID_WEIGHTED:
                search_results = await search_hybrid_weighted(
                    db,
                    query_vector=query_vector,
                    query_text=req.query,
                    top_k=req.top_k,
                    candidate_depth=req.candidate_depth,
                    bm25_weight=req.bm25_weight or settings.default_bm25_weight,
                    dense_weight=req.dense_weight or settings.default_dense_weight,
                )
            elif req.mode == SearchMode.HYBRID_RRF:
                search_results = await search_hybrid_rrf(
                    db,
                    query_vector=query_vector,
                    query_text=req.query,
                    top_k=req.top_k,
                    candidate_depth=req.candidate_depth,
                    rrf_k=settings.default_rrf_k,
                )
            elif req.mode == SearchMode.DENSE:
                search_results = await search_dense(db, query_vector=query_vector, top_k=req.top_k)
            elif req.mode == SearchMode.SPARSE:
                search_results = await search_sparse(db, query_text=req.query, top_k=req.top_k)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported search mode: {req.mode}")
        except Exception:
            # Fallback to fast in-memory SciFact search when DB is offline
            search_results = in_memory_search(req.query, top_k=req.top_k, mode=req.mode.value, scope=req.scope or "all")

    retrieval_ms = round((time.perf_counter() - t_start) * 1000, 2)

    # Format documents for generator
    docs_for_gen = [
        {
            "id": r.id,
            "title": r.title or "",
            "text": r.text,
            "score": r.score,
        }
        for r in search_results
    ]

    # Step 2 & 3: Generation & Faithfulness Evaluation
    provider = get_llm_provider(
        provider_name=settings.llm_provider,
        api_key=settings.gemini_api_key or settings.openai_api_key or None,
        model=None if settings.llm_model == "default" else settings.llm_model,
        base_url=settings.openai_base_url if settings.llm_provider == "openai" else settings.ollama_base_url,
    )
    pipeline = RAGPipeline(llm_provider=provider)

    rag_ans = await pipeline.async_generate(
        query=req.query,
        documents=docs_for_gen,
        evaluate_faithfulness=req.evaluate_faithfulness,
        temperature=req.temperature,
    )

    # Map citations
    citation_items = [
        CitationItem(
            index=c.index,
            doc_id=c.doc_id,
            title=c.title,
            excerpt=c.excerpt,
        )
        for c in rag_ans.citations
    ]

    # Map evaluation report
    eval_resp = None
    if rag_ans.evaluation:
        ev = rag_ans.evaluation
        eval_resp = EvaluationResponse(
            faithfulness_score=ev.faithfulness_score,
            hallucination_rate=ev.hallucination_rate,
            total_claims=ev.total_claims,
            supported_claims=ev.supported_claims,
            verdict=ev.verdict,
            citations_found=ev.citations_found,
            citations_valid=ev.citations_valid,
            context_utilization=ev.context_utilization,
            summary=ev.summary,
            claims=[
                ClaimEvaluationItem(
                    claim=cl.claim,
                    supported=cl.supported,
                    citation_index=cl.citation_index,
                    reasoning=cl.reasoning,
                )
                for cl in ev.claims
            ],
        )

    latencies = {
        "retrieval_ms": retrieval_ms,
        "generation_ms": rag_ans.latency_ms.get("generation_ms", 0.0),
        "evaluation_ms": rag_ans.latency_ms.get("evaluation_ms", 0.0),
        "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
    }

    return GenerateResponse(
        query=req.query,
        answer=rag_ans.answer,
        mode=req.mode.value,
        citations=citation_items,
        sources=search_results,
        evaluation=eval_resp,
        latency_ms=latencies,
    )


@app.post("/api/v1/documents/custom", response_model=CustomDocumentResponse, tags=["Custom Documents"])
async def upload_custom_document(doc: CustomDocumentUpload):
    """Uploads, chunks, and indexes a user-provided custom document into the active search index."""
    record = ingest_custom_document(doc.title, doc.content)
    return CustomDocumentResponse(
        id=record["id"],
        title=record["title"],
        chunks_count=record["chunks_count"],
        created_at=record["created_at"],
        preview=record["preview"],
    )


@app.get("/api/v1/documents/custom", response_model=List[CustomDocumentResponse], tags=["Custom Documents"])
async def list_custom_documents():
    """Lists all user-uploaded custom documents."""
    docs = get_custom_documents()
    return [
        CustomDocumentResponse(
            id=d["id"],
            title=d["title"],
            chunks_count=d["chunks_count"],
            created_at=d["created_at"],
            preview=d["preview"],
        )
        for d in docs
    ]


@app.delete("/api/v1/documents/custom", tags=["Custom Documents"])
async def clear_uploaded_documents():
    """Clears all custom user-uploaded documents from memory."""
    clear_custom_documents()
    return {"message": "Custom documents cleared successfully"}




@app.post("/api/v1/documents", response_model=DocumentResponse, tags=["Ingestion"])
async def ingest_single_document(doc: DocumentCreate, db: AsyncSession = Depends(get_db)):
    """Ingests a single document, generates its embedding, and upserts into pgvector."""
    content_to_embed = f"{doc.title or ''} {doc.text}".strip()
    embedding = embed_documents([content_to_embed])[0]

    stmt = insert(Document).values(
        id=doc.id,
        title=doc.title,
        text=doc.text,
        embedding=embedding,
        metadata_=doc.metadata or {},
    ).on_conflict_do_update(
        index_elements=["id"],
        set_={
            "title": doc.title,
            "text": doc.text,
            "embedding": embedding,
            "metadata": doc.metadata or {},
        },
    ).returning(Document)

    res = await db.execute(stmt)
    await db.commit()
    row = res.scalar_one()

    return DocumentResponse(
        id=row.id,
        title=row.title,
        text=row.text,
        metadata=row.metadata_ or {},
        created_at=row.created_at,
    )


@app.post("/api/v1/documents/batch", response_model=IngestionResponse, tags=["Ingestion"])
async def ingest_batch_documents(batch: DocumentBatchCreate, db: AsyncSession = Depends(get_db)):
    """Bulk ingests a list of documents with batch vector generation."""
    if not batch.documents:
        return IngestionResponse(ingested_count=0, duration_ms=0.0, message="Empty batch")

    t0 = time.perf_counter()
    texts_to_embed = [f"{d.title or ''} {d.text}".strip() for d in batch.documents]
    embeddings = embed_documents(texts_to_embed, batch_size=64)

    values = [
        {
            "id": d.id,
            "title": d.title,
            "text": d.text,
            "embedding": emb,
            "metadata": d.metadata or {},
        }
        for d, emb in zip(batch.documents, embeddings)
    ]

    stmt = insert(Document).values(values)
    stmt = stmt.on_conflict_do_update(
        index_elements=["id"],
        set_={
            "title": stmt.excluded.title,
            "text": stmt.excluded.text,
            "embedding": stmt.excluded.embedding,
            "metadata": stmt.excluded.metadata,
        },
    )

    await db.execute(stmt)
    await db.commit()

    duration = round((time.perf_counter() - t0) * 1000, 2)
    return IngestionResponse(
        ingested_count=len(batch.documents),
        duration_ms=duration,
        message=f"Successfully upserted {len(batch.documents)} documents",
    )


@app.delete("/api/v1/documents/{doc_id}", tags=["Ingestion"])
async def delete_document(doc_id: str, db: AsyncSession = Depends(get_db)):
    """Deletes a document by ID."""
    stmt = delete(Document).where(Document.id == doc_id)
    res = await db.execute(stmt)
    await db.commit()
    if res.rowcount == 0:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Document {doc_id} deleted"}


@app.get("/api/v1/stats", response_model=StatsResponse, tags=["System"])
async def get_system_stats(db: AsyncSession = Depends(get_db)):
    """Returns database size, document count, and vector configuration."""
    count_res = await db.execute(select(func.count(Document.id)))
    count = count_res.scalar() or 0
    return StatsResponse(
        total_documents=count,
        embedding_dim=settings.embedding_dim,
        embedding_model=settings.embedding_model,
        database_status="online",
    )
