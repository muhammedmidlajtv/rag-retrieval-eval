"""High-performance hybrid retrieval engine executing directly in PostgreSQL with pgvector."""
import json
from typing import Any, Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from service.app.schemas import SearchResultItem


async def execute_search_query(db: AsyncSession, sql: str, params: Dict[str, Any]) -> List[SearchResultItem]:
    """Executes a search query and serializes results into SearchResultItem schemas."""
    result = await db.execute(text(sql), params)
    rows = result.fetchall()
    items = []
    for r in rows:
        meta = r.metadata if hasattr(r, "metadata") and r.metadata is not None else {}
        if isinstance(meta, str):
            meta = json.loads(meta)
        items.append(
            SearchResultItem(
                id=str(r.id),
                title=r.title,
                text=r.text,
                score=round(float(r.score), 4) if r.score is not None else 0.0,
                dense_score=round(float(r.dense_score), 4) if getattr(r, "dense_score", None) is not None else None,
                sparse_score=round(float(r.sparse_score), 4) if getattr(r, "sparse_score", None) is not None else None,
                metadata=meta,
            )
        )
    return items


async def search_dense(db: AsyncSession, query_vector: List[float], top_k: int) -> List[SearchResultItem]:
    """Pure dense vector cosine similarity search."""
    sql = """
    SELECT 
        id, title, text, metadata,
        1.0 - (embedding <=> :vec::vector) AS score,
        1.0 - (embedding <=> :vec::vector) AS dense_score,
        NULL::float AS sparse_score
    FROM documents
    ORDER BY embedding <=> :vec::vector
    LIMIT :top_k;
    """
    return await execute_search_query(db, sql, {"vec": str(query_vector), "top_k": top_k})


async def search_sparse(db: AsyncSession, query_text: str, top_k: int) -> List[SearchResultItem]:
    """Pure lexical full-text search with ts_rank_cd."""
    sql = """
    SELECT 
        id, title, text, metadata,
        ts_rank_cd(tsv, plainto_tsquery('english', :q)) AS score,
        NULL::float AS dense_score,
        ts_rank_cd(tsv, plainto_tsquery('english', :q)) AS sparse_score
    FROM documents
    WHERE tsv @@ plainto_tsquery('english', :q)
    ORDER BY score DESC
    LIMIT :top_k;
    """
    return await execute_search_query(db, sql, {"q": query_text, "top_k": top_k})


async def search_hybrid_rrf(
    db: AsyncSession,
    query_vector: List[float],
    query_text: str,
    top_k: int = 10,
    candidate_depth: int = 100,
    rrf_k: int = 60,
) -> List[SearchResultItem]:
    """Reciprocal Rank Fusion (RRF) combining dense and lexical ranks in SQL."""
    sql = """
    WITH dense_candidates AS (
        SELECT 
            id,
            1.0 - (embedding <=> :vec::vector) AS dense_score,
            ROW_NUMBER() OVER (ORDER BY embedding <=> :vec::vector) AS dense_rank
        FROM documents
        ORDER BY embedding <=> :vec::vector
        LIMIT :depth
    ),
    lexical_candidates AS (
        SELECT 
            id,
            ts_rank_cd(tsv, plainto_tsquery('english', :q)) AS sparse_score,
            ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', :q)) DESC) AS sparse_rank
        FROM documents
        WHERE tsv @@ plainto_tsquery('english', :q)
        ORDER BY sparse_score DESC
        LIMIT :depth
    ),
    fused AS (
        SELECT 
            coalesce(d.id, l.id) AS id,
            d.dense_score,
            l.sparse_score,
            coalesce(1.0 / (:rrf_k + d.dense_rank), 0.0) + coalesce(1.0 / (:rrf_k + l.sparse_rank), 0.0) AS rrf_score
        FROM dense_candidates d
        FULL OUTER JOIN lexical_candidates l ON d.id = l.id
    )
    SELECT 
        f.id,
        docs.title,
        docs.text,
        docs.metadata,
        f.rrf_score AS score,
        f.dense_score,
        f.sparse_score
    FROM fused f
    JOIN documents docs ON docs.id = f.id
    ORDER BY f.rrf_score DESC
    LIMIT :top_k;
    """
    params = {
        "vec": str(query_vector),
        "q": query_text,
        "depth": candidate_depth,
        "rrf_k": rrf_k,
        "top_k": top_k,
    }
    return await execute_search_query(db, sql, params)


async def search_hybrid_weighted(
    db: AsyncSession,
    query_vector: List[float],
    query_text: str,
    top_k: int = 10,
    candidate_depth: int = 100,
    bm25_weight: float = 0.25,
    dense_weight: float = 0.75,
) -> List[SearchResultItem]:
    """Min-max normalized score fusion directly in SQL."""
    sql = """
    WITH dense_candidates AS (
        SELECT 
            id,
            1.0 - (embedding <=> :vec::vector) AS dense_score
        FROM documents
        ORDER BY embedding <=> :vec::vector
        LIMIT :depth
    ),
    dense_norm AS (
        SELECT 
            id,
            dense_score,
            coalesce(
                (dense_score - min(dense_score) OVER ()) / 
                nullif(max(dense_score) OVER () - min(dense_score) OVER (), 0.0),
                1.0
            ) AS norm_dense
        FROM dense_candidates
    ),
    lexical_candidates AS (
        SELECT 
            id,
            ts_rank_cd(tsv, plainto_tsquery('english', :q)) AS sparse_score
        FROM documents
        WHERE tsv @@ plainto_tsquery('english', :q)
        ORDER BY sparse_score DESC
        LIMIT :depth
    ),
    lexical_norm AS (
        SELECT 
            id,
            sparse_score,
            coalesce(
                (sparse_score - min(sparse_score) OVER ()) / 
                nullif(max(sparse_score) OVER () - min(sparse_score) OVER (), 0.0),
                1.0
            ) AS norm_sparse
        FROM lexical_candidates
    ),
    fused AS (
        SELECT 
            coalesce(d.id, l.id) AS id,
            d.dense_score,
            l.sparse_score,
            (coalesce(d.norm_dense, 0.0) * :w_dense) + (coalesce(l.norm_sparse, 0.0) * :w_bm25) AS weighted_score
        FROM dense_norm d
        FULL OUTER JOIN lexical_norm l ON d.id = l.id
    )
    SELECT 
        f.id,
        docs.title,
        docs.text,
        docs.metadata,
        f.weighted_score AS score,
        f.dense_score,
        f.sparse_score
    FROM fused f
    JOIN documents docs ON docs.id = f.id
    ORDER BY f.weighted_score DESC
    LIMIT :top_k;
    """
    params = {
        "vec": str(query_vector),
        "q": query_text,
        "depth": candidate_depth,
        "w_dense": dense_weight,
        "w_bm25": bm25_weight,
        "top_k": top_k,
    }
    return await execute_search_query(db, sql, params)
