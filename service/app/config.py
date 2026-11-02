"""Application settings and configuration using Pydantic Settings."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Hybrid RAG Retrieval Service"
    app_version: str = "1.0.0"
    debug: bool = False

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgrespassword@localhost:5432/rag_db"

    # Embedding Model (384 dimensions)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    bge_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_dim: int = 384

    # Default Retrieval Tuning (Empirically validated in Phase 1)
    default_top_k: int = 10
    default_candidate_depth: int = 100
    default_bm25_weight: float = 0.25
    default_dense_weight: float = 0.75
    default_rrf_k: int = 60

    # LLM Generation & Evaluation (Phase 3)
    llm_provider: str = "mock"  # "gemini", "openai", "ollama", "mock"
    llm_model: str = "default"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    ollama_base_url: str = "http://localhost:11434"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
