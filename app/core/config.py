"""
Application settings, read from environment variables / the `.env` file.

Why pydantic-settings: one typed object instead of scattered `os.getenv`
calls, and a missing or malformed value fails loudly at startup rather than
deep inside a request. Keys are never hard-coded (CLAUDE.md §2 rule 5).
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM: any OpenAI-compatible endpoint (the user has Groq).
    # Empty defaults so the offline parts (tests, seeding, checks) run without a key.
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = ""

    # Retrieval models (small, CPU-friendly)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage
    database_url: str = "sqlite+aiosqlite:///./denials.db"
    chroma_dir: str = "./chroma_db"
    corpus_dir: str = "./corpus"

    # Frontend -> backend
    api_base_url: str = "http://localhost:8000"


@lru_cache
def get_settings() -> Settings:
    """Cached so `.env` is read once per process."""
    return Settings()
