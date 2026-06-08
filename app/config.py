"""
app/config.py — Centralised, type-safe settings loaded from environment variables.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Google Gemini
    google_api_key: str
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-2"

    # Qdrant
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection_name: str = "rag_documents"

    # App
    log_level: str = "INFO"

    # Auth
    api_key: str

    # LangSmith
    langchain_tracing_v2: bool = True
    langchain_api_key: str
    langchain_project: str = "rag-app-prod"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Single instance imported by other modules
settings = Settings()