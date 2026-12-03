"""Application configuration loaded from environment variables."""

import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""

    # Application
    APP_NAME: str = "Industrial Anomaly Detection API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # Database — defaults to SQLite (no setup needed).
    # Override with DATABASE_URL=postgresql://... in backend/.env for production.
    DATABASE_URL: str = "sqlite:///./industrial_ai.db"
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # File Upload
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_SIZE_MB: int = 500

    # LLM (OpenAI-compatible) — leave blank to disable
    LLM_API_KEY: Optional[str] = None
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_BASE_URL: Optional[str] = None

    # Firebase Authentication
    FIREBASE_PROJECT_ID: str = "industrial-anomoly-detection"
    FIREBASE_AUTH_ENABLED: bool = True

    # RAG
    RAG_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RAG_CHUNK_SIZE: int = 512
    RAG_CHUNK_OVERLAP: int = 64
    RAG_INDEX_PATH: str = "uploads/faiss_index"

    # ML
    ML_DEVICE: str = "auto"   # auto, cpu, cuda
    ML_IMAGE_SIZE: tuple = (224, 224)
    ML_BATCH_SIZE: int = 32
    ML_RANDOM_SEED: int = 42

    model_config = {"env_file": ".env", "case_sensitive": True}


settings = Settings()
