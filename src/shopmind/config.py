"""Configuration settings for ShopMind."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGE_CACHE_DIR = DATA_DIR / "image_cache"
STATIC_DIR = PROJECT_ROOT / "static"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    embedding_provider: str = "fastembed"  # fastembed | gemini | tfidf
    embedding_model_local: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_model_gemini: str = "gemini-embedding-001"
    host: str = "127.0.0.1"
    port: int = 8000

    db_path: Path = DATA_DIR / "shopmind.db"
    embeddings_path: Path = DATA_DIR / "product_embeddings.npz"


settings = Settings()
