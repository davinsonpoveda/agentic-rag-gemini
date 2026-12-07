from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Gemini Developer API (free tier) ...
    google_api_key: str | None = None
    # ... or Vertex AI via Application Default Credentials.
    google_genai_use_vertexai: bool = False
    google_cloud_project: str | None = None
    google_cloud_location: str = "us-central1"

    generation_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768

    docs_dir: Path = Path("data/docs")
    index_dir: Path = Path("data/index")

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    max_rewrites: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
