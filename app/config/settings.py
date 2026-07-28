"""Application configuration.

All runtime configuration is sourced from environment variables (or a local
.env file during development) and validated once at startup via pydantic-settings.
Downstream modules import the shared `settings` singleton instead of reading
os.environ directly, so configuration stays centralized and type-checked.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings, populated from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Gemini API ---
    gemini_api_key: str
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-2.5-flash"
    embedding_dimension: int = 3072

    # --- Chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Retrieval ---
    top_k: int = 4
    # Reranking and evaluation are built (see app/reranker and app/evaluation) but not
    # wired into the live pipeline yet. Flip this on once a real reranker is plugged in.
    enable_reranker: bool = False
    rerank_candidate_multiplier: int = 4

    # --- Storage ---
    upload_dir: Path = Path("data/uploads")
    faiss_index_dir: Path = Path("data/faiss_index")

    # --- Evaluation (RAGAS + DeepEval, see app/evaluation) ---
    eval_dataset_path: Path = Path("Q&A.xlsx")
    eval_results_dir: Path = Path("data/evaluation")
    # Caps every Gemini call made during an evaluation run (retrieval, generation,
    # and every judge-LLM call ragas/deepeval make internally) to this many
    # requests per rolling 60s window, shared across the whole run.
    eval_requests_per_minute: int = 5

    # --- App metadata ---
    log_level: str = "INFO"
    environment: str = "development"

    @property
    def faiss_index_path(self) -> Path:
        return self.faiss_index_dir / "index.faiss"

    @property
    def docstore_path(self) -> Path:
        return self.faiss_index_dir / "docstore.pkl"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance so env parsing only happens once."""
    return Settings()


settings = get_settings()
