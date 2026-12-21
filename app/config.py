"""App settings, read from environment variables (and a .env file if present)."""
import os
from dataclasses import dataclass

try:  # optional: load .env for local runs
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # Redis (needs the Search module: Redis Stack, Redis 8+, or Redis Cloud)
    redis_url: str = _env("REDIS_URL", "redis://localhost:6379")
    index_name: str = _env("CACHE_INDEX_NAME", "llmcache")

    # Embeddings: "sentence-transformers" (PyTorch) or "fastembed" (ONNX, low memory)
    embedder: str = _env("EMBEDDER", "sentence-transformers")
    embedding_model: str = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_dims: int = int(_env("EMBEDDING_DIMS", "384"))

    # Cache behaviour
    # Cosine DISTANCE (0 = identical, 2 = opposite). A hit needs distance <= threshold.
    distance_threshold: float = float(_env("CACHE_DISTANCE_THRESHOLD", "0.2"))
    ttl_seconds: int = int(_env("CACHE_TTL_SECONDS", "86400"))  # 24 hours

    # LLM: any OpenAI-compatible API. LLM_PROVIDER=fake runs without a key.
    llm_provider: str = _env("LLM_PROVIDER", "openai")
    llm_api_key: str = _env("LLM_API_KEY", _env("OPENAI_API_KEY", ""))
    llm_base_url: str = _env("LLM_BASE_URL", "")
    llm_model: str = _env("LLM_MODEL", "gpt-4o-mini")
    llm_max_tokens: int = int(_env("LLM_MAX_TOKENS", "300"))


def get_settings() -> Settings:
    return Settings()
