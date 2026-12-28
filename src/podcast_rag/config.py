import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path


def _integer_env(env: Mapping[str, str], name: str, default: int) -> int:
    raw_value = env.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw_value = env.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None


@dataclass(frozen=True, slots=True)
class Settings:
    database_path: Path = Path("podcast_rag.sqlite3")
    output_dir: Path = Path("exports")
    model: str = ""
    api_key: str | None = field(default=None, repr=False)
    request_timeout_seconds: float = 30.0
    max_response_bytes: int = 20 * 1024 * 1024
    max_context_chars: int = 120_000
    max_output_tokens: int = 16_000
    http_max_attempts: int = 3
    generation_max_attempts: int = 2
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 200
    retrieval_top_k: int = 8
    embedding_dimensions: int = 256
    vector_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be positive")
        if self.max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")
        if self.max_context_chars <= 0:
            raise ValueError("max_context_chars must be positive")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.http_max_attempts < 1 or self.generation_max_attempts < 1:
            raise ValueError("attempt limits must be at least one")
        if self.chunk_max_chars <= 0:
            raise ValueError("chunk_max_chars must be positive")
        if not 0 <= self.chunk_overlap_chars < self.chunk_max_chars:
            raise ValueError("chunk overlap must be nonnegative and smaller than the chunk size")
        if not 1 <= self.retrieval_top_k <= 50:
            raise ValueError("retrieval_top_k must be between 1 and 50")
        if self.embedding_dimensions <= 0:
            raise ValueError("embedding_dimensions must be positive")
        if not 0 <= self.vector_weight <= 1:
            raise ValueError("vector_weight must be between zero and one")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        values = os.environ if env is None else env
        return cls(
            database_path=Path(values.get("PODCAST_RAG_DB", "podcast_rag.sqlite3")),
            output_dir=Path(values.get("PODCAST_RAG_OUTPUT", "exports")),
            model=values.get("PODCAST_RAG_MODEL", ""),
            api_key=values.get("PODCAST_RAG_API_KEY") or None,
            request_timeout_seconds=_float_env(values, "PODCAST_RAG_TIMEOUT", 30.0),
            max_response_bytes=_integer_env(
                values, "PODCAST_RAG_MAX_RESPONSE_BYTES", 20 * 1024 * 1024
            ),
            max_context_chars=_integer_env(values, "PODCAST_RAG_MAX_CONTEXT_CHARS", 120_000),
            max_output_tokens=_integer_env(values, "PODCAST_RAG_MAX_OUTPUT_TOKENS", 16_000),
            http_max_attempts=_integer_env(values, "PODCAST_RAG_HTTP_ATTEMPTS", 3),
            generation_max_attempts=_integer_env(values, "PODCAST_RAG_GENERATION_ATTEMPTS", 2),
            chunk_max_chars=_integer_env(values, "PODCAST_RAG_CHUNK_CHARS", 1200),
            chunk_overlap_chars=_integer_env(values, "PODCAST_RAG_CHUNK_OVERLAP", 200),
            retrieval_top_k=_integer_env(values, "PODCAST_RAG_TOP_K", 8),
            embedding_dimensions=_integer_env(values, "PODCAST_RAG_EMBEDDING_DIMS", 256),
            vector_weight=_float_env(values, "PODCAST_RAG_VECTOR_WEIGHT", 0.5),
        )
