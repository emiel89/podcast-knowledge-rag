from pathlib import Path

import pytest

from podcast_rag.config import Settings


def test_offline_stage_settings_do_not_require_mistral_credentials() -> None:
    settings = Settings.from_env({})

    assert settings.database_path == Path("podcast_rag.sqlite3")
    assert settings.output_dir == Path("exports")
    assert settings.model == ""
    assert settings.api_key is None
    assert settings.retrieval_top_k == 8
    assert settings.max_context_chars == 120_000
    assert settings.max_output_tokens == 16_000


def test_settings_read_custom_environment_without_endpoint_override() -> None:
    settings = Settings.from_env(
        {
            "PODCAST_RAG_DB": "/home/user/ledger.sqlite3",
            "PODCAST_RAG_OUTPUT": "/home/user/out",
            "PODCAST_RAG_API_BASE": "http://localhost:8000/v1",
            "PODCAST_RAG_API_KEY": "secret-value",
            "PODCAST_RAG_MODEL": "test-model",
            "PODCAST_RAG_TOP_K": "4",
            "PODCAST_RAG_VECTOR_WEIGHT": "0.25",
            "PODCAST_RAG_MAX_CONTEXT_CHARS": "90000",
            "PODCAST_RAG_MAX_OUTPUT_TOKENS": "12000",
        }
    )

    assert settings.database_path == Path("/home/user/ledger.sqlite3")
    assert settings.output_dir == Path("/home/user/out")
    assert settings.model == "test-model"
    assert settings.retrieval_top_k == 4
    assert settings.vector_weight == 0.25
    assert settings.max_context_chars == 90_000
    assert settings.max_output_tokens == 12_000
    assert not hasattr(settings, "api_base_url")
    assert "secret-value" not in repr(settings)


def test_settings_reject_invalid_chunking_and_weights() -> None:
    with pytest.raises(ValueError, match="overlap"):
        Settings(chunk_max_chars=100, chunk_overlap_chars=100)

    with pytest.raises(ValueError, match="vector_weight"):
        Settings(vector_weight=1.5)


def test_settings_reject_invalid_integer_environment_values() -> None:
    with pytest.raises(ValueError, match="PODCAST_RAG_TOP_K"):
        Settings.from_env({"PODCAST_RAG_TOP_K": "many"})


def test_settings_reject_invalid_context_and_output_limits() -> None:
    with pytest.raises(ValueError, match="max_context_chars"):
        Settings(max_context_chars=0)
    with pytest.raises(ValueError, match="max_output_tokens"):
        Settings(max_output_tokens=0)
    with pytest.raises(ValueError, match="PODCAST_RAG_MAX_OUTPUT_TOKENS"):
        Settings.from_env({"PODCAST_RAG_MAX_OUTPUT_TOKENS": "many"})
