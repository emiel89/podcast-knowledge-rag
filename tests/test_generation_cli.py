import json
from pathlib import Path

import pytest

from podcast_rag.generation import main
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from tests.grounding_helpers import make_episode
from tests.test_generation_pipeline import actual_guide, make_document


def test_generation_cli_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    episode = make_episode()
    guide = actual_guide()
    embedder = HashingEmbedder(dimensions=16)
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)

    class StaticClient:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return guide.model_dump_json()

    monkeypatch.setattr(
        "podcast_rag.generation.MistralApiClient",
        lambda settings: StaticClient(),
    )
    output_dir = tmp_path / "out"
    result = main(
        [
            "--db",
            str(database_path),
            "--feed-url",
            str(episode.feed_url),
            "--episode-guid",
            episode.guid,
            "--output-dir",
            str(output_dir),
            "--embedding-dims",
            "16",
        ]
    )

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["attempts"] == 1
    assert Path(payload["paths"]["json"]).exists()


def test_generation_cli_reports_unindexed_episode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PODCAST_RAG_MODEL", "test-model")
    monkeypatch.setenv("PODCAST_RAG_API_KEY", "secret-value")
    result = main(
        [
            "--db",
            str(tmp_path / "ledger.sqlite3"),
            "--feed-url",
            "https://example.com/feed.xml",
            "--episode-guid",
            "missing",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )

    assert result == 2
    assert "generation failed" in capsys.readouterr().err


def test_generation_cli_requires_mistral_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    episode = make_episode()
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=HashingEmbedder(dimensions=16))

    monkeypatch.delenv("PODCAST_RAG_MODEL", raising=False)
    monkeypatch.delenv("PODCAST_RAG_API_KEY", raising=False)

    result = main(
        [
            "--db",
            str(database_path),
            "--feed-url",
            str(episode.feed_url),
            "--episode-guid",
            episode.guid,
        ]
    )

    assert result == 2
    assert "PODCAST_RAG_MODEL" in capsys.readouterr().err


def test_generation_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "--topic" in help_output
    assert "--full-context" in help_output


def test_generation_cli_full_context_overflow_before_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    episode = make_episode()
    embedder = HashingEmbedder(dimensions=16)
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)

    monkeypatch.setenv("PODCAST_RAG_MODEL", "test-model")
    monkeypatch.setenv("PODCAST_RAG_API_KEY", "secret-value")
    monkeypatch.setenv("PODCAST_RAG_MAX_CONTEXT_CHARS", "1")

    def fail_client(settings: object) -> None:
        raise AssertionError("Client must not be created")

    monkeypatch.setattr("podcast_rag.generation.MistralApiClient", fail_client)
    result = main(
        [
            "--db",
            str(database_path),
            "--feed-url",
            str(episode.feed_url),
            "--episode-guid",
            episode.guid,
            "--output-dir",
            str(tmp_path / "out"),
            "--embedding-dims",
            "16",
            "--full-context",
        ]
    )

    assert result == 2
    assert "CONTEXT_BUDGET_EXCEEDED" in capsys.readouterr().err
