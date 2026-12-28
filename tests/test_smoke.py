import json
from pathlib import Path
from typing import Any

import pytest

from podcast_rag.contracts import Abstention
from podcast_rag.errors import GenerationError
from podcast_rag.evaluation.fixture import build_evaluation_fixture
from podcast_rag.generation.grounding import cited_items
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.smoke import build_smoke_fixture, main
from tests.grounding_helpers import make_final_guide


class FakeClient:
    def __init__(self, response: str | Exception) -> None:
        self.response = response
        self.calls = 0
        self.prompts: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        self.prompts.append((system_prompt, user_prompt))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def fake_client(segment_count: int = 24) -> FakeClient:
    episode, document = build_smoke_fixture(segment_count)
    chunk = chunk_transcript(episode, document)[0]
    guide = make_final_guide(chunk, episode)
    guide.active_recall.flashcards.append(
        guide.active_recall.flashcards[0].model_copy(
            deep=True,
            update={
                "card_type": "cloze",
                "front": "A sentence with {{c1::hidden text}}.",
            },
        )
    )
    for _, _, citations in cited_items(guide):
        for citation in citations:
            citation.start_ms = chunk.start_ms
            citation.end_ms = chunk.end_ms
    return FakeClient(guide.model_dump_json())


def set_credentials(
    monkeypatch: pytest.MonkeyPatch, fake_value: str = "redacted-test-input"
) -> None:
    monkeypatch.setenv("PODCAST_RAG_API_KEY", fake_value)
    monkeypatch.setenv("PODCAST_RAG_MODEL", "mistral-5-flash")


def arguments(output_dir: Path, *extra: str) -> list[str]:
    return ["--output-dir", str(output_dir), *extra]


def test_smoke_main_runs_exactly_one_call_and_verifies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_credentials(monkeypatch)
    client = fake_client()
    output_dir = tmp_path / "output"

    result = main(
        arguments(output_dir, "--yes"),
        client_factory=lambda settings: client,
    )

    assert result == 0
    assert client.calls == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["verified"] is True
    assert payload["attempts"] == 1
    assert payload["flashcards"] == 2
    assert payload["segment_count"] == 24
    assert payload["model"] == "mistral-5-flash"
    assert Path(payload["json_path"]).exists()
    assert "redacted-test-input" not in captured.out
    assert "redacted-test-input" not in captured.err


def test_smoke_refuses_paid_call_without_yes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_factory(settings: Any) -> FakeClient:
        raise AssertionError("Client must not be created")

    result = main(
        arguments(tmp_path / "output"),
        client_factory=fail_factory,
    )

    assert result == 2
    assert "--yes" in capsys.readouterr().err


def test_smoke_reports_missing_credentials_without_creating_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("PODCAST_RAG_API_KEY", raising=False)
    monkeypatch.delenv("PODCAST_RAG_MODEL", raising=False)

    def fail_factory(settings: Any) -> FakeClient:
        raise AssertionError("Client must not be created")

    result = main(
        arguments(tmp_path / "output", "--yes"),
        client_factory=fail_factory,
    )

    assert result == 2
    error = capsys.readouterr().err
    assert "PODCAST_RAG_API_KEY" in error
    assert "PODCAST_RAG_MODEL" in error


def test_smoke_redacts_secret_from_error_messages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_value = "redacted-test-input"
    set_credentials(monkeypatch, fake_value)
    client = FakeClient(GenerationError(f"Request failed for {fake_value}"))

    result = main(
        arguments(tmp_path / "output", "--yes"),
        client_factory=lambda settings: client,
    )

    assert result == 1
    error = capsys.readouterr().err
    assert fake_value not in error
    assert "[REDACTED]" in error


def test_smoke_rejects_invalid_segment_counts_before_creating_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_credentials(monkeypatch)

    def fail_factory(settings: Any) -> FakeClient:
        raise AssertionError("Client must not be created")

    for count in ("0", "121"):
        result = main(
            arguments(tmp_path / "output", "--segments", count, "--yes"),
            client_factory=fail_factory,
        )
        assert result == 2
        assert "segments" in capsys.readouterr().err


def test_smoke_fixture_is_deterministic() -> None:
    first = build_smoke_fixture(4)
    second = build_smoke_fixture(4)

    assert first == second
    episode, document = first
    assert episode.guid == "smoke-episode"
    assert len(document.segments) == 4
    assert document.segments[0].speaker == "Alice"
    assert document.segments[0].text == (
        "Retrieval is a filter that grounds every answer in evidence."
    )
    assert document.segments[1].speaker == "Bob"
    assert len(document.sha256) == 64

    with pytest.raises(ValueError, match="segment_count"):
        build_smoke_fixture(0)


def test_smoke_full_context_evaluation_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_credentials(monkeypatch)
    fixture = build_evaluation_fixture(12)
    chunk = chunk_transcript(fixture.episode, fixture.document)[0]
    guide = make_final_guide(chunk, fixture.episode)
    guide.abstentions = [
        Abstention(
            topic=fixture.abstention_topics[0],
            reason="No supporting retrieved context",
        )
    ]
    for _, _, citations in cited_items(guide):
        for citation in citations:
            citation.start_ms = chunk.start_ms
            citation.end_ms = chunk.end_ms
            citation.quote = chunk.text
    client = FakeClient(guide.model_dump_json())

    result = main(
        arguments(
            tmp_path / "output",
            "--segments",
            "12",
            "--fixture",
            "evaluation",
            "--full-context",
            "--yes",
        ),
        client_factory=lambda settings: client,
    )

    assert result == 0
    assert client.calls == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is True
    assert payload["fixture"] == "evaluation"
    assert payload["full_context"] is True
    assert "Expected abstention topics" in client.prompts[0][1]
    assert fixture.abstention_topics[0] in client.prompts[0][1]


def test_smoke_evaluation_rejects_missing_expected_abstention(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_credentials(monkeypatch)
    fixture = build_evaluation_fixture(12)
    chunk = chunk_transcript(fixture.episode, fixture.document)[0]
    guide = make_final_guide(chunk, fixture.episode)
    for _, _, citations in cited_items(guide):
        for citation in citations:
            citation.start_ms = chunk.start_ms
            citation.end_ms = chunk.end_ms
            citation.quote = chunk.text
    client = FakeClient(guide.model_dump_json())
    output_dir = tmp_path / "output"

    result = main(
        arguments(
            output_dir,
            "--segments",
            "12",
            "--fixture",
            "evaluation",
            "--full-context",
            "--yes",
        ),
        client_factory=lambda settings: client,
    )

    assert result == 1
    assert "Missing expected abstention topics" in capsys.readouterr().err
    assert not list(output_dir.glob("*.json"))


def test_smoke_full_context_overflow_before_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    set_credentials(monkeypatch)
    monkeypatch.setenv("PODCAST_RAG_MAX_CONTEXT_CHARS", "1")

    def fail_factory(settings: Any) -> FakeClient:
        raise AssertionError("Client must not be created")

    result = main(
        arguments(
            tmp_path / "output",
            "--segments",
            "12",
            "--fixture",
            "evaluation",
            "--full-context",
            "--yes",
        ),
        client_factory=fail_factory,
    )

    assert result == 1
    assert "CONTEXT_BUDGET_EXCEEDED" in capsys.readouterr().err
