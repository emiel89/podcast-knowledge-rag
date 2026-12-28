from pathlib import Path

import pytest

from podcast_rag.contracts import (
    Abstention,
    ActiveRecall,
    CoreSummary,
    EpisodeStudyGuide,
    HostUniqueFraming,
    TranscriptDocument,
    TranscriptSegment,
)
from podcast_rag.errors import GenerationError
from podcast_rag.generation.pipeline import run_generation
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from tests.grounding_helpers import (
    cited_text,
    make_chunk,
    make_citation,
    make_episode,
    make_final_guide,
    make_guide,
)


class FakeGenerationClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_document() -> TranscriptDocument:
    episode = make_episode()
    assert episode.transcript is not None
    return TranscriptDocument(
        episode_guid=episode.guid,
        source_url=episode.transcript.url,
        sha256="a" * 64,
        segments=[
            TranscriptSegment(
                start_ms=0,
                end_ms=5_000,
                speaker="Alice",
                text="Retrieval is a filter that grounds every answer in evidence.",
            ),
            TranscriptSegment(
                start_ms=5_000,
                end_ms=10_000,
                speaker="Bob",
                text="A contrasting view is also stated.",
            ),
        ],
    )


def actual_guide() -> EpisodeStudyGuide:
    episode = make_episode()
    document = make_document()
    chunk = chunk_transcript(episode, document)[0]
    return make_final_guide(chunk, episode)


def test_generation_validates_exports_and_marks_episode(tmp_path: Path) -> None:
    episode = make_episode()
    document = make_document()
    guide = actual_guide()
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([guide.model_dump_json()])
    output_dir = tmp_path / "out"

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)
        result = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=output_dir,
            embedder=embedder,
        )

        assert result.attempts == 1
        assert result.guide == guide
        assert result.paths.json_path.exists()
        assert make_chunk().text in client.calls[0][1]
        assert document.sha256 in client.calls[0][1]
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None and entry.status == "generated"


def test_generation_retries_with_validation_feedback(tmp_path: Path) -> None:
    episode = make_episode()
    guide = actual_guide()
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient(["{not valid json", guide.model_dump_json()])

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        result = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=tmp_path / "out",
            embedder=embedder,
            max_attempts=2,
        )

    assert result.attempts == 2
    assert len(client.calls) == 2
    assert "Previous output failed validation" in client.calls[1][1]


def test_generation_rejects_insufficient_quiz_mix_without_export(tmp_path: Path) -> None:
    episode = make_episode()
    chunk = chunk_transcript(episode, make_document())[0]
    guide = make_guide(chunk, episode)
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([guide.model_dump_json()])
    output_dir = tmp_path / "out"

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        with pytest.raises(GenerationError, match="at least 3"):
            run_generation(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                client=client,
                output_dir=output_dir,
                embedder=embedder,
                max_attempts=1,
            )

    assert len(client.calls) == 1
    assert not output_dir.exists()


def test_generation_retries_with_quiz_composition_feedback(tmp_path: Path) -> None:
    episode = make_episode()
    document = make_document()
    chunk = chunk_transcript(episode, document)[0]
    invalid = make_guide(chunk, episode)
    valid = make_final_guide(chunk, episode)
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([invalid.model_dump_json(), valid.model_dump_json()])

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)
        result = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=tmp_path / "out",
            embedder=embedder,
            max_attempts=2,
        )

    assert result.attempts == 2
    assert "at least 3" in client.calls[1][1]


def test_generation_passes_expected_abstention_topics_to_prompt_and_validator(
    tmp_path: Path,
) -> None:
    episode = make_episode()
    guide = actual_guide()
    guide.abstentions = [Abstention(topic="Launch code", reason="No supporting retrieved context")]
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([guide.model_dump_json()])

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        result = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=tmp_path / "out",
            embedder=embedder,
            expected_abstention_topics=["Launch code"],
            max_attempts=1,
        )

    assert result.guide == guide
    assert "Expected abstention topics" in client.calls[0][1]
    assert "Launch code" in client.calls[0][1]


def test_generation_rejects_missing_expected_abstention_without_export(
    tmp_path: Path,
) -> None:
    episode = make_episode()
    guide = actual_guide()
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([guide.model_dump_json()])
    output_dir = tmp_path / "out"

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        with pytest.raises(GenerationError, match="Missing expected abstention topics"):
            run_generation(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                client=client,
                output_dir=output_dir,
                embedder=embedder,
                expected_abstention_topics=["Launch code"],
                max_attempts=1,
            )

    assert not output_dir.exists()


def test_generation_never_exports_repeated_grounding_failures(tmp_path: Path) -> None:
    episode = make_episode()
    chunk = chunk_transcript(episode, make_document())[0]
    bad_guide = make_guide(chunk, episode)
    missing = make_citation(chunk).model_copy(update={"chunk_id": "missing"})
    bad_guide.summary.major_points[0] = cited_text("Unsupported", missing)
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([bad_guide.model_dump_json(), bad_guide.model_dump_json()])
    output_dir = tmp_path / "out"

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        with pytest.raises(GenerationError, match="attempts"):
            run_generation(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                client=client,
                output_dir=output_dir,
                embedder=embedder,
                max_attempts=2,
            )

        assert not output_dir.exists()
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None and entry.status == "indexed"


def test_generation_exports_abstention_only_output(tmp_path: Path) -> None:
    episode = make_episode()
    guide = actual_guide()
    guide.summary = CoreSummary(episode_guid=episode.guid)
    guide.host_framing = HostUniqueFraming(episode_guid=episode.guid)
    guide.active_recall = ActiveRecall(episode_guid=episode.guid)
    guide.abstentions = [Abstention(topic="unmentioned", reason="No supporting retrieved context")]
    embedder = HashingEmbedder(dimensions=16)
    client = FakeGenerationClient([guide.model_dump_json()])

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        result = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=tmp_path / "out",
            embedder=embedder,
            topics=["unmentioned"],
        )

    assert result.guide.abstentions[0].marker == "[NOT IN TRANSCRIPT]"
    assert result.paths.markdown_path.exists()


def test_generation_refuses_unindexed_episode_without_calling_model(tmp_path: Path) -> None:
    episode = make_episode()
    client = FakeGenerationClient([])
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, make_document())

        with pytest.raises(GenerationError, match="indexed"):
            run_generation(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                client=client,
                output_dir=tmp_path / "out",
            )

    assert client.calls == []
