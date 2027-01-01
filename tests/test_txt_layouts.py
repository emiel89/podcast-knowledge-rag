import hashlib
from pathlib import Path
from typing import Literal

import pytest

from podcast_rag.contracts import EpisodeRef, TranscriptRef
from podcast_rag.errors import GenerationError, InputFormatError
from podcast_rag.generation import main as generation_main
from podcast_rag.generation.control_points import build_control_point_plan
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.transcripts import parse_transcript
from podcast_rag.ingestion.txt_layouts import (
    parse_txt_result,
    require_txt_generation_eligible,
    txt_indexing_eligible,
)


def make_episode() -> EpisodeRef:
    return EpisodeRef(
        guid="episode-txt",
        feed_url="https://example.com/feed.xml",
        title="TXT episode",
        transcript=TranscriptRef(
            url="https://example.com/transcript.txt",
            format="txt",
            source="show_notes",
        ),
    )


def parse_content(
    content: str,
    *,
    metadata: bool = True,
    duration_ms: int | None = None,
    completeness: Literal["verified", "unverified"] = "unverified",
    speaker_names: list[str] | None = None,
):
    episode = make_episode() if metadata else None
    return parse_txt_result(
        content.encode(),
        episode_metadata=episode,
        source_url="https://example.com/transcript.txt" if metadata else None,
        expected_duration_ms=duration_ms,
        completeness_status=completeness,
        speaker_names=speaker_names,
    )


def test_plain_single_line_txt_does_not_invent_timestamps() -> None:
    content = "Hello without timestamps."
    result = parse_content(content)

    assert result.report.layout == "plain_single_line"
    assert result.report.timing_status == "unavailable"
    assert result.report.speaker_status == "unlabelled"
    assert result.report.generation_eligible is False
    assert result.report.content_preserved is True
    assert result.report.sha256 == hashlib.sha256(content.encode()).hexdigest()
    assert len(result.segments) == 1
    assert result.segments[0].start_ms is None
    assert result.segments[0].end_ms is None
    assert result.segments[0].timing == "unavailable"


def test_plain_multiline_txt_preserves_headers_lines_and_explicit_speakers() -> None:
    result = parse_content(
        "Transcript\r\nAlice: First line.\r\nSecond line.\r\nThird line.\r\n",
        speaker_names=["Alice", "Bob"],
    )

    assert result.report.layout == "plain_multiline"
    assert result.metadata_lines == ["Transcript"]
    assert len(result.segments) == 3
    assert result.segments[0].speaker == "Alice"
    assert result.segments[0].text == "First line."
    assert result.segments[1].speaker is None
    assert all(segment.start_ms is None for segment in result.segments)
    assert result.report.speaker_labelled_segment_count == 1
    assert result.report.content_preserved is True
    assert result.report.generation_eligible is False


def test_timestamped_txt_derives_ends_and_preserves_continuations() -> None:
    result = parse_content(
        "(1) Episode header - YouTube\n\n[00:03] First line\ncontinuation\n\n[00:10] Second line\n",
        duration_ms=20_000,
    )

    assert result.report.layout == "timestamped_lines"
    assert result.metadata_lines == ["(1) Episode header - YouTube"]
    assert len(result.segments) == 2
    first, second = result.segments
    assert first.start_ms == 3_000
    assert first.end_ms == 10_000
    assert first.timing == "derived"
    assert first.text == "First line continuation"
    assert second.start_ms == 10_000
    assert second.end_ms == 20_000
    assert result.report.timing_status == "derived"
    assert result.report.monotonic is True
    assert result.report.content_preserved is True
    assert result.report.metadata_status == "complete"
    assert result.report.generation_eligible is False
    assert txt_indexing_eligible(result.report) is True


def test_timestamped_txt_without_final_duration_is_partial_and_not_indexable() -> None:
    result = parse_content("[00:03] First line\n[00:10] Second line\n")

    assert result.segments[-1].end_ms is None
    assert result.report.timing_status == "partial"
    assert result.report.generation_eligible is False
    assert txt_indexing_eligible(result.report) is False


def test_unrecognized_preamble_is_preserved_and_blocks_indexing() -> None:
    result = parse_content(
        "Spoken preamble without a timestamp\n[00:03] Timed line\n",
        duration_ms=10_000,
    )

    assert result.metadata_lines == []
    assert result.segments[0].text == "Spoken preamble without a timestamp"
    assert result.segments[0].start_ms is None
    assert result.segments[0].timing == "unavailable"
    assert result.report.timing_status == "partial"
    assert result.report.content_preserved is True
    assert txt_indexing_eligible(result.report) is False


def test_timestamped_txt_rejects_nonmonotonic_and_malformed_times() -> None:
    with pytest.raises(InputFormatError, match="monotonic|increasing"):
        parse_content("[00:10] Late\n[00:03] Early\n")
    with pytest.raises(InputFormatError, match="timestamp"):
        parse_content("[00:99] Invalid\n")


def test_exact_timed_txt_can_pass_generation_gate_with_verified_metadata() -> None:
    content = "[Alice] (0:00 - 0:05)\nFirst answer.\n\n[Bob] (0:05 - 0:10)\nSecond answer.\n"
    episode = make_episode()
    assert episode.transcript is not None
    document = parse_transcript(
        content.encode(),
        episode_guid=episode.guid,
        ref=episode.transcript,
        strict_txt=True,
        episode_metadata=episode,
        completeness_status="verified",
    )

    assert document.txt_report is not None
    assert document.txt_report.layout == "transistor_timed"
    assert document.txt_report.timing_status == "exact"
    assert document.txt_report.speaker_status == "labelled"
    assert document.txt_report.generation_eligible is True
    assert txt_indexing_eligible(document.txt_report) is True
    require_txt_generation_eligible(document)


def test_generation_gate_rejects_ineligible_txt_document() -> None:
    episode = make_episode()
    assert episode.transcript is not None
    document = parse_transcript(
        b"Plain text without timestamps",
        episode_guid=episode.guid,
        ref=episode.transcript,
        strict_txt=True,
        episode_metadata=episode,
    )

    assert document.txt_report is not None
    assert document.txt_report.generation_eligible is False
    with pytest.raises(GenerationError, match="TXT"):
        require_txt_generation_eligible(document)


def test_strict_document_requires_complete_matching_metadata() -> None:
    episode = make_episode()
    assert episode.transcript is not None
    with pytest.raises(InputFormatError, match="metadata"):
        parse_transcript(
            b"Plain text",
            episode_guid=episode.guid,
            ref=episode.transcript,
            strict_txt=True,
        )

    other_ref = TranscriptRef(
        url="https://example.com/other.txt",
        format="txt",
        source="show_notes",
    )
    with pytest.raises(InputFormatError, match="metadata|source"):
        parse_transcript(
            b"Plain text",
            episode_guid=episode.guid,
            ref=other_ref,
            strict_txt=True,
            episode_metadata=episode,
        )


def test_parse_transcript_attaches_report_without_changing_legacy_segments() -> None:
    episode = make_episode()
    assert episode.transcript is not None
    document = parse_transcript(
        b"Alice: First paragraph.\n\nSecond paragraph without a speaker.\n",
        episode_guid=episode.guid,
        ref=episode.transcript,
        strict_txt=True,
        episode_metadata=episode,
        speaker_names=["Alice"],
    )

    assert document.txt_report is not None
    assert len(document.segments) == 2
    assert document.segments[0].start_ms == 0
    assert document.segments[0].end_ms == 0
    assert document.segments[0].speaker == "Alice"
    assert document.segments[1].text == "Second paragraph without a speaker."


def test_indexing_gate_rejects_ineligible_txt_before_chunking(tmp_path: Path) -> None:
    episode = make_episode()
    assert episode.transcript is not None
    document = parse_transcript(
        b"Plain text without timestamps",
        episode_guid=episode.guid,
        ref=episode.transcript,
        strict_txt=True,
        episode_metadata=episode,
    )

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        summary = run_indexing(ledger, embedder=HashingEmbedder(dimensions=16))

        assert summary.indexed == 0
        assert summary.chunks == 0
        assert summary.failed == 1
        assert "TXT" in summary.errors[0]
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None and entry.status == "failed"
        count = ledger.connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert count == 0


def test_dialogue_colons_are_not_inferred_as_speaker_labels() -> None:
    result = parse_content(
        "[00:03] We gaan eerdere zeepen af om te begrijpen waarom die uiteen patten "
        "en we stellen [muziek] de vraag: zitten er ook voordelen aan een bubbel?\n"
        '[00:10] Zij zegt: "Ja, dat is een voorbeeld."\n',
        duration_ms=20_000,
    )

    assert result.report.speaker_labelled_segment_count == 0
    assert result.report.speaker_status == "unlabelled"
    assert all(segment.speaker is None for segment in result.segments)
    assert result.report.content_preserved is True


def test_unknown_speaker_prefix_is_preserved_as_text() -> None:
    result = parse_content(
        "Alice: Known speaker.\nMallory: Unknown speaker.\nThird line.",
        speaker_names=["Alice"],
    )

    assert result.segments[0].speaker == "Alice"
    assert result.segments[1].speaker is None
    assert result.segments[1].text == "Mallory: Unknown speaker."
    assert result.report.content_preserved is True


def test_control_point_plan_rejects_ineligible_txt_before_context_construction(
    tmp_path: Path,
) -> None:
    episode = make_episode()
    assert episode.transcript is not None
    document = parse_transcript(
        b"Plain text without timestamps",
        episode_guid=episode.guid,
        ref=episode.transcript,
        strict_txt=True,
        episode_metadata=episode,
    )

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        ledger.mark_indexed(str(episode.feed_url), episode.guid, document.sha256)
        with pytest.raises(GenerationError, match="TXT"):
            build_control_point_plan(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                hosts=["Alice", "Bob"],
                unsupported_topic="Missing topic",
                max_context_chars=1_000,
            )


def test_generation_cli_preflight_blocks_client_and_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    episode = make_episode()
    assert episode.transcript is not None
    document = parse_transcript(
        b"Plain text without timestamps",
        episode_guid=episode.guid,
        ref=episode.transcript,
        strict_txt=True,
        episode_metadata=episode,
    )
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, document)
        ledger.mark_indexed(str(episode.feed_url), episode.guid, document.sha256)

    def fail_client(_settings: object) -> None:
        raise AssertionError("Client must not be constructed")

    monkeypatch.setattr("podcast_rag.generation.MistralApiClient", fail_client)
    output_dir = tmp_path / "out"
    result = generation_main(
        [
            "--db",
            str(database_path),
            "--feed-url",
            str(episode.feed_url),
            "--episode-guid",
            episode.guid,
            "--output-dir",
            str(output_dir),
        ]
    )

    assert result == 2
    assert "TXT" in capsys.readouterr().err
    assert not output_dir.exists()


def test_truncation_marker_is_reported_and_blocks_generation() -> None:
    result = parse_content("Complete text\n[Content truncated]")

    assert result.report.content_preserved is False
    assert result.report.completeness_status == "unverified"
    assert result.report.generation_eligible is False
    assert any("truncat" in error.casefold() for error in result.report.errors)
    assert txt_indexing_eligible(result.report) is False
