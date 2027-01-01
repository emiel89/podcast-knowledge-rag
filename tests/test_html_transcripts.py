import hashlib

import pytest

from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.html_transcripts import parse_html_transcript


def row(
    index: int,
    timestamp: str,
    text: str,
    *,
    speaker: str | None = None,
    chunk_index: int | None = None,
    attrs: str = "",
) -> str:
    speaker_attr = f' data-speaker="{speaker}"' if speaker is not None else ""
    actual_index = index if chunk_index is None else chunk_index
    return (
        f'<div id="transcription-{index}"{speaker_attr}{attrs}>'
        f'<span class="timestamp-x">{timestamp}</span>'
        f'<span data-chunk-index="{actual_index}">{text}</span></div>'
    )


def document(*rows: str, head: str = "", body_prefix: str = "") -> bytes:
    return (f"<html><head>{head}</head><body>{body_prefix}{''.join(rows)}</body></html>").encode()


def test_html_extracts_explicit_rows_metadata_and_derived_timing() -> None:
    head = (
        "<title>Fallback title</title>"
        '<meta property="og:title" content="Episode &amp; One">'
        '<link rel="canonical" href="https://example.com/episodes/1">'
        '<meta name="podcast:episode:guid" content="episode-1">'
        '<meta name="duration" content="00:10">'
    )
    content = document(
        row(0, "0:00", "Hello <em>world</em>.", speaker="Alice"),
        row(1, "0:05", "Second &amp; final.", speaker="Bob"),
        head=head,
        body_prefix="<script>window.notTranscript = true;</script>",
    )

    result = parse_html_transcript(content, source_url="https://example.com/episodes/1")

    assert result.title == "Episode & One"
    assert str(result.canonical_url) == "https://example.com/episodes/1"
    assert result.episode_guid == "episode-1"
    assert result.duration_ms == 10_000
    assert result.report.sha256 == hashlib.sha256(content).hexdigest()
    assert result.report.byte_count == len(content)
    assert result.report.segment_count == 2
    assert result.report.timed_segment_count == 2
    assert result.report.speaker_labelled_segment_count == 2
    assert result.report.timing_status == "derived"
    assert result.report.speaker_status == "labelled"
    assert result.report.monotonic is True
    assert result.report.content_preserved is True
    assert [segment.chunk_index for segment in result.segments] == [0, 1]
    assert [segment.start_ms for segment in result.segments] == [0, 5_000]
    assert [segment.end_ms for segment in result.segments] == [5_000, 10_000]
    assert [segment.speaker for segment in result.segments] == ["Alice", "Bob"]
    assert [segment.text for segment in result.segments] == ["Hello world.", "Second & final."]
    assert result.segments[0].source_timestamp == "0:00"
    assert all(segment.timing == "derived" for segment in result.segments)


def test_html_without_duration_has_partial_timing_and_no_invented_final_end() -> None:
    content = document(row(0, "0:00", "One"), row(1, "0:05", "Two"))

    result = parse_html_transcript(content)

    assert result.duration_ms is None
    assert result.segments[-1].end_ms is None
    assert result.report.timing_status == "partial"
    assert result.report.monotonic is True


def test_html_does_not_infer_speakers_from_dialogue_colons() -> None:
    content = document(row(0, "0:00", "Alice: this is dialogue, not metadata."))

    result = parse_html_transcript(content)

    assert result.segments[0].speaker is None
    assert result.segments[0].text == "Alice: this is dialogue, not metadata."
    assert result.report.speaker_status == "unlabelled"


def test_html_preserves_duplicate_timestamps_with_a_review_warning() -> None:
    content = document(row(0, "0:05", "First"), row(1, "0:05", "Second"))

    result = parse_html_transcript(content)

    assert result.segments[0].end_ms == result.segments[1].start_ms
    assert result.report.monotonic is True
    assert len(result.report.errors) == 1
    assert "Duplicate" in result.report.errors[0]


def test_html_rejects_truncation_markers() -> None:
    content = document(row(0, "0:00", "Partial [Content truncated]"))

    with pytest.raises(InputFormatError, match="truncat"):
        parse_html_transcript(content)


def test_html_rejects_active_content_inside_transcript_rows() -> None:
    scripted = document(row(0, "0:00", "Hello<script>alert(1)</script>"))
    event_handler = document(row(0, "0:00", "Hello", attrs=' onclick="alert(1)"'))

    with pytest.raises(InputFormatError, match="active|script"):
        parse_html_transcript(scripted)
    with pytest.raises(InputFormatError, match="active|event"):
        parse_html_transcript(event_handler)


def test_html_rejects_malformed_mismatched_and_nonmonotonic_rows() -> None:
    malformed = (
        b'<html><body><div id="transcription-0">'
        b'<span class="timestamp-x">0:00</span>'
        b'<span data-chunk-index="0">Hello</span></body></html>'
    )
    mismatched = document(row(0, "0:00", "Hello", chunk_index=4))
    nonmonotonic = document(row(0, "0:10", "Late"), row(1, "0:05", "Early"))
    invalid_time = document(row(0, "0:99", "Bad"))

    for content, message in (
        (malformed, "(?i)closed|malformed"),
        (mismatched, "chunk|index"),
        (nonmonotonic, "monotonic|increasing"),
        (invalid_time, "timestamp"),
    ):
        with pytest.raises(InputFormatError, match=message):
            parse_html_transcript(content)


def test_html_rejects_malformed_json_metadata() -> None:
    content = document(
        row(0, "0:00", "Hello"),
        body_prefix='<script type="application/ld+json">{not valid json}</script>',
    )

    with pytest.raises(InputFormatError, match="JSON"):
        parse_html_transcript(content)


def test_html_requires_explicit_transcript_markup() -> None:
    with pytest.raises(InputFormatError, match="transcript"):
        parse_html_transcript(b"<html><body><p>Just shownotes, not a transcript.</p></body></html>")


def test_html_rejects_unsafe_canonical_urls() -> None:
    content = document(
        row(0, "0:00", "Hello"),
        head='<link rel="canonical" href="javascript:alert(1)">',
    )

    with pytest.raises(InputFormatError, match="URL|canonical"):
        parse_html_transcript(content, source_url="https://example.com/episode")
