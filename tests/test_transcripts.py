from pathlib import Path
from typing import Literal

import pytest

from podcast_rag.contracts import TranscriptDocument, TranscriptRef
from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.transcripts import parse_transcript

FIXTURES = Path(__file__).parent / "fixtures"


def parse_fixture(
    name: str, transcript_format: Literal["srt", "vtt", "json", "txt"]
) -> TranscriptDocument:
    ref = TranscriptRef(
        url=f"https://example.com/{name}",
        format=transcript_format,
        source="podcast_ns",
    )
    return parse_transcript(
        (FIXTURES / name).read_bytes(),
        episode_guid="episode-1",
        ref=ref,
    )


def parse_txt(content: str) -> TranscriptDocument:
    ref = TranscriptRef(
        url="https://example.com/transcript.txt",
        format="txt",
        source="podcast_ns",
    )
    return parse_transcript(
        content.encode(),
        episode_guid="episode-1",
        ref=ref,
    )


def test_parse_srt_preserves_timestamps_and_speakers() -> None:
    document = parse_fixture("episode-1.srt", "srt")

    assert len(document.segments) == 2
    assert document.segments[0].start_ms == 0
    assert document.segments[0].end_ms == 2_500
    assert document.segments[0].speaker == "Alice"
    assert document.segments[0].text == "Welcome to the show."
    assert document.segments[1].speaker == "Bob"
    assert len(document.sha256) == 64


def test_parse_vtt_supports_voice_tags_and_cue_settings() -> None:
    document = parse_fixture("episode-2.vtt", "vtt")

    assert len(document.segments) == 2
    assert document.segments[0].speaker == "Alice"
    assert document.segments[0].text == "Hello from VTT."
    assert document.segments[1].start_ms == 2_000
    assert document.segments[1].end_ms == 4_500
    assert document.segments[1].text == "Second cue & more."


def test_parse_json_supports_milliseconds_and_seconds() -> None:
    document = parse_fixture("episode-3.json", "json")

    assert document.segments[0].end_ms == 1_500
    assert document.segments[1].start_ms == 1_500
    assert document.segments[1].end_ms == 3_000
    assert document.segments[1].speaker is None


def test_parse_txt_uses_paragraphs_when_timestamps_are_unavailable() -> None:
    document = parse_fixture("episode-4.txt", "txt")

    assert len(document.segments) == 2
    assert document.segments[0].speaker == "Alice"
    assert document.segments[0].start_ms == 0
    assert document.segments[1].text == "Second paragraph without a speaker."


def test_parse_txt_supports_bracketed_speakers_and_time_ranges() -> None:
    document = parse_txt(
        "[Kristin] (0:00 - 0:09)\n"
        "First answer.\n\n"
        "Continuation without a timestamp.\n\n"
        "[Regina] (1:02:03 - 1:02:05)\n"
        "Second answer.\n"
    )

    assert len(document.segments) == 2
    first, second = document.segments
    assert first.speaker == "Kristin"
    assert first.start_ms == 0
    assert first.end_ms == 9_000
    assert first.text == "First answer. Continuation without a timestamp."
    assert second.speaker == "Regina"
    assert second.start_ms == 3_723_000
    assert second.end_ms == 3_725_000
    assert second.text == "Second answer."


@pytest.mark.parametrize(
    "content",
    [
        "[Kristin] (0:00 - 0:99)\nInvalid seconds.",
        "[Kristin] (0:10 - 0:09)\nEnd before start.",
        "[Kristin] 0:00 - 0:09\nMalformed marker.",
        "Continuation first.\n\n[Kristin] (0:00 - 0:09)\nValid marker.",
    ],
)
def test_parse_txt_rejects_malformed_timed_content(content: str) -> None:
    with pytest.raises(InputFormatError):
        parse_txt(content)


def test_parse_transcript_rejects_empty_or_malformed_content() -> None:
    ref = TranscriptRef(
        url="https://example.com/transcript.srt",
        format="srt",
        source="podcast_ns",
    )

    with pytest.raises(InputFormatError):
        parse_transcript(b"", episode_guid="episode-1", ref=ref)

    with pytest.raises(InputFormatError):
        parse_transcript(b"not a valid cue", episode_guid="episode-1", ref=ref)
