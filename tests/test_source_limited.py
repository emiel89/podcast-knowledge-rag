import hashlib
from typing import Any

import pytest

from podcast_rag.contracts import (
    EpisodeRef,
    SourceLimitedChunk,
    SourceLimitedSegment,
    TranscriptRef,
)
from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.source_limited import (
    chunk_source_limited,
    parse_source_limited_txt,
)


def parse_content(content: str | bytes, **overrides: Any):
    arguments: dict[str, Any] = {
        "local_episode_key": "synthetic-episode",
        "identity_status": "user_supplied",
    }
    arguments.update(overrides)
    data = content.encode() if isinstance(content, str) else content
    return parse_source_limited_txt(data, **arguments)


def test_timed_but_unlabelled_txt_preserves_derived_time_without_speakers() -> None:
    content = "[00:03] First line\n[00:10] Second line\n"

    document = parse_content(content, expected_duration_ms=20_000)

    assert document.profile == "source_limited"
    assert document.local_episode_key == "synthetic-episode"
    assert document.identity_status == "user_supplied"
    assert document.metadata_status == "incomplete"
    assert document.timing_status == "derived"
    assert document.speaker_status == "unlabelled"
    assert document.completeness_status == "unverified"
    assert document.coverage_status == "selective"
    assert document.content_sha256 == hashlib.sha256(content.encode()).hexdigest()
    assert document.content_preserved is True
    assert [segment.ordinal for segment in document.segments] == [0, 1]
    assert [segment.start_ms for segment in document.segments] == [3_000, 10_000]
    assert [segment.end_ms for segment in document.segments] == [10_000, 20_000]
    assert all(segment.speaker is None for segment in document.segments)

    chunks = chunk_source_limited(document, max_chars=100, overlap=0)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.local_episode_key == document.local_episode_key
    assert chunk.source_sha256 == document.content_sha256
    assert chunk.start_ms == 3_000
    assert chunk.end_ms == 20_000
    assert chunk.timing_status == "derived"
    assert chunk.speaker_status == "unlabelled"
    assert chunk.speakers == []
    assert chunk.chunk_id == chunk_source_limited(document, max_chars=100, overlap=0)[0].chunk_id


def test_untimed_plain_txt_uses_null_times_and_deterministic_local_identity() -> None:
    content = "First plain line.\nSecond plain line.\n"
    arguments = {"local_episode_key": None, "identity_status": "unverified"}

    first = parse_content(content, **arguments)
    second = parse_content(content, **arguments)
    different = parse_content("Different plain text.", **arguments)

    assert first.identity_status == "unverified"
    assert first.local_episode_key.startswith("local-")
    assert first.local_episode_key == second.local_episode_key
    assert first.local_episode_key != different.local_episode_key
    assert first.timing_status == "unavailable"
    assert first.speaker_status == "unlabelled"
    assert all(segment.start_ms is None and segment.end_ms is None for segment in first.segments)
    chunks = chunk_source_limited(first, max_chars=80, overlap=0)
    assert all(chunk.start_ms is None and chunk.end_ms is None for chunk in chunks)
    assert all(chunk.timing_status == "unavailable" for chunk in chunks)
    assert first.model_dump_json() == second.model_dump_json()


def test_partial_speakers_are_derived_without_inferring_dialogue_colons() -> None:
    document = parse_content(
        "Alice: Known speaker.\nMallory: Unknown speaker.\nThird line.",
        speaker_names=["Alice"],
    )

    assert document.speaker_status == "partial"
    assert [segment.speaker for segment in document.segments] == ["Alice", None, None]
    assert document.segments[1].text == "Mallory: Unknown speaker."
    assert document.content_preserved is True
    chunks = chunk_source_limited(document, max_chars=50, overlap=0)
    assert any(chunk.speaker_status == "partial" for chunk in chunks)
    assert all(chunk.speaker_status != "labelled" for chunk in chunks)

    dialogue = parse_content("We ask: why is this claim supported?\n")
    assert dialogue.speaker_status == "unlabelled"
    assert dialogue.segments[0].speaker is None
    assert dialogue.segments[0].text == "We ask: why is this claim supported?"


def test_unverified_completeness_cannot_claim_comprehensive_coverage() -> None:
    with pytest.raises(ValueError, match="comprehensive"):
        parse_content(
            "Selective evidence only.",
            completeness_status="unverified",
            coverage_status="comprehensive",
        )

    selective = parse_content("Selective evidence only.", completeness_status="verified")
    assert selective.completeness_status == "verified"
    assert selective.coverage_status == "selective"

    comprehensive = parse_content(
        "Verified complete evidence.",
        completeness_status="verified",
        coverage_status="comprehensive",
    )
    assert comprehensive.coverage_status == "comprehensive"


def test_user_supplied_and_rss_identities_are_explicit() -> None:
    with pytest.raises(ValueError, match="local_episode_key"):
        parse_content("Missing key.", local_episode_key=None, identity_status="user_supplied")

    with pytest.raises(ValueError, match="RSS"):
        parse_content(
            "Unverified RSS claim.",
            identity_status="rss_verified",
            rss_guid="episode-guid",
            feed_url="https://example.com/feed.xml",
        )

    episode = EpisodeRef(
        guid="episode-guid",
        feed_url="https://example.com/feed.xml",
        title="Synthetic episode",
        transcript=TranscriptRef(
            url="https://example.com/transcript.txt",
            format="txt",
            source="show_notes",
        ),
    )
    arguments = {
        "local_episode_key": None,
        "identity_status": "rss_verified",
        "rss_guid": episode.guid,
        "feed_url": str(episode.feed_url),
        "episode_metadata": episode,
        "source_url": "https://example.com/transcript.txt",
    }
    first = parse_content("RSS identified text.", **arguments)
    second = parse_content("RSS identified text.", **arguments)
    assert first.identity_status == "rss_verified"
    assert first.metadata_status == "complete"
    assert first.episode_title == "Synthetic episode"
    assert first.local_episode_key.startswith("rss-")
    assert first.local_episode_key != episode.guid
    assert first.local_episode_key == second.local_episode_key


def test_source_limited_models_reject_placeholder_or_incomplete_exact_timing() -> None:
    with pytest.raises(ValueError, match="unavailable"):
        SourceLimitedSegment(
            ordinal=0,
            start_ms=None,
            end_ms=0,
            speaker=None,
            text="Invalid null timing",
            timing="unavailable",
        )

    with pytest.raises(ValueError, match="unavailable"):
        SourceLimitedChunk(
            chunk_id="placeholder",
            local_episode_key="synthetic-episode",
            source_sha256="0" * 64,
            ordinal=0,
            start_ms=0,
            end_ms=0,
            speakers=[],
            text="Placeholder timestamps are forbidden",
            timing_status="unavailable",
            speaker_status="unlabelled",
        )

    with pytest.raises(ValueError, match="exact"):
        SourceLimitedChunk(
            chunk_id="exact",
            local_episode_key="synthetic-episode",
            source_sha256="0" * 64,
            ordinal=0,
            start_ms=0,
            end_ms=None,
            speakers=[],
            text="Exact timing needs an end",
            timing_status="exact",
            speaker_status="unlabelled",
        )


def test_long_chunks_never_interpolate_or_fabricate_timestamps() -> None:
    untimed = parse_content("abcdefghijklmnopqrstuvwxyz0123456789")
    untimed_chunks = chunk_source_limited(untimed, max_chars=20, overlap=5)
    assert len(untimed_chunks) > 1
    assert all(chunk.start_ms is None and chunk.end_ms is None for chunk in untimed_chunks)
    assert untimed_chunks[0].text[-5:] == untimed_chunks[1].text[:5]

    timed = parse_content("[Alice] (0:00 - 0:10)\nabcdefghijklmnopqrstuvwxyz0123456789")
    timed_chunks = chunk_source_limited(timed, max_chars=20, overlap=5)
    assert len(timed_chunks) > 1
    assert all(chunk.start_ms == 0 and chunk.end_ms == 10_000 for chunk in timed_chunks)
    assert all(chunk.timing_status == "exact" for chunk in timed_chunks)


def test_source_limited_parser_fails_closed_on_truncation_and_bad_time() -> None:
    with pytest.raises(InputFormatError, match="truncation|preserv"):
        parse_content("Partial transcript [content truncated]")

    with pytest.raises(InputFormatError, match="monotonic|increasing"):
        parse_content("[00:10] Late\n[00:03] Early\n")


def test_chunking_rejects_invalid_window_and_is_idempotent() -> None:
    document = parse_content("One\nTwo\nThree\n")
    with pytest.raises(ValueError, match="overlap"):
        chunk_source_limited(document, max_chars=20, overlap=20)

    first = chunk_source_limited(document, max_chars=20, overlap=0)
    second = chunk_source_limited(document, max_chars=20, overlap=0)
    assert [chunk.model_dump_json() for chunk in first] == [
        chunk.model_dump_json() for chunk in second
    ]
    assert [chunk.ordinal for chunk in first] == list(range(len(first)))
