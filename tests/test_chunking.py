import hashlib

import pytest

from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptSegment
from podcast_rag.indexing.chunking import chunk_transcript


def make_episode(guid: str = "episode-1") -> EpisodeRef:
    return EpisodeRef(
        guid=guid,
        feed_url="https://example.com/feed.xml",
        title="Episode One",
    )


def make_document(segments: list[TranscriptSegment], guid: str = "episode-1") -> TranscriptDocument:
    return TranscriptDocument(
        episode_guid=guid,
        source_url="https://example.com/transcript.srt",
        sha256=hashlib.sha256(b"transcript").hexdigest(),
        segments=segments,
    )


def test_chunking_preserves_metadata_speakers_and_deterministic_ids() -> None:
    episode = make_episode()
    document = make_document(
        [
            TranscriptSegment(
                start_ms=0,
                end_ms=2_500,
                speaker="Alice",
                text="Welcome to the show.",
            ),
            TranscriptSegment(
                start_ms=2_500,
                end_ms=5_000,
                speaker="Bob",
                text="Today we discuss retrieval.",
            ),
        ]
    )

    chunks = chunk_transcript(episode, document, max_chars=40, overlap=5)

    assert len(chunks) == 2
    assert [chunk.ordinal for chunk in chunks] == [0, 1]
    assert chunks[0].start_ms == 0
    assert chunks[0].end_ms == 2_500
    assert chunks[0].speakers == ["Alice"]
    assert chunks[0].text.startswith("Alice: Welcome")
    assert chunks[1].speakers == ["Bob"]
    assert chunks[1].start_ms == 2_500
    assert all(chunk.episode_guid == episode.guid for chunk in chunks)
    assert all(chunk.transcript_sha256 == document.sha256 for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == [
        chunk.chunk_id for chunk in chunk_transcript(episode, document, max_chars=40, overlap=5)
    ]


def test_long_segments_use_bounded_overlapping_windows() -> None:
    episode = make_episode()
    document = make_document(
        [
            TranscriptSegment(
                start_ms=0,
                end_ms=1_000,
                speaker=None,
                text="abcdefghijklmnopqrstuvwxyz0123456789",
            )
        ]
    )

    chunks = chunk_transcript(episode, document, max_chars=20, overlap=5)

    assert len(chunks) == 3
    assert all(len(chunk.text) <= 20 for chunk in chunks)
    assert chunks[0].text[-5:] == chunks[1].text[:5]
    assert chunks[1].text[-5:] == chunks[2].text[:5]
    assert chunks[0].start_ms == 0
    assert chunks[-1].end_ms == 1_000


def test_chunking_rejects_invalid_input() -> None:
    episode = make_episode()
    document = make_document([TranscriptSegment(start_ms=0, end_ms=0, speaker=None, text="Hello")])

    with pytest.raises(ValueError, match="overlap"):
        chunk_transcript(episode, document, max_chars=20, overlap=20)

    with pytest.raises(ValueError, match="episode_guid"):
        chunk_transcript(make_episode("other"), document)

    empty = make_document([TranscriptSegment(start_ms=0, end_ms=0, speaker=None, text=" ")])
    with pytest.raises(ValueError, match="chunkable"):
        chunk_transcript(episode, empty)
