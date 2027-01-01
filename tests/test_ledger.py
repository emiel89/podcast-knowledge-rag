import hashlib
from pathlib import Path

import pytest

from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptRef, TranscriptSegment
from podcast_rag.ingestion.ledger import Ledger


def make_episode(guid: str = "episode-1", with_transcript: bool = True) -> EpisodeRef:
    transcript = None
    if with_transcript:
        transcript = TranscriptRef(
            url="https://example.com/transcript.srt",
            format="srt",
            source="podcast_ns",
        )
    return EpisodeRef(
        guid=guid,
        feed_url="https://example.com/feed.xml",
        title="Episode One",
        transcript=transcript,
    )


def make_document(text: str = "Hello") -> TranscriptDocument:
    return TranscriptDocument(
        episode_guid="episode-1",
        source_url="https://example.com/transcript.srt",
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        segments=[TranscriptSegment(start_ms=0, end_ms=1_000, speaker=None, text=text)],
    )


def test_ledger_stores_and_reloads_transcript(tmp_path: Path) -> None:
    episode = make_episode()
    document = make_document()
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.upsert_episode(episode)
        assert ledger.save_transcript(episode, document) is True

        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None
        assert entry.status == "transcript_found"
        assert entry.transcript_sha256 == document.sha256

        stored = ledger.get_transcript(str(episode.feed_url), episode.guid)
        assert stored is not None
        assert stored.document == document
        assert stored.entry.episode.title == "Episode One"
        assert len(ledger.list_transcripts("transcript_found")) == 1


def test_ledger_save_is_idempotent(tmp_path: Path) -> None:
    episode = make_episode()
    document = make_document()
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        assert ledger.save_transcript(episode, document) is False

        assert ledger.connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1
        assert ledger.connection.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 1


def test_changed_transcript_replaces_stored_version(tmp_path: Path) -> None:
    episode = make_episode()
    first = make_document("First version")
    second = make_document("Second version")
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, first)
        ledger.save_transcript(episode, second)

        stored = ledger.get_transcript(str(episode.feed_url), episode.guid)
        assert stored is not None
        assert stored.document.sha256 == second.sha256
        assert stored.document.segments[0].text == "Second version"
        assert ledger.connection.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0] == 1


def test_ledger_records_skips_and_failures(tmp_path: Path) -> None:
    episode = make_episode(with_transcript=False)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.record_skipped(episode, "No transcript found")
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None
        assert entry.status == "skipped_no_transcript"
        assert entry.last_error == "No transcript found"

        ledger.record_failure(episode, "Network timeout")
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None
        assert entry.status == "failed"
        assert entry.attempt_count == 1
        assert entry.last_error == "Network timeout"


def test_mark_indexed_requires_current_transcript_hash(tmp_path: Path) -> None:
    episode = make_episode()
    document = make_document()
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        with pytest.raises(KeyError):
            ledger.mark_indexed(str(episode.feed_url), episode.guid, "b" * 64)

        ledger.mark_indexed(str(episode.feed_url), episode.guid, document.sha256)
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None
        assert entry.status == "indexed"
        assert len(ledger.list_transcripts("indexed")) == 1
