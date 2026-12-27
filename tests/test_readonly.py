import sqlite3
from pathlib import Path

import pytest

from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.retrieval import main as retrieval_main
from podcast_rag.verification import main as verification_main
from tests.grounding_helpers import make_episode
from tests.test_generation_pipeline import make_document


def test_retrieval_does_not_create_missing_database(tmp_path: Path) -> None:
    database_path = tmp_path / "missing.sqlite3"

    result = retrieval_main(
        [
            "--db",
            str(database_path),
            "--feed-url",
            "https://example.com/feed.xml",
            "--episode-guid",
            "episode-1",
            "--query",
            "topic",
        ]
    )

    assert result == 2
    assert not database_path.exists()


def test_verification_does_not_create_missing_database(tmp_path: Path) -> None:
    database_path = tmp_path / "missing.sqlite3"
    guide_path = tmp_path / "guide.json"
    guide_path.write_text("{}")

    result = verification_main(["--db", str(database_path), "--guide", str(guide_path)])

    assert result == 1
    assert not database_path.exists()


def test_readonly_ledger_rejects_state_changes(tmp_path: Path) -> None:
    database_path = tmp_path / "ledger.sqlite3"
    episode = make_episode()
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, make_document())

    with Ledger(database_path, readonly=True) as ledger:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ledger.record_failure(episode, "Should not be written")
