import json
from pathlib import Path

import pytest

from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptRef, TranscriptSegment
from podcast_rag.indexing import main
from podcast_rag.ingestion.ledger import Ledger


def test_indexing_cli_runs_and_is_idempotent(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database_path = tmp_path / "ledger.sqlite3"
    episode = EpisodeRef(
        guid="episode-1",
        feed_url="https://example.com/feed.xml",
        title="Episode One",
        transcript=TranscriptRef(
            url="https://example.com/transcript.txt",
            format="txt",
            source="podcast_ns",
        ),
    )
    document = TranscriptDocument(
        episode_guid=episode.guid,
        source_url=episode.transcript.url,
        sha256="a" * 64,
        segments=[TranscriptSegment(start_ms=0, end_ms=0, speaker=None, text="Indexed text")],
    )
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, document)

    arguments = [
        "--db",
        str(database_path),
        "--chunk-chars",
        "100",
        "--chunk-overlap",
        "0",
        "--embedding-dims",
        "32",
    ]
    assert main(arguments) == 0
    first_payload = json.loads(capsys.readouterr().out)
    assert first_payload["indexed"] == 1
    assert first_payload["chunks"] == 1

    assert main(arguments) == 0
    second_payload = json.loads(capsys.readouterr().out)
    assert second_payload["indexed"] == 0


def test_indexing_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    assert "--embedding-dims" in capsys.readouterr().out
