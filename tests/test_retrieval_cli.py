import json
from pathlib import Path

import pytest

from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptRef, TranscriptSegment
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.retrieval import main


def test_retrieval_cli_outputs_ranked_chunks(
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
        sha256="b" * 64,
        segments=[
            TranscriptSegment(
                start_ms=0,
                end_ms=1_000,
                speaker=None,
                text="Retrieval evidence",
            )
        ],
    )
    embedder = HashingEmbedder(dimensions=32)
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)

    result = main(
        [
            "--db",
            str(database_path),
            "--feed-url",
            str(episode.feed_url),
            "--episode-guid",
            episode.guid,
            "--query",
            "retrieval",
            "--top-k",
            "1",
            "--embedding-dims",
            "32",
        ]
    )

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["chunk"]["text"] == "Retrieval evidence"
    assert payload[0]["chunk"]["chunk_id"]


def test_retrieval_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    assert "--feed-url" in capsys.readouterr().out
