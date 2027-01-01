import json
from pathlib import Path

import pytest

from podcast_rag.generation.exporters import export_study_guide
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.verification import main
from tests.grounding_helpers import make_episode
from tests.test_generation_pipeline import actual_guide, make_document


def test_verification_cli_accepts_valid_and_rejects_tampered_guides(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    episode = make_episode()
    guide = actual_guide()
    embedder = HashingEmbedder(dimensions=16)
    database_path = tmp_path / "ledger.sqlite3"
    with Ledger(database_path) as ledger:
        ledger.save_transcript(episode, make_document())
        run_indexing(ledger, embedder=embedder)
        paths = export_study_guide(guide, tmp_path / "out")

    arguments = ["--db", str(database_path), "--guide", str(paths.json_path)]
    assert main(arguments) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["episode_guid"] == episode.guid

    tampered = json.loads(paths.json_path.read_text())
    tampered["summary"]["major_points"][0]["text"] = "Unsupported [missing | 00:00:00]"
    tampered["summary"]["major_points"][0]["citations"][0]["chunk_id"] = "missing"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered))

    assert main(["--db", str(database_path), "--guide", str(tampered_path)]) == 1
    assert "verification failed" in capsys.readouterr().err


def test_verification_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    assert "--guide" in capsys.readouterr().out
