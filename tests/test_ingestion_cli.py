from pathlib import Path

import pytest

from podcast_rag.ingestion import main


def test_ingestion_cli_reports_local_input_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = main(
        [
            "--opml",
            str(tmp_path / "missing.opml"),
            "--db",
            str(tmp_path / "ledger.sqlite3"),
        ]
    )

    assert result == 2
    assert "ingestion failed" in capsys.readouterr().err


def test_ingestion_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    assert "--opml" in capsys.readouterr().out
