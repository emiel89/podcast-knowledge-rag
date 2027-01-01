import json
from pathlib import Path

import pytest

from podcast_rag.evaluation import main


def test_map_reduce_cli_writes_offline_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_dir = tmp_path / "plan"

    result = main(
        [
            "--segments",
            "12",
            "--output-dir",
            str(output_dir),
            "--map-reduce",
            "--max-context-chars",
            "10000",
            "--max-calls",
            "12",
        ]
    )

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["within_budget"] is True
    assert payload["batches"]
    assert len(payload["assigned_chunk_ids"]) == payload["total_chunks"]
    assert payload["missing_chunk_ids"] == []
    assert (output_dir / "map-reduce-plan.json").exists()
    assert not (output_dir / "evaluation.sqlite3").exists()


def test_map_reduce_cli_overflow_writes_plan_without_client(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "plan"

    result = main(
        [
            "--segments",
            "12",
            "--output-dir",
            str(output_dir),
            "--map-reduce",
            "--max-context-chars",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert result == 2
    assert "CONTEXT_BUDGET_EXCEEDED" in captured.err
    payload = json.loads(captured.out)
    assert payload["within_budget"] is False
    assert payload["failure_reason"] == "CONTEXT_BUDGET_EXCEEDED"
    assert (output_dir / "map-reduce-plan.json").exists()
    assert not (output_dir / "evaluation.sqlite3").exists()


def test_map_reduce_cli_enforces_call_budget(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = main(
        [
            "--segments",
            "12",
            "--output-dir",
            str(tmp_path / "plan"),
            "--map-reduce",
            "--max-context-chars",
            "10000",
            "--max-calls",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert result == 2
    assert "MAP_REDUCE_CALL_BUDGET_EXCEEDED" in captured.err
    assert json.loads(captured.out)["failure_reason"] == "MAP_REDUCE_CALL_BUDGET_EXCEEDED"


def test_map_reduce_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    help_output = capsys.readouterr().out
    assert "--map-reduce" in help_output
    assert "--max-calls" in help_output
    assert "--max-total-cost" in help_output
