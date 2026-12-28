import json
from pathlib import Path

import pytest

from podcast_rag.evaluation import main


def test_evaluation_cli_writes_offline_report_without_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("PODCAST_RAG_API_KEY", raising=False)
    monkeypatch.delenv("PODCAST_RAG_MODEL", raising=False)
    output_dir = tmp_path / "report"

    result = main(["--segments", "12", "--output-dir", str(output_dir)])

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["within_budget"] is True
    assert payload["retrieved_chunk_count"] == payload["chunk_count"]
    assert payload["retrieval_coverage_pct"] == 100
    assert len(payload["expected_fact_ids"]) == 12
    assert payload["missing_fact_ids"] == []
    assert payload["actual_usage"] is None
    report_path = output_dir / "evaluation-report.json"
    assert report_path.exists()
    assert json.loads(report_path.read_text()) == payload


def test_evaluation_cli_overflow_writes_report_before_any_client(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = tmp_path / "report"

    result = main(
        [
            "--segments",
            "12",
            "--output-dir",
            str(output_dir),
            "--max-context-chars",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert result == 2
    assert "CONTEXT_BUDGET_EXCEEDED" in captured.err
    payload = json.loads(captured.out)
    assert payload["within_budget"] is False
    assert payload["retrieved_chunk_count"] == 0
    assert len(payload["missing_fact_ids"]) == 12
    assert (output_dir / "evaluation-report.json").exists()


def test_evaluation_cli_120_compares_baseline_with_full_context(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    result = main(["--segments", "120", "--output-dir", str(tmp_path / "report")])

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["chunk_count"] == 120
    assert payload["transcript_characters"] > 70_000
    assert payload["baseline_coverage_pct"] < 100
    assert payload["retrieval_coverage_pct"] == 100
    assert payload["missing_fact_ids"] == []
    assert all(region["full_context_coverage_pct"] == 100 for region in payload["regions"])
    assert any(region["baseline_coverage_pct"] < 100 for region in payload["regions"])


def test_evaluation_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    assert "--max-context-chars" in capsys.readouterr().out
