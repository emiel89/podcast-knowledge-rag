import pytest

from podcast_rag.cli import main


def test_cli_help_lists_independent_stages(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    for stage in (
        "ingestion",
        "discovery",
        "indexing",
        "retrieval",
        "generation",
        "verification",
        "golden-set",
    ):
        assert stage in output


def test_cli_rejects_unknown_stage() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["unknown"])

    assert exit_info.value.code == 2
