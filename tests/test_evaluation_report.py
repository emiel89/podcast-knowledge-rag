import pytest

from podcast_rag.evaluation.fixture import build_evaluation_fixture
from podcast_rag.evaluation.report import build_evaluation_report
from podcast_rag.generation.context import ContextBudget, select_full_context
from podcast_rag.indexing.chunking import chunk_transcript


def make_budget() -> ContextBudget:
    return ContextBudget(
        max_context_chars=120_000,
        max_output_tokens=16_000,
        timeout_seconds=300,
        max_attempts=1,
    )


def test_evaluation_report_covers_all_facts_within_budget() -> None:
    fixture = build_evaluation_fixture(12)
    chunks = chunk_transcript(fixture.episode, fixture.document)
    selection = select_full_context(
        chunks,
        fixed_prompt_characters=6_882,
        max_context_chars=120_000,
    )

    report = build_evaluation_report(
        fixture=fixture,
        chunks=chunks,
        baseline=[],
        selection=selection,
        budget=make_budget(),
        model="mistral-5-flash",
        input_cost_per_million_usd=0.21,
        output_cost_per_million_usd=0.60,
    )

    assert report.within_budget is True
    assert report.baseline_retrieved_chunk_count == 0
    assert report.baseline_coverage_pct == 0
    assert report.retrieved_chunk_count == len(chunks)
    assert report.retrieval_coverage_pct == 100
    assert set(report.covered_fact_ids) == set(report.expected_fact_ids)
    assert report.missing_fact_ids == []
    assert report.estimated_input_tokens == (selection.total_prompt_characters + 3) // 4
    assert report.estimated_input_cost_usd == pytest.approx(
        report.estimated_input_tokens * 0.21 / 1_000_000
    )
    assert report.estimated_max_output_cost_usd == pytest.approx(0.0096)
    assert report.estimated_max_total_cost_usd == pytest.approx(
        report.estimated_input_cost_usd + 0.0096
    )
    assert report.actual_usage is None
    assert report.validation_status == "not_run"
    assert report.quality_scores is None


def test_evaluation_report_marks_overflow_and_missing_facts() -> None:
    fixture = build_evaluation_fixture(12)
    chunks = chunk_transcript(fixture.episode, fixture.document)
    selection = select_full_context(
        chunks,
        fixed_prompt_characters=6_882,
        max_context_chars=1,
    )
    budget = make_budget().model_copy(update={"max_context_chars": 1})

    report = build_evaluation_report(
        fixture=fixture,
        chunks=chunks,
        baseline=[],
        selection=selection,
        budget=budget,
        model="mistral-5-flash",
        input_cost_per_million_usd=0.21,
        output_cost_per_million_usd=0.60,
    )

    assert report.within_budget is False
    assert report.retrieved_chunk_count == 0
    assert report.retrieval_coverage_pct == 0
    assert set(report.missing_fact_ids) == set(report.expected_fact_ids)
    assert report.covered_fact_ids == []
