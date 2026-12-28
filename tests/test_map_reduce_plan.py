import pytest

from podcast_rag.errors import MapReduceBudgetError
from podcast_rag.generation.map_reduce import (
    MapReduceBudget,
    plan_map_reduce,
    require_map_reduce_plan,
)
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.smoke import build_smoke_fixture


def make_budget(**overrides: object) -> MapReduceBudget:
    values: dict[str, object] = {
        "max_context_chars": 5_000,
        "max_output_tokens": 1_000,
        "max_calls": 10,
        "timeout_seconds": 300,
        "max_attempts": 1,
        "input_cost_per_million_usd": 0.21,
        "output_cost_per_million_usd": 0.60,
        "max_total_cost_usd": 1.0,
    }
    values.update(overrides)
    return MapReduceBudget.model_validate(values)


def test_map_reduce_plan_assigns_every_chunk_once_in_contiguous_batches() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)

    plan = plan_map_reduce(
        chunks,
        fixed_prompt_characters=1_000,
        budget=make_budget(),
    )

    assert plan.within_budget is True
    assert plan.failure_reason is None
    assert len(plan.batches) > 1
    assert plan.assigned_chunk_ids == [chunk.chunk_id for chunk in chunks]
    assert plan.missing_chunk_ids == []
    assert plan.total_chunks == len(chunks)
    assert plan.total_prompt_characters == sum(
        batch.total_prompt_characters for batch in plan.batches
    )
    assert plan.estimated_max_output_tokens == len(plan.batches) * 1_000
    for batch in plan.batches:
        assert batch.chunk_ids
        assert batch.last_ordinal - batch.first_ordinal + 1 == len(batch.chunk_ids)


def test_map_reduce_plan_rejects_single_chunk_overflow() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)

    plan = plan_map_reduce(
        chunks,
        fixed_prompt_characters=1_000,
        budget=make_budget(max_context_chars=1),
    )

    assert plan.within_budget is False
    assert plan.failure_reason == "CONTEXT_BUDGET_EXCEEDED"
    assert plan.assigned_chunk_ids == []
    assert plan.missing_chunk_ids == [chunk.chunk_id for chunk in chunks]
    with pytest.raises(MapReduceBudgetError, match="CONTEXT_BUDGET_EXCEEDED"):
        require_map_reduce_plan(plan)


def test_map_reduce_plan_enforces_call_budget() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)

    plan = plan_map_reduce(
        chunks,
        fixed_prompt_characters=1_000,
        budget=make_budget(max_calls=1),
    )

    assert len(plan.batches) > 1
    assert plan.within_budget is False
    assert plan.failure_reason == "MAP_REDUCE_CALL_BUDGET_EXCEEDED"


def test_map_reduce_plan_enforces_cost_budget() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)

    plan = plan_map_reduce(
        chunks,
        fixed_prompt_characters=1_000,
        budget=make_budget(max_total_cost_usd=0.0000001),
    )

    assert plan.within_budget is False
    assert plan.failure_reason == "MAP_REDUCE_COST_BUDGET_EXCEEDED"
    assert plan.estimated_max_total_cost_usd > 0.0000001
