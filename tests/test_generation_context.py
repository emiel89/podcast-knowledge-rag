import pytest

from podcast_rag.generation.context import (
    ContextBudget,
    format_chunk_context,
    select_full_context,
)
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.smoke import build_smoke_fixture


def test_context_budget_validates_limits() -> None:
    with pytest.raises(ValueError):
        ContextBudget(
            max_context_chars=0,
            max_output_tokens=16_000,
            timeout_seconds=300,
            max_attempts=1,
        )
    with pytest.raises(ValueError):
        ContextBudget(
            max_context_chars=120_000,
            max_output_tokens=0,
            timeout_seconds=300,
            max_attempts=1,
        )
    with pytest.raises(ValueError):
        ContextBudget(
            max_context_chars=120_000,
            max_output_tokens=16_000,
            timeout_seconds=0,
            max_attempts=1,
        )
    with pytest.raises(ValueError):
        ContextBudget(
            max_context_chars=120_000,
            max_output_tokens=16_000,
            timeout_seconds=300,
            max_attempts=0,
        )


def test_full_context_includes_every_chunk_in_source_order() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = list(reversed(chunk_transcript(episode, document)))
    fixed_prompt_characters = 6_882

    selection = select_full_context(
        chunks,
        fixed_prompt_characters=fixed_prompt_characters,
        max_context_chars=100_000,
    )

    assert selection.within_budget is True
    assert [chunk.ordinal for chunk in selection.chunks] == list(range(len(chunks)))
    assert selection.missing_chunk_ids == []
    assert selection.context_characters == len(format_chunk_context(chunks))
    assert selection.fixed_prompt_characters == fixed_prompt_characters
    assert selection.total_prompt_characters == (
        fixed_prompt_characters + selection.context_characters
    )


def test_full_context_overflow_returns_no_chunks_and_all_missing() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)

    selection = select_full_context(
        chunks,
        fixed_prompt_characters=6_882,
        max_context_chars=1,
    )

    assert selection.within_budget is False
    assert selection.chunks == []
    assert selection.missing_chunk_ids == [chunk.chunk_id for chunk in chunks]
    assert selection.total_prompt_characters > 1


def test_full_context_rejects_mixed_transcript_versions() -> None:
    episode, document = build_smoke_fixture(4)
    chunks = chunk_transcript(episode, document)
    other = chunks[0].model_copy(update={"transcript_sha256": "b" * 64})

    with pytest.raises(ValueError, match="same episode and transcript"):
        select_full_context(
            [chunks[0], other],
            fixed_prompt_characters=0,
            max_context_chars=100_000,
        )
