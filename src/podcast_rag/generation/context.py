from collections.abc import Callable

from pydantic import Field

from podcast_rag.contracts import Chunk, StrictModel, format_timestamp


class ContextBudget(StrictModel):
    max_context_chars: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    max_attempts: int = Field(ge=1)


class ContextSelection(StrictModel):
    chunks: list[Chunk]
    context_characters: int = Field(ge=0)
    fixed_prompt_characters: int = Field(ge=0)
    total_prompt_characters: int = Field(ge=0)
    within_budget: bool
    missing_chunk_ids: list[str]


def format_chunk_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        "\n".join(
            (
                f"CHUNK ID: {chunk.chunk_id}",
                f"TIMESTAMP: {format_timestamp(chunk.start_ms)}--{format_timestamp(chunk.end_ms)}",
                f"SPEAKERS: {', '.join(chunk.speakers) or 'unspecified'}",
                "TRANSCRIPT:",
                chunk.text,
            )
        )
        for chunk in chunks
    )


def select_full_context(
    chunks: list[Chunk],
    *,
    fixed_prompt_characters: int,
    max_context_chars: int,
    context_formatter: Callable[[list[Chunk]], str] = format_chunk_context,
) -> ContextSelection:
    if fixed_prompt_characters < 0:
        raise ValueError("fixed_prompt_characters must be nonnegative")
    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be positive")
    if not chunks:
        raise ValueError("Cannot select an empty chunk list")

    ordered = sorted(chunks, key=lambda chunk: chunk.ordinal)
    identities = {
        (chunk.episode_guid, str(chunk.feed_url), chunk.transcript_sha256) for chunk in ordered
    }
    if len(identities) != 1:
        raise ValueError("All chunks must belong to the same episode and transcript")
    if len({chunk.ordinal for chunk in ordered}) != len(ordered):
        raise ValueError("Chunk ordinals must be unique")
    if len({chunk.chunk_id for chunk in ordered}) != len(ordered):
        raise ValueError("Chunk IDs must be unique")

    context = context_formatter(ordered)
    total_characters = fixed_prompt_characters + len(context)
    within_budget = total_characters <= max_context_chars
    return ContextSelection(
        chunks=ordered if within_budget else [],
        context_characters=len(context),
        fixed_prompt_characters=fixed_prompt_characters,
        total_prompt_characters=total_characters,
        within_budget=within_budget,
        missing_chunk_ids=([] if within_budget else [chunk.chunk_id for chunk in ordered]),
    )
