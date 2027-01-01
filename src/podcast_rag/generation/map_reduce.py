from collections.abc import Callable
from typing import Any, Literal

from pydantic import Field, HttpUrl

from podcast_rag.contracts import (
    Abstention,
    ActiveRecall,
    Chunk,
    CitedText,
    Concept,
    CoreSummary,
    EpisodeRef,
    EpisodeStudyGuide,
    Flashcard,
    HostFraming,
    HostUniqueFraming,
    QuizItem,
    RetrievedChunk,
    StrictModel,
)
from podcast_rag.errors import GenerationError, MapReduceBudgetError
from podcast_rag.generation.context import format_chunk_context
from podcast_rag.generation.grounding import (
    cited_items,
    validate_final_generation_contract,
    validate_guide_grounding,
)

FailureReason = Literal[
    "CONTEXT_BUDGET_EXCEEDED",
    "MAP_REDUCE_CALL_BUDGET_EXCEEDED",
    "MAP_REDUCE_COST_BUDGET_EXCEEDED",
]


class MapReduceBudget(StrictModel):
    max_context_chars: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    max_calls: int = Field(ge=1)
    timeout_seconds: float = Field(gt=0)
    max_attempts: int = Field(ge=1)
    input_cost_per_million_usd: float = Field(ge=0)
    output_cost_per_million_usd: float = Field(ge=0)
    max_total_cost_usd: float = Field(gt=0)


class BatchManifest(StrictModel):
    batch_id: str = Field(min_length=1)
    episode_guid: str = Field(min_length=1)
    feed_url: HttpUrl
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    chunk_ids: list[str] = Field(min_length=1)
    first_ordinal: int = Field(ge=0)
    last_ordinal: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    context_characters: int = Field(ge=0)
    fixed_prompt_characters: int = Field(ge=0)
    total_prompt_characters: int = Field(ge=0)


class MapReducePlan(StrictModel):
    episode_guid: str = Field(min_length=1)
    feed_url: HttpUrl
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    budget: MapReduceBudget
    batches: list[BatchManifest]
    total_chunks: int = Field(ge=1)
    assigned_chunk_ids: list[str]
    total_prompt_characters: int = Field(ge=0)
    estimated_input_tokens: int = Field(ge=0)
    estimated_max_output_tokens: int = Field(ge=0)
    estimated_input_cost_usd: float = Field(ge=0)
    estimated_max_output_cost_usd: float = Field(ge=0)
    estimated_max_total_cost_usd: float = Field(ge=0)
    within_budget: bool
    missing_chunk_ids: list[str]
    failure_reason: FailureReason | None = None


class BatchUsage(StrictModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class BatchResult(StrictModel):
    manifest: BatchManifest
    guide: EpisodeStudyGuide
    usage: BatchUsage | None = None


class MapReduceQualityScores(StrictModel):
    summary_coherence: int = Field(ge=0, le=5)
    concept_explanations: int = Field(ge=0, le=5)
    host_framing: int = Field(ge=0, le=5)
    active_recall: int = Field(ge=0, le=5)


class MapReduceReport(StrictModel):
    plan: MapReducePlan
    results: list[BatchResult]
    validation_status: Literal["not_run", "passed", "failed"] = "not_run"
    covered_fact_ids: list[str]
    missing_fact_ids: list[str]
    actual_usage: BatchUsage | None = None
    actual_total_cost_usd: float | None = Field(default=None, ge=0)
    quality_scores: MapReduceQualityScores | None = None


def _ordered_chunks(chunks: list[Chunk]) -> list[Chunk]:
    if not chunks:
        raise ValueError("Cannot plan an empty chunk list")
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
    return ordered


def _make_manifest(
    batch_number: int,
    chunks: list[Chunk],
    context_characters: int,
    fixed_prompt_characters: int,
) -> BatchManifest:
    first = chunks[0]
    return BatchManifest(
        batch_id=f"batch-{batch_number:04d}",
        episode_guid=first.episode_guid,
        feed_url=first.feed_url,
        transcript_sha256=first.transcript_sha256,
        chunk_ids=[chunk.chunk_id for chunk in chunks],
        first_ordinal=first.ordinal,
        last_ordinal=chunks[-1].ordinal,
        start_ms=first.start_ms,
        end_ms=max(chunk.end_ms for chunk in chunks),
        context_characters=context_characters,
        fixed_prompt_characters=fixed_prompt_characters,
        total_prompt_characters=fixed_prompt_characters + context_characters,
    )


def plan_map_reduce(
    chunks: list[Chunk],
    *,
    fixed_prompt_characters: int,
    budget: MapReduceBudget,
) -> MapReducePlan:
    if fixed_prompt_characters < 0:
        raise ValueError("fixed_prompt_characters must be nonnegative")
    ordered = _ordered_chunks(chunks)
    batches: list[BatchManifest] = []
    current_chunks: list[Chunk] = []
    current_context_characters = 0
    missing_chunk_ids: list[str] = []
    failure_reason: FailureReason | None = None

    for index, chunk in enumerate(ordered):
        part = format_chunk_context([chunk])
        additional_characters = len(part) + (2 if current_chunks else 0)
        if (
            current_chunks
            and fixed_prompt_characters + current_context_characters + additional_characters
            > budget.max_context_chars
        ):
            batches.append(
                _make_manifest(
                    len(batches) + 1,
                    current_chunks,
                    current_context_characters,
                    fixed_prompt_characters,
                )
            )
            current_chunks = []
            current_context_characters = 0
            additional_characters = len(part)

        if fixed_prompt_characters + len(part) > budget.max_context_chars:
            failure_reason = "CONTEXT_BUDGET_EXCEEDED"
            missing_chunk_ids = [item.chunk_id for item in ordered[index:]]
            break

        current_chunks.append(chunk)
        current_context_characters += additional_characters

    if failure_reason is None and current_chunks:
        batches.append(
            _make_manifest(
                len(batches) + 1,
                current_chunks,
                current_context_characters,
                fixed_prompt_characters,
            )
        )

    assigned_chunk_ids = [chunk_id for batch in batches for chunk_id in batch.chunk_ids]
    total_prompt_characters = sum(batch.total_prompt_characters for batch in batches)
    estimated_input_tokens = (total_prompt_characters + 3) // 4
    estimated_max_output_tokens = len(batches) * budget.max_output_tokens
    estimated_input_cost = estimated_input_tokens * budget.input_cost_per_million_usd / 1_000_000
    estimated_output_cost = (
        estimated_max_output_tokens * budget.output_cost_per_million_usd / 1_000_000
    )
    estimated_total_cost = estimated_input_cost + estimated_output_cost

    if failure_reason is None and len(batches) > budget.max_calls:
        failure_reason = "MAP_REDUCE_CALL_BUDGET_EXCEEDED"
    if failure_reason is None and estimated_total_cost > budget.max_total_cost_usd:
        failure_reason = "MAP_REDUCE_COST_BUDGET_EXCEEDED"

    first = ordered[0]
    return MapReducePlan(
        episode_guid=first.episode_guid,
        feed_url=first.feed_url,
        transcript_sha256=first.transcript_sha256,
        budget=budget,
        batches=batches,
        total_chunks=len(ordered),
        assigned_chunk_ids=assigned_chunk_ids,
        total_prompt_characters=total_prompt_characters,
        estimated_input_tokens=estimated_input_tokens,
        estimated_max_output_tokens=estimated_max_output_tokens,
        estimated_input_cost_usd=estimated_input_cost,
        estimated_max_output_cost_usd=estimated_output_cost,
        estimated_max_total_cost_usd=estimated_total_cost,
        within_budget=failure_reason is None,
        missing_chunk_ids=missing_chunk_ids,
        failure_reason=failure_reason,
    )


def require_map_reduce_plan(plan: MapReducePlan) -> None:
    if plan.within_budget:
        return
    reason = plan.failure_reason or "MAP_REDUCE_BUDGET_EXCEEDED"
    raise MapReduceBudgetError(f"{reason}: map-reduce plan is not executable")


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def _citation_key(citations: list[Any]) -> tuple[Any, ...]:
    return tuple(
        sorted(
            (
                citation.chunk_id,
                citation.start_ms,
                citation.end_ms,
                _normalized(citation.quote),
            )
            for citation in citations
        )
    )


def _deduplicate[T](
    items: list[T],
    key: Callable[[T], tuple[Any, ...]],
) -> list[T]:
    seen: set[tuple[Any, ...]] = set()
    result: list[T] = []
    for item in items:
        item_key = key(item)
        if item_key not in seen:
            seen.add(item_key)
            result.append(item)
    return result


def _major_point_key(item: CitedText) -> tuple[Any, ...]:
    return _normalized(item.text), _citation_key(item.citations)


def _concept_key(item: Concept) -> tuple[Any, ...]:
    return (
        _normalized(item.name),
        _normalized(item.explanation.text),
        _citation_key(item.explanation.citations),
    )


def _host_frame_key(item: HostFraming) -> tuple[Any, ...]:
    return (
        _normalized(item.host),
        item.kind,
        _normalized(item.framing.text),
        _citation_key(item.framing.citations),
    )


def _flashcard_key(item: Flashcard) -> tuple[Any, ...]:
    return (
        item.card_type,
        _normalized(item.front),
        _normalized(item.back),
        _citation_key(item.citations),
    )


def _quiz_key(item: QuizItem) -> tuple[Any, ...]:
    return (
        item.kind,
        _normalized(item.question),
        tuple(item.options or []),
        item.correct_option,
        _normalized(item.answer_key),
        _citation_key(item.citations),
    )


def _abstention_key(item: Abstention) -> tuple[Any, ...]:
    return item.marker, _normalized(item.topic), _normalized(item.reason)


def _validate_batch_result(
    result: BatchResult,
    episode: EpisodeRef,
    transcript_sha256: str,
) -> None:
    manifest = result.manifest
    guide = result.guide
    if (
        manifest.episode_guid != episode.guid
        or str(manifest.feed_url) != str(episode.feed_url)
        or manifest.transcript_sha256 != transcript_sha256
    ):
        raise GenerationError("Batch manifest does not match the current transcript")
    if (
        guide.episode_guid != episode.guid
        or str(guide.feed_url) != str(episode.feed_url)
        or guide.episode_title != episode.title
        or guide.transcript_sha256 != transcript_sha256
    ):
        raise GenerationError("Batch guide metadata does not match the current transcript")
    for _, _, citations in cited_items(guide):
        for citation in citations:
            if citation.chunk_id not in manifest.chunk_ids:
                raise GenerationError(
                    f"Citation {citation.chunk_id} outside batch {manifest.batch_id}"
                )


def merge_batch_guides(
    *,
    episode: EpisodeRef,
    transcript_sha256: str,
    results: list[BatchResult],
) -> EpisodeStudyGuide:
    if not results:
        raise GenerationError("Cannot merge an empty batch result list")
    ordered = sorted(
        results,
        key=lambda result: (result.manifest.first_ordinal, result.manifest.batch_id),
    )
    for result in ordered:
        _validate_batch_result(result, episode, transcript_sha256)

    major_points = _deduplicate(
        [item for result in ordered for item in result.guide.summary.major_points],
        _major_point_key,
    )
    concepts = _deduplicate(
        [item for result in ordered for item in result.guide.summary.concepts],
        _concept_key,
    )
    host_entries = _deduplicate(
        [item for result in ordered for item in result.guide.host_framing.entries],
        _host_frame_key,
    )
    flashcards = _deduplicate(
        [item for result in ordered for item in result.guide.active_recall.flashcards],
        _flashcard_key,
    )
    quiz_items = _deduplicate(
        [item for result in ordered for item in result.guide.active_recall.quiz_items],
        _quiz_key,
    )
    abstentions = _deduplicate(
        [item for result in ordered for item in result.guide.abstentions],
        _abstention_key,
    )
    if not any((major_points, concepts, host_entries, flashcards, quiz_items)):
        if not abstentions:
            raise GenerationError("Merged study guide is empty")

    return EpisodeStudyGuide(
        schema_version=1,
        episode_guid=episode.guid,
        feed_url=episode.feed_url,
        episode_title=episode.title,
        transcript_sha256=transcript_sha256,
        summary=CoreSummary(
            episode_guid=episode.guid,
            major_points=major_points,
            concepts=concepts,
        ),
        host_framing=HostUniqueFraming(
            episode_guid=episode.guid,
            entries=host_entries,
        ),
        active_recall=ActiveRecall(
            episode_guid=episode.guid,
            flashcards=flashcards,
            quiz_items=quiz_items,
        ),
        abstentions=abstentions,
    )


def validate_merged_guide(
    guide: EpisodeStudyGuide,
    *,
    episode: EpisodeRef,
    transcript_sha256: str,
    chunks: list[Chunk],
) -> EpisodeStudyGuide:
    retrieved = [
        RetrievedChunk(
            chunk=chunk,
            vector_score=0,
            bm25_score=0,
            hybrid_score=0,
        )
        for chunk in chunks
    ]
    validated = validate_guide_grounding(
        guide,
        retrieved=retrieved,
        episode=episode,
        transcript_sha256=transcript_sha256,
    )
    return validate_final_generation_contract(validated)
