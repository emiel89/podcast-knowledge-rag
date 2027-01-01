import pytest

from podcast_rag.contracts import (
    INLINE_CITATION_PATTERN,
    Chunk,
    Citation,
    EpisodeRef,
    EpisodeStudyGuide,
)
from podcast_rag.errors import GenerationError, GroundingError
from podcast_rag.generation.context import format_chunk_context
from podcast_rag.generation.map_reduce import (
    BatchManifest,
    BatchResult,
    merge_batch_guides,
    validate_merged_guide,
)
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.smoke import build_smoke_fixture
from tests.grounding_helpers import inline_text, make_final_guide, make_guide


def _retag(text: str, citation: Citation) -> str:
    return inline_text(INLINE_CITATION_PATTERN.sub("", text).strip(), citation)


def make_result(
    chunk: Chunk,
    episode: EpisodeRef,
    batch_id: str,
    *,
    final: bool = False,
) -> BatchResult:
    guide = make_final_guide(chunk, episode) if final else make_guide(chunk, episode)
    guide.host_framing.entries[0].host = chunk.speakers[0]
    for item in guide.summary.major_points:
        citation = item.citations[0]
        citation.start_ms = chunk.start_ms
        citation.end_ms = chunk.end_ms
        citation.quote = chunk.text
        item.text = _retag(item.text, citation)
    for item in guide.summary.concepts:
        citation = item.explanation.citations[0]
        citation.start_ms = chunk.start_ms
        citation.end_ms = chunk.end_ms
        citation.quote = chunk.text
        item.explanation.text = _retag(item.explanation.text, citation)
    for item in guide.host_framing.entries:
        citation = item.framing.citations[0]
        citation.start_ms = chunk.start_ms
        citation.end_ms = chunk.end_ms
        citation.quote = chunk.text
        item.framing.text = _retag(item.framing.text, citation)
    for item in guide.active_recall.flashcards:
        citation = item.citations[0]
        citation.start_ms = chunk.start_ms
        citation.end_ms = chunk.end_ms
        citation.quote = chunk.text
        item.back = _retag(item.back, citation)
    for item in guide.active_recall.quiz_items:
        citation = item.citations[0]
        citation.start_ms = chunk.start_ms
        citation.end_ms = chunk.end_ms
        citation.quote = chunk.text
        item.answer_key = _retag(item.answer_key, citation)
    context_characters = len(format_chunk_context([chunk]))
    manifest = BatchManifest(
        batch_id=batch_id,
        episode_guid=episode.guid,
        feed_url=episode.feed_url,
        transcript_sha256=chunk.transcript_sha256,
        chunk_ids=[chunk.chunk_id],
        first_ordinal=chunk.ordinal,
        last_ordinal=chunk.ordinal,
        start_ms=chunk.start_ms,
        end_ms=chunk.end_ms,
        context_characters=context_characters,
        fixed_prompt_characters=100,
        total_prompt_characters=100 + context_characters,
    )
    return BatchResult(manifest=manifest, guide=guide)


def test_merge_uses_source_order_and_authoritative_metadata() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)[:2]
    results = [make_result(chunk, episode, f"batch-{chunk.ordinal}") for chunk in chunks]

    merged = merge_batch_guides(
        episode=episode,
        transcript_sha256=document.sha256,
        results=list(reversed(results)),
    )

    assert merged.episode_guid == episode.guid
    assert merged.episode_title == episode.title
    assert merged.transcript_sha256 == document.sha256
    assert merged.summary.major_points[0].citations[0].chunk_id == chunks[0].chunk_id
    assert merged.summary.major_points[1].citations[0].chunk_id == chunks[1].chunk_id


def test_merge_deduplicates_exact_items_but_preserves_different_claims() -> None:
    episode, document = build_smoke_fixture(24)
    chunk = chunk_transcript(episode, document)[0]
    result = make_result(chunk, episode, "batch-0")
    different = result.model_copy(deep=True)
    different.manifest.batch_id = "batch-1"
    different.guide.summary.major_points[
        0
    ].text = f"A different claim [{chunk.chunk_id} | 00:00:00]"

    merged = merge_batch_guides(
        episode=episode,
        transcript_sha256=document.sha256,
        results=[result, result.model_copy(deep=True), different],
    )

    assert len(merged.summary.major_points) == 2


def test_merge_rejects_citations_outside_their_batch() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)[:2]
    result = make_result(chunks[0], episode, "batch-0")
    other = make_result(chunks[1], episode, "batch-1")
    result.guide.summary.major_points[0].citations[0].chunk_id = chunks[1].chunk_id

    with pytest.raises(GenerationError, match="outside batch"):
        merge_batch_guides(
            episode=episode,
            transcript_sha256=document.sha256,
            results=[result, other],
        )


def test_merge_preserves_conflicting_host_positions() -> None:
    episode, document = build_smoke_fixture(24)
    chunk = chunk_transcript(episode, document)[0]
    alice = make_result(chunk, episode, "batch-alice")
    bob = alice.model_copy(deep=True)
    bob.manifest.batch_id = "batch-bob"
    bob.guide.host_framing.entries[0].host = "Bob"
    bob.guide.host_framing.entries[
        0
    ].framing.text = f"Bob states a contrasting view [{chunk.chunk_id} | 00:00:00]"

    merged = merge_batch_guides(
        episode=episode,
        transcript_sha256=document.sha256,
        results=[alice, bob],
    )

    assert len(merged.host_framing.entries) == 2
    assert {entry.host for entry in merged.host_framing.entries} == {"Alice", "Bob"}


def test_merge_rejects_stale_transcript_hash() -> None:
    episode, document = build_smoke_fixture(24)
    chunk = chunk_transcript(episode, document)[0]
    result = make_result(chunk, episode, "batch-0")

    with pytest.raises(GenerationError, match="current transcript"):
        merge_batch_guides(
            episode=episode,
            transcript_sha256="b" * 64,
            results=[result],
        )


def test_union_validation_accepts_citations_across_batches() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)[:2]
    results = [
        make_result(chunk, episode, f"batch-{chunk.ordinal}", final=True) for chunk in chunks
    ]
    merged = merge_batch_guides(
        episode=episode,
        transcript_sha256=document.sha256,
        results=results,
    )

    validated = validate_merged_guide(
        merged,
        episode=episode,
        transcript_sha256=document.sha256,
        chunks=chunks,
    )
    assert isinstance(validated, EpisodeStudyGuide)
    with pytest.raises(GroundingError):
        validate_merged_guide(
            merged,
            episode=episode,
            transcript_sha256=document.sha256,
            chunks=chunks[:1],
        )


def test_union_validation_enforces_final_quiz_mix() -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)[:2]
    results = [make_result(chunk, episode, f"batch-{chunk.ordinal}") for chunk in chunks]
    merged = merge_batch_guides(
        episode=episode,
        transcript_sha256=document.sha256,
        results=results,
    )

    with pytest.raises(GroundingError, match="at least 3"):
        validate_merged_guide(
            merged,
            episode=episode,
            transcript_sha256=document.sha256,
            chunks=chunks,
        )
