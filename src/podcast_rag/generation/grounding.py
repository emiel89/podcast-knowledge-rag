from collections.abc import Iterator

from podcast_rag.contracts import (
    Citation,
    EpisodeRef,
    EpisodeStudyGuide,
    RetrievedChunk,
    validate_inline_citations,
)
from podcast_rag.errors import GroundingError

MIN_QUIZ_ITEMS_PER_KIND = 3


def normalized_space(text: str) -> str:
    return " ".join(text.split())


def cited_items(
    guide: EpisodeStudyGuide,
) -> Iterator[tuple[str, str, list[Citation]]]:
    for index, major_point in enumerate(guide.summary.major_points):
        yield f"summary major point {index}", major_point.text, major_point.citations
    for index, concept in enumerate(guide.summary.concepts):
        yield (
            f"concept {index}",
            concept.explanation.text,
            concept.explanation.citations,
        )
    for index, entry in enumerate(guide.host_framing.entries):
        yield (
            f"host framing {index}",
            entry.framing.text,
            entry.framing.citations,
        )
    for index, card in enumerate(guide.active_recall.flashcards):
        yield f"flashcard {index}", card.back, card.citations
    for index, quiz_item in enumerate(guide.active_recall.quiz_items):
        yield f"quiz item {index}", quiz_item.answer_key, quiz_item.citations


def validate_final_generation_contract(
    guide: EpisodeStudyGuide,
    *,
    expected_abstention_topics: list[str] | None = None,
) -> EpisodeStudyGuide:
    has_content = any(
        (
            guide.summary.major_points,
            guide.summary.concepts,
            guide.host_framing.entries,
            guide.active_recall.flashcards,
            guide.active_recall.quiz_items,
        )
    )
    if has_content or not guide.abstentions:
        multiple_choice = sum(
            item.kind == "multiple_choice" for item in guide.active_recall.quiz_items
        )
        short_answer = sum(item.kind == "short_answer" for item in guide.active_recall.quiz_items)
        if multiple_choice < MIN_QUIZ_ITEMS_PER_KIND or short_answer < MIN_QUIZ_ITEMS_PER_KIND:
            raise GroundingError(
                "Active recall requires at least 3 multiple_choice and at least 3 "
                f"short_answer quiz items; got {multiple_choice} multiple_choice and "
                f"{short_answer} short_answer"
            )

    actual_topics = {item.topic for item in guide.abstentions}
    missing = [topic for topic in expected_abstention_topics or [] if topic not in actual_topics]
    if missing:
        formatted = ", ".join(topic[:200] for topic in missing[:5])
        raise GroundingError(f"Missing expected abstention topics: {formatted}")
    return guide


def validate_guide_grounding(
    guide: EpisodeStudyGuide,
    *,
    retrieved: list[RetrievedChunk],
    episode: EpisodeRef,
    transcript_sha256: str,
) -> EpisodeStudyGuide:
    if (
        guide.episode_guid != episode.guid
        or str(guide.feed_url) != str(episode.feed_url)
        or guide.episode_title != episode.title
    ):
        raise GroundingError("Study guide episode metadata does not match the source episode")
    if guide.transcript_sha256 != transcript_sha256:
        raise GroundingError("Study guide transcript hash does not match the current transcript")

    context = {}
    for item in retrieved:
        retrieved_chunk = item.chunk
        if retrieved_chunk.episode_guid != episode.guid or str(retrieved_chunk.feed_url) != str(
            episode.feed_url
        ):
            raise GroundingError("Retrieved context belongs to a different episode")
        if retrieved_chunk.transcript_sha256 != transcript_sha256:
            raise GroundingError("Retrieved context has a different transcript hash")
        if retrieved_chunk.chunk_id in context:
            raise GroundingError(f"Duplicate retrieved chunk ID: {retrieved_chunk.chunk_id}")
        context[retrieved_chunk.chunk_id] = retrieved_chunk

    has_content = any(
        (
            guide.summary.major_points,
            guide.summary.concepts,
            guide.host_framing.entries,
            guide.active_recall.flashcards,
            guide.active_recall.quiz_items,
        )
    )
    if not has_content and not guide.abstentions:
        raise GroundingError("Study guide is empty and contains no abstention")

    normalized_context: dict[str, str] = {}
    for location, text, citations in cited_items(guide):
        if "[NOT IN TRANSCRIPT]" in text:
            raise GroundingError(f"{location} uses the abstention marker inside a claim")
        try:
            validate_inline_citations(text, citations)
        except ValueError as exc:
            raise GroundingError(f"{location} has invalid inline citations: {exc}") from exc
        for citation in citations:
            source_chunk = context.get(citation.chunk_id)
            if source_chunk is None:
                raise GroundingError(
                    f"{location} cites chunk {citation.chunk_id} outside the retrieved context"
                )
            if citation.start_ms < source_chunk.start_ms or citation.end_ms > source_chunk.end_ms:
                raise GroundingError(
                    f"{location} citation timestamp is outside chunk {source_chunk.chunk_id}"
                )
            chunk_text = normalized_context.get(citation.chunk_id)
            if chunk_text is None:
                chunk_text = normalized_space(source_chunk.text)
                normalized_context[citation.chunk_id] = chunk_text
            if normalized_space(citation.quote) not in chunk_text:
                raise GroundingError(
                    f"{location} citation quote is not present in chunk {source_chunk.chunk_id}"
                )

    for entry in guide.host_framing.entries:
        for citation in entry.framing.citations:
            source_chunk = context.get(citation.chunk_id)
            if (
                source_chunk is not None
                and entry.host not in source_chunk.text
                and entry.host not in source_chunk.speakers
            ):
                raise GroundingError(
                    f"Host framing names {entry.host}, who is absent from chunk "
                    f"{source_chunk.chunk_id}"
                )
    return guide
