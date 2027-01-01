import re

from podcast_rag.contracts import (
    INLINE_CITATION_PATTERN,
    Chunk,
    Citation,
    EpisodeStudyGuide,
    RetrievedChunk,
)
from podcast_rag.errors import PodcastRagError
from podcast_rag.evaluation.contracts import (
    EvaluationFixture,
    EvaluationReport,
    GeneratedGuideMetrics,
    GeneratedRegionCoverage,
    Region,
)
from podcast_rag.generation.grounding import (
    cited_items,
    normalized_space,
    validate_final_generation_contract,
    validate_guide_grounding,
)

REGION_ORDER: tuple[Region, ...] = ("begin", "middle", "end")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
CitedItem = tuple[str, str, list[Citation]]


def _tokens(text: str) -> set[str]:
    without_citations = INLINE_CITATION_PATTERN.sub("", text)
    return set(TOKEN_PATTERN.findall(without_citations.casefold()))


def _concept_quote_overlap(guide: EpisodeStudyGuide) -> float:
    overlaps: list[float] = []
    for concept in guide.summary.concepts:
        explanation_tokens = _tokens(concept.explanation.text)
        quote_tokens: set[str] = set()
        for citation in concept.explanation.citations:
            quote_tokens.update(_tokens(citation.quote))
        overlap = (
            len(explanation_tokens & quote_tokens) / len(explanation_tokens)
            if explanation_tokens
            else 0.0
        )
        overlaps.append(overlap)
    return sum(overlaps) / len(overlaps) if overlaps else 0.0


def _fact_coverage(
    fixture: EvaluationFixture,
    chunks: list[Chunk],
    items: list[CitedItem],
) -> tuple[list[str], list[str], list[GeneratedRegionCoverage]]:
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    covered: set[str] = set()
    for fact in fixture.facts:
        normalized_fact = normalized_space(fact.text).removesuffix(".")
        for _, text, citations in items:
            if normalized_fact not in normalized_space(text):
                continue
            if any(
                citation.chunk_id in chunk_by_id
                and normalized_fact in normalized_space(chunk_by_id[citation.chunk_id].text)
                for citation in citations
            ):
                covered.add(fact.fact_id)
                break

    covered_ids = [fact.fact_id for fact in fixture.facts if fact.fact_id in covered]
    missing_ids = [fact.fact_id for fact in fixture.facts if fact.fact_id not in covered]
    regions: list[GeneratedRegionCoverage] = []
    for region in REGION_ORDER:
        region_facts = [fact for fact in fixture.facts if fact.region == region]
        expected = [fact.fact_id for fact in region_facts]
        region_covered = [fact_id for fact_id in expected if fact_id in covered]
        region_missing = [fact_id for fact_id in expected if fact_id not in covered]
        coverage_pct = 100 * len(region_covered) / len(expected) if expected else 0.0
        regions.append(
            GeneratedRegionCoverage(
                region=region,
                expected_fact_ids=expected,
                covered_fact_ids=region_covered,
                missing_fact_ids=region_missing,
                coverage_pct=coverage_pct,
            )
        )
    return covered_ids, missing_ids, regions


def _bounded_error(error: Exception) -> str:
    return " ".join(str(error).split())[:500]


def evaluate_generated_guide(
    report: EvaluationReport,
    *,
    fixture: EvaluationFixture,
    chunks: list[Chunk],
    guide: EpisodeStudyGuide,
) -> EvaluationReport:
    items = list(cited_items(guide))
    covered_ids, missing_ids, regions = _fact_coverage(fixture, chunks, items)
    actual_abstentions = {item.topic for item in guide.abstentions}
    covered_abstentions = [
        topic for topic in fixture.abstention_topics if topic in actual_abstentions
    ]
    missing_abstentions = [
        topic for topic in fixture.abstention_topics if topic not in actual_abstentions
    ]
    cited_chunk_ids = {citation.chunk_id for _, _, citations in items for citation in citations}
    metrics = GeneratedGuideMetrics(
        multiple_choice_quiz_items=sum(
            item.kind == "multiple_choice" for item in guide.active_recall.quiz_items
        ),
        short_answer_quiz_items=sum(
            item.kind == "short_answer" for item in guide.active_recall.quiz_items
        ),
        qa_flashcards=sum(item.card_type == "qa" for item in guide.active_recall.flashcards),
        cloze_flashcards=sum(item.card_type == "cloze" for item in guide.active_recall.flashcards),
        total_citation_references=sum(len(citations) for _, _, citations in items),
        unique_cited_chunks=len(cited_chunk_ids),
        mean_concept_quote_token_overlap=_concept_quote_overlap(guide),
    )

    errors: list[str] = []
    try:
        validate_guide_grounding(
            guide,
            retrieved=[
                RetrievedChunk(
                    chunk=chunk,
                    vector_score=0.0,
                    bm25_score=0.0,
                    hybrid_score=0.0,
                )
                for chunk in chunks
            ],
            episode=fixture.episode,
            transcript_sha256=fixture.document.sha256,
        )
    except (PodcastRagError, ValueError) as exc:
        errors.append(_bounded_error(exc))
    try:
        validate_final_generation_contract(
            guide,
            expected_abstention_topics=fixture.abstention_topics,
        )
    except (PodcastRagError, ValueError) as exc:
        errors.append(_bounded_error(exc))
    if missing_abstentions and not any(
        "Missing expected abstention topics" in error for error in errors
    ):
        errors.append(
            _bounded_error(
                ValueError("Missing expected abstention topics: " + ", ".join(missing_abstentions))
            )
        )
    if missing_ids:
        errors.append(
            _bounded_error(
                ValueError("Generated guide missing expected facts: " + ", ".join(missing_ids))
            )
        )

    failed = bool(errors or missing_ids or missing_abstentions)
    return report.model_copy(
        update={
            "validation_status": "failed" if failed else "passed",
            "generated_covered_fact_ids": covered_ids,
            "generated_missing_fact_ids": missing_ids,
            "generated_regions": regions,
            "generated_metrics": metrics,
            "covered_abstention_topics": covered_abstentions,
            "missing_abstention_topics": missing_abstentions,
            "validation_errors": errors[:20],
        }
    )
