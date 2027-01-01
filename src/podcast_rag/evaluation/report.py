from podcast_rag.contracts import Chunk, RetrievedChunk
from podcast_rag.evaluation.contracts import (
    EvaluationFixture,
    EvaluationReport,
    ExpectedFact,
    Region,
    RegionCoverage,
)
from podcast_rag.generation.context import ContextBudget, ContextSelection

REGIONS: tuple[Region, ...] = ("begin", "middle", "end")


def region_for_ordinal(ordinal: int, chunk_count: int) -> Region:
    if chunk_count <= 0:
        raise ValueError("chunk_count must be positive")
    if not 0 <= ordinal < chunk_count:
        raise ValueError("ordinal must identify an existing chunk")
    return REGIONS[min(2, ordinal * 3 // chunk_count)]


def _percentage(part: int, total: int) -> float:
    return 100 * part / total if total else 0.0


def _covered_fact_ids(facts: list[ExpectedFact], chunks: list[Chunk]) -> list[str]:
    return [fact.fact_id for fact in facts if any(fact.text in chunk.text for chunk in chunks)]


def _fact_region(fact: ExpectedFact, chunks: list[Chunk]) -> Region:
    for chunk in chunks:
        if fact.text in chunk.text:
            return region_for_ordinal(chunk.ordinal, len(chunks))
    raise ValueError(f"Expected fact is missing from chunks: {fact.fact_id}")


def build_evaluation_report(
    *,
    fixture: EvaluationFixture,
    chunks: list[Chunk],
    baseline: list[RetrievedChunk],
    selection: ContextSelection,
    budget: ContextBudget,
    model: str,
    input_cost_per_million_usd: float,
    output_cost_per_million_usd: float,
) -> EvaluationReport:
    if input_cost_per_million_usd < 0 or output_cost_per_million_usd < 0:
        raise ValueError("Cost rates must be nonnegative")

    baseline_chunks = [item.chunk for item in baseline]
    full_context_chunks = selection.chunks
    expected_fact_ids = [fact.fact_id for fact in fixture.facts]
    full_context_covered = _covered_fact_ids(fixture.facts, full_context_chunks)
    covered_set = set(full_context_covered)
    missing = [fact.fact_id for fact in fixture.facts if fact.fact_id not in covered_set]

    regions: list[RegionCoverage] = []
    for region in REGIONS:
        region_chunks = [
            chunk for chunk in chunks if region_for_ordinal(chunk.ordinal, len(chunks)) == region
        ]
        region_baseline = [
            chunk
            for chunk in baseline_chunks
            if region_for_ordinal(chunk.ordinal, len(chunks)) == region
        ]
        region_full_context = [
            chunk
            for chunk in full_context_chunks
            if region_for_ordinal(chunk.ordinal, len(chunks)) == region
        ]
        region_facts = [fact for fact in fixture.facts if _fact_region(fact, chunks) == region]
        region_expected = [fact.fact_id for fact in region_facts]
        region_baseline_covered = _covered_fact_ids(region_facts, region_baseline)
        region_full_covered = _covered_fact_ids(region_facts, region_full_context)
        region_covered_set = set(region_full_covered)
        regions.append(
            RegionCoverage(
                region=region,
                total_chunks=len(region_chunks),
                baseline_chunks=len(region_baseline),
                full_context_chunks=len(region_full_context),
                baseline_coverage_pct=_percentage(len(region_baseline), len(region_chunks)),
                full_context_coverage_pct=_percentage(len(region_full_context), len(region_chunks)),
                expected_fact_ids=region_expected,
                baseline_covered_fact_ids=region_baseline_covered,
                full_context_covered_fact_ids=region_full_covered,
                missing_fact_ids=[
                    fact_id for fact_id in region_expected if fact_id not in region_covered_set
                ],
            )
        )

    estimated_input_tokens = (selection.total_prompt_characters + 3) // 4
    estimated_input_cost = estimated_input_tokens * input_cost_per_million_usd / 1_000_000
    estimated_output_cost = budget.max_output_tokens * output_cost_per_million_usd / 1_000_000
    return EvaluationReport(
        episode_guid=fixture.episode.guid,
        transcript_sha256=fixture.document.sha256,
        model=model,
        segment_count=len(fixture.document.segments),
        chunk_count=len(chunks),
        transcript_characters=sum(len(segment.text) for segment in fixture.document.segments),
        context_characters=selection.context_characters,
        fixed_prompt_characters=selection.fixed_prompt_characters,
        total_prompt_characters=selection.total_prompt_characters,
        budget=budget,
        within_budget=selection.within_budget,
        baseline_retrieved_chunk_count=len(baseline_chunks),
        baseline_coverage_pct=_percentage(len(baseline_chunks), len(chunks)),
        retrieved_chunk_count=len(full_context_chunks),
        retrieval_coverage_pct=_percentage(len(full_context_chunks), len(chunks)),
        regions=regions,
        expected_fact_ids=expected_fact_ids,
        covered_fact_ids=full_context_covered,
        missing_fact_ids=missing,
        abstention_topics=fixture.abstention_topics,
        estimated_input_tokens=estimated_input_tokens,
        input_cost_per_million_usd=input_cost_per_million_usd,
        output_cost_per_million_usd=output_cost_per_million_usd,
        estimated_input_cost_usd=estimated_input_cost,
        estimated_max_output_cost_usd=estimated_output_cost,
        estimated_max_total_cost_usd=estimated_input_cost + estimated_output_cost,
    )
