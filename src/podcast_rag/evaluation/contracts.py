from typing import Literal

from pydantic import Field

from podcast_rag.contracts import EpisodeRef, StrictModel, TranscriptDocument
from podcast_rag.generation.context import ContextBudget

Region = Literal["begin", "middle", "end"]


class ExpectedFact(StrictModel):
    fact_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    region: Region
    kind: Literal["fact", "host_frame", "conflict"] = "fact"
    critical: bool = True


class EvaluationFixture(StrictModel):
    episode: EpisodeRef
    document: TranscriptDocument
    facts: list[ExpectedFact] = Field(min_length=1)
    abstention_topics: list[str] = Field(min_length=1)


class RegionCoverage(StrictModel):
    region: Region
    total_chunks: int = Field(ge=0)
    baseline_chunks: int = Field(ge=0)
    full_context_chunks: int = Field(ge=0)
    baseline_coverage_pct: float = Field(ge=0, le=100)
    full_context_coverage_pct: float = Field(ge=0, le=100)
    expected_fact_ids: list[str]
    baseline_covered_fact_ids: list[str]
    full_context_covered_fact_ids: list[str]
    missing_fact_ids: list[str]


class UsageReport(StrictModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class QualityScores(StrictModel):
    summary_coherence: int = Field(ge=0, le=5)
    concept_explanations: int = Field(ge=0, le=5)
    host_framing: int = Field(ge=0, le=5)
    active_recall: int = Field(ge=0, le=5)


class GeneratedRegionCoverage(StrictModel):
    region: Region
    expected_fact_ids: list[str]
    covered_fact_ids: list[str]
    missing_fact_ids: list[str]
    coverage_pct: float = Field(ge=0, le=100)


class GeneratedGuideMetrics(StrictModel):
    multiple_choice_quiz_items: int = Field(ge=0)
    short_answer_quiz_items: int = Field(ge=0)
    qa_flashcards: int = Field(ge=0)
    cloze_flashcards: int = Field(ge=0)
    total_citation_references: int = Field(ge=0)
    unique_cited_chunks: int = Field(ge=0)
    mean_concept_quote_token_overlap: float = Field(ge=0, le=1)


class EvaluationReport(StrictModel):
    episode_guid: str = Field(min_length=1)
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str = Field(min_length=1)
    segment_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    transcript_characters: int = Field(ge=0)
    context_characters: int = Field(ge=0)
    fixed_prompt_characters: int = Field(ge=0)
    total_prompt_characters: int = Field(ge=0)
    budget: ContextBudget
    within_budget: bool
    baseline_retrieved_chunk_count: int = Field(ge=0)
    baseline_coverage_pct: float = Field(ge=0, le=100)
    retrieved_chunk_count: int = Field(ge=0)
    retrieval_coverage_pct: float = Field(ge=0, le=100)
    regions: list[RegionCoverage] = Field(min_length=3, max_length=3)
    expected_fact_ids: list[str]
    covered_fact_ids: list[str]
    missing_fact_ids: list[str]
    abstention_topics: list[str]
    estimated_input_tokens: int = Field(ge=0)
    input_cost_per_million_usd: float = Field(ge=0)
    output_cost_per_million_usd: float = Field(ge=0)
    estimated_input_cost_usd: float = Field(ge=0)
    estimated_max_output_cost_usd: float = Field(ge=0)
    estimated_max_total_cost_usd: float = Field(ge=0)
    actual_usage: UsageReport | None = None
    validation_status: Literal["not_run", "passed", "failed"] = "not_run"
    quality_scores: QualityScores | None = None
    generated_covered_fact_ids: list[str] | None = None
    generated_missing_fact_ids: list[str] | None = None
    generated_regions: list[GeneratedRegionCoverage] | None = None
    generated_metrics: GeneratedGuideMetrics | None = None
    covered_abstention_topics: list[str] | None = None
    missing_abstention_topics: list[str] | None = None
    validation_errors: list[str] = Field(default_factory=list)
