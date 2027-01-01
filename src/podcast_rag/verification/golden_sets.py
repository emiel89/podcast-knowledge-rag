import argparse
import hashlib
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from podcast_rag.contracts import (
    Chunk,
    Citation,
    CitedText,
    EpisodeRef,
    HostFraming,
    StrictModel,
    TranscriptRef,
    format_timestamp,
)
from podcast_rag.errors import GroundingError, InputFormatError, PodcastRagError
from podcast_rag.generation.context import select_full_context
from podcast_rag.generation.control_points import (
    ControlPointCandidates,
    ControlPointFactGroups,
    ControlPointPlan,
    UnsupportedTopicCandidate,
    build_control_point_prompts,
    format_control_point_context,
    resolve_host_labels,
    validate_control_point_grounding,
)
from podcast_rag.generation.grounding import normalized_space
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.ingestion.txt_layouts import (
    parse_txt_result,
    txt_document_from_result,
    txt_indexing_eligible,
)


class SourceCandidateArtifact(StrictModel):
    schema_version: Literal[2]
    provenance: Literal["mistral_candidate_not_independent_ground_truth"]
    episode_guid: str = Field(min_length=1)
    feed_url: HttpUrl
    episode_title: str = Field(min_length=1)
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    facts: ControlPointFactGroups
    analogies: list[HostFraming] = Field(min_length=2, max_length=2)
    unsupported_topic: UnsupportedTopicCandidate


class ReviewInputModel(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)


class ReviewEntry(ReviewInputModel):
    number: int = Field(ge=1)
    json_location: str = Field(min_length=1)
    verdict: Literal["verified", "deels", "fake", "excluded"]
    comment: str | None = None


class UnsupportedReview(ReviewInputModel):
    topic: str = Field(min_length=1)
    verdict: Literal["verified", "deels", "fake"]
    scope: Literal["absence_within_this_episode_only"]
    chunk_id: str = Field(min_length=1)


class ReplacementReview(ReviewInputModel):
    replaces: Literal[10]
    host: str = Field(min_length=1)
    kind: Literal["analogy", "mental_model"]
    independence: Literal["independent_of_item_9"]
    chunk_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    chunk_start_ms: int = Field(ge=0)
    chunk_end_ms: int = Field(ge=0)
    quote: str = Field(min_length=1)
    verdict: Literal["verified", "deels", "fake"]
    export_eligible: bool

    @model_validator(mode="after")
    def validate_time_range(self) -> Self:
        if self.chunk_end_ms < self.chunk_start_ms:
            raise ValueError("replacement chunk end precedes its start")
        return self


class ReviewRegister(ReviewInputModel):
    reviews: list[ReviewEntry] = Field(min_length=10, max_length=10)
    unsupported_review: UnsupportedReview
    replacements: list[ReplacementReview] = Field(min_length=1, max_length=1)
    known_omissions: list[str] = Field(min_length=1)


class ReplacementProvenance(StrictModel):
    replaces: Literal[10]
    verdict: Literal["verified"]
    host: str = Field(min_length=1)
    kind: Literal["analogy", "mental_model"]
    independence: Literal["independent_of_item_9"]
    chunk_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")


class ReviewProvenance(StrictModel):
    verified_source_numbers: list[int]
    excluded_source_numbers: list[int]
    unsupported_topic_verdict: Literal["verified"]
    replacement: ReplacementProvenance
    selective: Literal[True] = True
    comprehensive: Literal[False] = False
    known_omissions: list[str] = Field(min_length=1)
    real_world_truth_verified: Literal[False] = False

    @model_validator(mode="after")
    def validate_review_scope(self) -> Self:
        if self.verified_source_numbers != [1, 2, 3, 4, 5, 6, 7, 8, 9]:
            raise ValueError("golden set requires verified source items 1 through 9")
        if self.excluded_source_numbers != [10]:
            raise ValueError("golden set requires original item 10 to be excluded")
        return self


class ValidationProvenance(StrictModel):
    segment_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    citation_references: int = Field(ge=1)
    unique_cited_chunks: int = Field(ge=1)
    exact_quotes: Literal[True] = True
    valid_timestamps: Literal[True] = True
    matching_episode_metadata: Literal[True] = True
    matching_transcript_hash: Literal[True] = True
    distinct_analogy_chunks_and_quotes: Literal[True] = True
    semantic_independence: Literal["human_reviewed"] = "human_reviewed"
    validation_status: Literal["passed"] = "passed"

    @model_validator(mode="after")
    def validate_counts(self) -> Self:
        if self.unique_cited_chunks > self.citation_references:
            raise ValueError("unique cited chunks cannot exceed citation references")
        if self.unique_cited_chunks > self.chunk_count:
            raise ValueError("unique cited chunks cannot exceed chunk count")
        return self


class GoldenSet(StrictModel):
    schema_version: Literal[1] = 1
    artifact_type: Literal["human_reviewed_selective_golden_set"] = (
        "human_reviewed_selective_golden_set"
    )
    provenance: Literal["human_reviewed_selective_not_comprehensive"] = (
        "human_reviewed_selective_not_comprehensive"
    )
    source_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_review_register_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_schema_version: Literal[2] = 2
    control_point_schema_version: Literal[3] = 3
    analogy_host_policy: Literal["any_rss_hosts"] = "any_rss_hosts"
    episode_guid: str = Field(min_length=1)
    feed_url: HttpUrl
    episode_title: str = Field(min_length=1)
    transcript_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    facts: ControlPointFactGroups
    analogies: list[HostFraming] = Field(min_length=2, max_length=2)
    unsupported_topic: UnsupportedTopicCandidate
    review: ReviewProvenance
    validation: ValidationProvenance

    @model_validator(mode="after")
    def validate_provenance(self) -> Self:
        replacement_citation = self.analogies[1].framing.citations[0]
        if self.review.replacement.chunk_id != replacement_citation.chunk_id:
            raise ValueError("replacement provenance does not match the replacement citation")
        if self.review.replacement.host != self.analogies[1].host:
            raise ValueError("replacement provenance does not match the replacement host")
        items = cited_items(self.facts, self.analogies, self.unsupported_topic)
        references = sum(len(item.citations) for item in items)
        unique = len({citation.chunk_id for item in items for citation in item.citations})
        if self.validation.citation_references != references:
            raise ValueError("validation citation count does not match the artifact")
        if self.validation.unique_cited_chunks != unique:
            raise ValueError("validation unique-chunk count does not match the artifact")
        return self


def cited_items(
    facts: ControlPointFactGroups,
    analogies: list[HostFraming],
    unsupported: UnsupportedTopicCandidate,
) -> list[CitedText]:
    return [
        *facts.begin,
        *facts.middle,
        *facts.end,
        *(analogy.framing for analogy in analogies),
        unsupported.reason,
    ]


def _validated_hash(data: bytes, expected: str, label: str) -> str:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise GroundingError(f"{label} does not match the approved SHA-256")
    return actual


def _validate_review(register: ReviewRegister, source: SourceCandidateArtifact) -> None:
    expected_locations = [
        "facts.begin[0]",
        "facts.begin[1]",
        "facts.begin[2]",
        "facts.middle[0]",
        "facts.middle[1]",
        "facts.middle[2]",
        "facts.end[0]",
        "facts.end[1]",
        "analogies[0]",
        "analogies[1]",
    ]
    entries = sorted(register.reviews, key=lambda entry: entry.number)
    if [entry.number for entry in entries] != list(range(1, 11)):
        raise GroundingError("review register must contain unique items 1 through 10")
    for index, (entry, location) in enumerate(zip(entries, expected_locations, strict=True)):
        expected_verdict = "verified" if index < 9 else "excluded"
        if entry.json_location != location:
            raise GroundingError(f"review location mismatch for item {entry.number}: {location}")
        if entry.verdict != expected_verdict:
            raise GroundingError(
                f"review item {entry.number} must be {expected_verdict}, not {entry.verdict}"
            )
    unsupported = register.unsupported_review
    if unsupported.verdict != "verified":
        raise GroundingError("unsupported-topic review must be verified")
    if unsupported.topic != source.unsupported_topic.topic:
        raise GroundingError("unsupported-topic review does not match the source artifact")
    unsupported_chunk = source.unsupported_topic.reason.citations[0].chunk_id
    if unsupported.chunk_id != unsupported_chunk:
        raise GroundingError("unsupported-topic review chunk does not match the source artifact")
    replacement = register.replacements[0]
    if replacement.verdict != "verified":
        raise GroundingError("replacement must have a final verified verdict")
    if not replacement.export_eligible:
        raise GroundingError("replacement export is not approved")


def _build_plan(
    episode: EpisodeRef,
    document_sha256: str,
    chunks: list[Chunk],
    hosts: list[str],
    unsupported_topic: str,
    max_context_chars: int,
) -> ControlPointPlan:
    host_labels = resolve_host_labels(hosts, chunks)
    empty_prompts = build_control_point_prompts(
        episode,
        chunks=[],
        host_labels=host_labels,
        unsupported_topic=unsupported_topic,
        transcript_sha256=document_sha256,
        analogy_host_policy="any_rss_hosts",
    )
    selection = select_full_context(
        chunks,
        fixed_prompt_characters=len(empty_prompts.system) + len(empty_prompts.user),
        max_context_chars=max_context_chars,
        context_formatter=format_control_point_context,
    )
    prompts = build_control_point_prompts(
        episode,
        chunks=selection.chunks,
        host_labels=host_labels,
        unsupported_topic=unsupported_topic,
        transcript_sha256=document_sha256,
        analogy_host_policy="any_rss_hosts",
    )
    if selection.within_budget and (
        len(prompts.system) + len(prompts.user) != selection.total_prompt_characters
    ):
        raise GroundingError("golden-set prompt budget accounting mismatch")
    return ControlPointPlan(
        episode=episode,
        transcript_sha256=document_sha256,
        chunks=selection.chunks,
        available_chunk_count=len(chunks),
        host_labels=host_labels,
        unsupported_topic=unsupported_topic,
        max_context_chars=max_context_chars,
        selection=selection,
        prompts=prompts,
        analogy_host_policy="any_rss_hosts",
    )


def _replacement_framing(register: ReviewRegister, plan: ControlPointPlan) -> HostFraming:
    replacement = register.replacements[0]
    chunk = next(
        (chunk for chunk in plan.chunks if chunk.chunk_id == replacement.chunk_id),
        None,
    )
    if chunk is None:
        raise GroundingError("replacement chunk is outside the validated context")
    if chunk.start_ms != replacement.chunk_start_ms or chunk.end_ms != replacement.chunk_end_ms:
        raise GroundingError("replacement chunk timestamps do not match the review register")
    label = plan.host_labels.get(replacement.host)
    if label is None:
        raise GroundingError("replacement host is not an approved RSS host")
    if label not in chunk.speakers and label not in chunk.text:
        raise GroundingError("replacement host is absent from the cited chunk")
    if normalized_space(replacement.quote) not in normalized_space(chunk.text):
        raise GroundingError("replacement quote is not exact transcript evidence")
    citation = Citation(
        chunk_id=chunk.chunk_id,
        start_ms=chunk.start_ms,
        end_ms=chunk.end_ms,
        quote=replacement.quote,
    )
    return HostFraming(
        host=replacement.host,
        kind=replacement.kind,
        framing=CitedText(
            text=(f"{replacement.quote} [{chunk.chunk_id} | {format_timestamp(chunk.start_ms)}]"),
            citations=[citation],
        ),
    )


def build_golden_set(
    *,
    source_artifact_data: bytes,
    review_register_data: bytes,
    transcript_data: bytes,
    transcript_url: str,
    transcript_source: Literal["podcast_ns", "show_notes"],
    hosts: list[str],
    expected_source_artifact_sha256: str,
    expected_review_register_sha256: str,
    chunk_max_chars: int = 1200,
    chunk_overlap: int = 200,
    max_context_chars: int = 120_000,
) -> GoldenSet:
    source_hash = _validated_hash(
        source_artifact_data,
        expected_source_artifact_sha256,
        "source artifact hash",
    )
    register_hash = _validated_hash(
        review_register_data,
        expected_review_register_sha256,
        "review register hash",
    )
    source = SourceCandidateArtifact.model_validate_json(source_artifact_data)
    register = ReviewRegister.model_validate_json(review_register_data)
    _validate_review(register, source)
    episode = EpisodeRef(
        guid=source.episode_guid,
        feed_url=source.feed_url,
        title=source.episode_title,
        transcript=TranscriptRef(
            url=HttpUrl(transcript_url),
            format="txt",
            source=transcript_source,
        ),
    )
    parsed = parse_txt_result(
        transcript_data,
        episode_metadata=episode,
        source_url=transcript_url,
    )
    if not txt_indexing_eligible(parsed.report):
        raise GroundingError("golden set requires indexing-eligible TXT evidence")
    document = txt_document_from_result(
        parsed,
        episode_guid=episode.guid,
        source_url=transcript_url,
    )
    if document.sha256 != source.transcript_sha256:
        raise GroundingError("transcript hash does not match the source artifact")
    chunks = chunk_transcript(
        episode,
        document,
        max_chars=chunk_max_chars,
        overlap=chunk_overlap,
    )
    plan = _build_plan(
        episode,
        document.sha256,
        chunks,
        hosts,
        source.unsupported_topic.topic,
        max_context_chars,
    )
    payload = source.model_dump(mode="json")
    payload["schema_version"] = 3
    payload["analogy_host_policy"] = "any_rss_hosts"
    original = ControlPointCandidates.model_validate(payload)
    validate_control_point_grounding(original, plan)
    replacement = _replacement_framing(register, plan)
    excluded_chunk_id = source.analogies[1].framing.citations[0].chunk_id
    if replacement.framing.citations[0].chunk_id == excluded_chunk_id:
        raise GroundingError("excluded item 10 chunk cannot be reused for the replacement")
    payload["analogies"] = [
        source.analogies[0].model_dump(mode="json"),
        replacement.model_dump(mode="json"),
    ]
    candidates = ControlPointCandidates.model_validate(payload)
    validate_control_point_grounding(candidates, plan)
    items = cited_items(candidates.facts, candidates.analogies, candidates.unsupported_topic)
    references = sum(len(item.citations) for item in items)
    unique = len({citation.chunk_id for item in items for citation in item.citations})
    replacement_review = register.replacements[0]
    return GoldenSet(
        source_artifact_sha256=source_hash,
        source_review_register_sha256=register_hash,
        episode_guid=candidates.episode_guid,
        feed_url=candidates.feed_url,
        episode_title=candidates.episode_title,
        transcript_sha256=candidates.transcript_sha256,
        facts=candidates.facts,
        analogies=candidates.analogies,
        unsupported_topic=candidates.unsupported_topic,
        review=ReviewProvenance(
            verified_source_numbers=[
                entry.number
                for entry in sorted(register.reviews, key=lambda entry: entry.number)[:9]
            ],
            excluded_source_numbers=[10],
            unsupported_topic_verdict="verified",
            replacement=ReplacementProvenance(
                replaces=replacement_review.replaces,
                verdict="verified",
                host=replacement_review.host,
                kind=replacement_review.kind,
                independence=replacement_review.independence,
                chunk_id=replacement_review.chunk_id,
            ),
            known_omissions=register.known_omissions,
        ),
        validation=ValidationProvenance(
            segment_count=len(document.segments),
            chunk_count=len(chunks),
            citation_references=references,
            unique_cited_chunks=unique,
        ),
    )


def _read_input(path: Path) -> bytes:
    with path.open("rb") as handle:
        data = handle.read(20_000_001)
    if len(data) > 20_000_000:
        raise InputFormatError(f"Input exceeds the 20,000,000-byte limit: {path.name}")
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag golden-set",
        description="Build a selective human-reviewed golden set without a model call.",
    )
    parser.add_argument("--source-artifact", required=True, type=Path)
    parser.add_argument("--review-register", required=True, type=Path)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--transcript-url", required=True)
    parser.add_argument(
        "--transcript-source",
        required=True,
        choices=("podcast_ns", "show_notes"),
    )
    parser.add_argument("--host", action="append", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--review-sha256", required=True)
    parser.add_argument("--chunk-max-chars", type=int, default=1200)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--max-context-chars", type=int, default=120_000)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def _write_new_text(path: Path, content: str) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
        try:
            os.link(temporary_path, path)
        except FileExistsError as exc:
            raise ValueError("output already exists; refusing to overwrite it") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError("output already exists; refusing to overwrite it")
        golden = build_golden_set(
            source_artifact_data=_read_input(args.source_artifact),
            review_register_data=_read_input(args.review_register),
            transcript_data=_read_input(args.transcript),
            transcript_url=args.transcript_url,
            transcript_source=args.transcript_source,
            hosts=[str(host) for host in args.host],
            expected_source_artifact_sha256=args.source_sha256,
            expected_review_register_sha256=args.review_sha256,
            chunk_max_chars=args.chunk_max_chars,
            chunk_overlap=args.chunk_overlap,
            max_context_chars=args.max_context_chars,
        )
        payload = golden.model_dump_json(indent=2) + "\n"
        GoldenSet.model_validate_json(payload)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_new_text(args.output, payload)
    except (OSError, PodcastRagError, ValueError) as exc:
        print(f"golden-set export failed: {exc}", file=sys.stderr)
        return 2
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
