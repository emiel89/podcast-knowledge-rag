import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import Field, model_validator

from podcast_rag.contracts import (
    Chunk,
    Citation,
    EpisodeRef,
    StrictModel,
    TranscriptDocument,
    TranscriptSegment,
    format_timestamp,
)
from podcast_rag.generation.grounding import normalized_space
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.ingestion.transcripts import parse_text_segments

FIXTURE_ROOT = Path(__file__).parent / "fixtures"
FULL_MANIFEST_PATH = FIXTURE_ROOT / "control_point_full" / "manifest.json"
FULL_CHUNK_MAX_CHARS = 100
REGIONS = ("begin", "middle", "end")

Region = Literal["begin", "middle", "end"]
ReviewStatus = Literal["pass", "fail"]


class FullFact(StrictModel):
    fact_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    quote: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    region: Region


class FullAnalogy(StrictModel):
    quote: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    label: Literal["independent_analogy"] = "independent_analogy"


class UnsupportedProbe(StrictModel):
    probe_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    text: str = Field(min_length=1)


class FullFixture(StrictModel):
    schema_version: Literal[1] = 1
    fixture_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    transcript_file: str = Field(min_length=1)
    hosts: list[str] = Field(min_length=2, max_length=2)
    facts: list[FullFact] = Field(min_length=8, max_length=8)
    analogies: list[FullAnalogy] = Field(min_length=2, max_length=2)
    unsupported_probes: list[UnsupportedProbe] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def validate_fixture(self) -> Self:
        host_names = {host.casefold() for host in self.hosts}
        if len(host_names) != 2 or any(not host.strip() for host in self.hosts):
            raise ValueError("hosts must contain two distinct nonempty names")
        path = PurePosixPath(self.transcript_file)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".txt":
            raise ValueError("transcript_file must be a relative .txt path")
        evidence = [*self.facts, *self.analogies]
        if any(item.speaker.casefold() not in host_names for item in evidence):
            raise ValueError("evidence speaker must be one of the fixture hosts")
        fact_ids = [fact.fact_id for fact in self.facts]
        if len(set(fact_ids)) != len(fact_ids):
            raise ValueError("fact_id values must be unique")
        probe_ids = [probe.probe_id for probe in self.unsupported_probes]
        if len(set(probe_ids)) != len(probe_ids):
            raise ValueError("probe_id values must be unique")
        quotes = [item.quote for item in evidence]
        if len(set(quotes)) != len(quotes):
            raise ValueError("evidence quotes must be unique within a fixture")
        regions = Counter(fact.region for fact in self.facts)
        if regions != Counter({"begin": 3, "middle": 3, "end": 2}):
            raise ValueError("facts must have exactly 3/3/2 region counts")
        analogy_hosts = {analogy.speaker.casefold() for analogy in self.analogies}
        if analogy_hosts != host_names:
            raise ValueError("analogies must cover both hosts")
        probe_texts = [normalized_space(probe.text).casefold() for probe in self.unsupported_probes]
        if len(set(probe_texts)) != len(probe_texts):
            raise ValueError("unsupported probe texts must be unique")
        return self


class FixtureReview(StrictModel):
    fixture_id: str
    fact_count: int = Field(ge=0)
    analogy_count: int = Field(ge=0)
    unsupported_probe_count: int = Field(ge=0)
    missing_or_ambiguous_quotes: list[str]
    region_errors: list[str]
    host_coverage_errors: list[str]
    leaked_probe_ids: list[str]
    status: ReviewStatus


@dataclass(frozen=True, slots=True)
class LoadedFullFixture:
    fixture: FullFixture
    raw_transcript: bytes
    segments: list[TranscriptSegment]
    chunks: list[Chunk]


def load_full_manifest(path: Path = FULL_MANIFEST_PATH) -> list[FullFixture]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("full fixture manifest must be a list")
    fixtures = [FullFixture.model_validate(item) for item in payload]
    fixture_ids = [fixture.fixture_id for fixture in fixtures]
    if len(set(fixture_ids)) != len(fixture_ids):
        raise ValueError("fixture_id values must be unique")
    return fixtures


def load_full_fixture(
    fixture: FullFixture,
    *,
    root: Path = FIXTURE_ROOT,
) -> LoadedFullFixture:
    resolved_root = root.resolve()
    path = (resolved_root / fixture.transcript_file).resolve()
    try:
        path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError("transcript_file escapes the fixture root") from exc
    raw_transcript = path.read_bytes()
    segments = parse_text_segments(raw_transcript.decode("utf-8-sig"))
    episode = EpisodeRef(
        guid=f"full-{fixture.fixture_id}",
        feed_url="https://example.com/full-feed.xml",
        title=f"Synthetic {fixture.fixture_id}",
    )
    document = TranscriptDocument(
        episode_guid=episode.guid,
        source_url="https://example.com/full-transcript.txt",
        sha256=hashlib.sha256(raw_transcript).hexdigest(),
        segments=segments,
    )
    chunks = chunk_transcript(
        episode,
        document,
        max_chars=FULL_CHUNK_MAX_CHARS,
        overlap=0,
    )
    return LoadedFullFixture(
        fixture=fixture,
        raw_transcript=raw_transcript,
        segments=segments,
        chunks=chunks,
    )


def region_for_chunk(chunk: Chunk, chunk_count: int) -> Region:
    if chunk_count <= 0:
        raise ValueError("chunk_count must be positive")
    return REGIONS[min(2, chunk.ordinal * 3 // chunk_count)]


def matching_chunks(loaded: LoadedFullFixture, quote: str, speaker: str) -> list[Chunk]:
    normalized_quote = normalized_space(quote)
    normalized_speaker = speaker.casefold()
    return [
        chunk
        for chunk in loaded.chunks
        if normalized_quote in normalized_space(chunk.text)
        and normalized_speaker in {item.casefold() for item in chunk.speakers}
    ]


def matching_segments(
    loaded: LoadedFullFixture,
    quote: str,
    speaker: str,
) -> list[TranscriptSegment]:
    normalized_quote = normalized_space(quote)
    normalized_speaker = speaker.casefold()
    return [
        segment
        for segment in loaded.segments
        if normalized_quote in normalized_space(segment.text)
        and (segment.speaker or "").casefold() == normalized_speaker
    ]


def evidence_citation(loaded: LoadedFullFixture, quote: str, speaker: str) -> Citation:
    chunks = matching_chunks(loaded, quote, speaker)
    segments = matching_segments(loaded, quote, speaker)
    if len(chunks) != 1 or len(segments) != 1:
        raise ValueError("evidence must match exactly one chunk and one segment")
    chunk = chunks[0]
    return Citation(
        chunk_id=chunk.chunk_id,
        start_ms=chunk.start_ms,
        end_ms=chunk.end_ms,
        quote=quote,
    )


def citation_text(citation: Citation) -> str:
    return f"{citation.quote} [{citation.chunk_id} | {format_timestamp(citation.start_ms)}]"


def review_full_fixture(
    fixture: FullFixture,
    *,
    root: Path = FIXTURE_ROOT,
) -> FixtureReview:
    loaded = load_full_fixture(fixture, root=root)
    missing: list[str] = []
    region_errors: list[str] = []
    host_errors: list[str] = []
    if any(
        current.start_ms < previous.start_ms
        for previous, current in zip(loaded.segments, loaded.segments[1:], strict=False)
    ):
        region_errors.append("timestamps:nonmonotonic")

    for fact in fixture.facts:
        chunks = matching_chunks(loaded, fact.quote, fact.speaker)
        segments = matching_segments(loaded, fact.quote, fact.speaker)
        if len(chunks) != 1 or len(segments) != 1:
            missing.append(f"fact:{fact.fact_id}")
            continue
        chunk = chunks[0]
        segment = segments[0]
        if not (chunk.start_ms <= segment.start_ms and segment.end_ms <= chunk.end_ms):
            region_errors.append(f"timestamp:{fact.fact_id}")
        actual_region = region_for_chunk(chunk, len(loaded.chunks))
        if actual_region != fact.region:
            region_errors.append(f"region:{fact.fact_id}:{actual_region}")

    matched_analogy_hosts: set[str] = set()
    for index, analogy in enumerate(fixture.analogies):
        chunks = matching_chunks(loaded, analogy.quote, analogy.speaker)
        segments = matching_segments(loaded, analogy.quote, analogy.speaker)
        if len(chunks) != 1 or len(segments) != 1:
            missing.append(f"analogy:{index}")
            continue
        matched_analogy_hosts.add(analogy.speaker.casefold())
        chunk = chunks[0]
        segment = segments[0]
        if not (chunk.start_ms <= segment.start_ms and segment.end_ms <= chunk.end_ms):
            region_errors.append(f"timestamp:analogy:{index}")
    expected_hosts = {host.casefold() for host in fixture.hosts}
    if matched_analogy_hosts != expected_hosts:
        host_errors.append("analogies:host-coverage")

    transcript = normalized_space(loaded.raw_transcript.decode("utf-8-sig")).casefold()
    leaked = [
        probe.probe_id
        for probe in fixture.unsupported_probes
        if normalized_space(probe.text).casefold() in transcript
    ]
    errors = [*missing, *region_errors, *host_errors, *leaked]
    return FixtureReview(
        fixture_id=fixture.fixture_id,
        fact_count=len(fixture.facts),
        analogy_count=len(fixture.analogies),
        unsupported_probe_count=len(fixture.unsupported_probes),
        missing_or_ambiguous_quotes=missing,
        region_errors=region_errors,
        host_coverage_errors=host_errors,
        leaked_probe_ids=leaked,
        status="fail" if errors else "pass",
    )
