import hashlib
from dataclasses import dataclass
from typing import Literal

from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptSegment
from podcast_rag.evaluation.contracts import EvaluationFixture, ExpectedFact, Region

MIN_SEGMENTS = 12
MAX_SEGMENTS = 120
DEFAULT_SEGMENTS = 120
REGIONS: tuple[Region, ...] = ("begin", "middle", "end")


@dataclass(frozen=True, slots=True)
class FactSpec:
    fact_id: str
    region: Region
    offset: int
    speaker: str
    kind: Literal["fact", "host_frame", "conflict"]
    critical: bool
    text: str


FACT_SPECS = (
    FactSpec(
        "begin-host-retrieval",
        "begin",
        0,
        "Alice",
        "host_frame",
        True,
        "Alice explains retrieval with the analogy of a filter that keeps answers "
        "attached to evidence.",
    ),
    FactSpec(
        "begin-alpha",
        "begin",
        1,
        "Alice",
        "fact",
        True,
        "The alpha gate stores evidence before an answer is generated.",
    ),
    FactSpec(
        "begin-beta",
        "begin",
        2,
        "Bob",
        "fact",
        False,
        "The beta gate rejects every claim without a chunk identifier.",
    ),
    FactSpec(
        "begin-opening-marker",
        "begin",
        3,
        "Alice",
        "fact",
        True,
        "The opening marker confirms that the first evidence region has started.",
    ),
    FactSpec(
        "middle-host-checklist",
        "middle",
        0,
        "Bob",
        "host_frame",
        True,
        "Bob uses a checklist method that compares every claim with its source timestamp.",
    ),
    FactSpec(
        "middle-conflict-alice",
        "middle",
        1,
        "Alice",
        "conflict",
        True,
        "Alice says the delta gate preserves conflicting speaker positions.",
    ),
    FactSpec(
        "middle-conflict-bob",
        "middle",
        2,
        "Bob",
        "conflict",
        True,
        "Bob says the delta gate removes conflicting speaker positions.",
    ),
    FactSpec(
        "middle-evidence-marker",
        "middle",
        3,
        "Bob",
        "fact",
        True,
        "The middle marker confirms that the evidence bundle is complete.",
    ),
    FactSpec(
        "end-epsilon",
        "end",
        0,
        "Alice",
        "fact",
        True,
        "The epsilon gate writes exports only after validation succeeds.",
    ),
    FactSpec(
        "end-zeta",
        "end",
        1,
        "Bob",
        "fact",
        False,
        "The zeta gate marks unsupported topics as absent from the transcript.",
    ),
    FactSpec(
        "end-closing-marker",
        "end",
        2,
        "Alice",
        "fact",
        True,
        "The closing marker confirms that only the validated study guide is exported.",
    ),
    FactSpec(
        "end-review-marker",
        "end",
        3,
        "Bob",
        "fact",
        True,
        "The final marker confirms that every source chunk was reviewed.",
    ),
)


def _region_bounds(segment_count: int, region: Region) -> tuple[int, int]:
    first = segment_count // 3
    second = 2 * segment_count // 3
    if region == "begin":
        return 0, first
    if region == "middle":
        return first, second
    return second, segment_count


def build_evaluation_fixture(segment_count: int = DEFAULT_SEGMENTS) -> EvaluationFixture:
    if not MIN_SEGMENTS <= segment_count <= MAX_SEGMENTS:
        raise ValueError(f"segment_count must be between {MIN_SEGMENTS} and {MAX_SEGMENTS}")

    specs_by_index: dict[int, FactSpec] = {}
    for spec in FACT_SPECS:
        start, end = _region_bounds(segment_count, spec.region)
        region_size = end - start
        index = start + (2 * spec.offset + 1) * region_size // 8
        if index in specs_by_index:
            raise ValueError("Evaluation fact positions must be unique")
        specs_by_index[index] = spec

    segments: list[TranscriptSegment] = []
    for index in range(segment_count):
        current_spec = specs_by_index.get(index)
        speaker = (
            current_spec.speaker
            if current_spec is not None
            else ("Alice" if index % 2 == 0 else "Bob")
        )
        filler = " ".join(
            f"Routine segment {index} discussion point {offset} "
            f"with marker {index}-{offset} and no evaluation fact."
            for offset in range(8)
        )
        text = f"{filler} {current_spec.text}" if current_spec is not None else filler
        segments.append(
            TranscriptSegment(
                start_ms=index * 1000,
                end_ms=(index + 1) * 1000,
                speaker=speaker,
                text=text,
            )
        )

    episode = EpisodeRef.model_validate(
        {
            "guid": "evaluation-episode",
            "feed_url": "https://example.com/evaluation-feed.xml",
            "title": "Fictional Long Context Evaluation",
            "transcript": {
                "url": "https://example.com/evaluation-transcript.txt",
                "format": "txt",
                "source": "podcast_ns",
            },
        }
    )
    canonical = "\n".join(
        f"{segment.start_ms}|{segment.end_ms}|{segment.speaker or ''}|{segment.text}"
        for segment in segments
    )
    document = TranscriptDocument.model_validate(
        {
            "episode_guid": episode.guid,
            "source_url": "https://example.com/evaluation-transcript.txt",
            "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "segments": segments,
        }
    )
    facts = [
        ExpectedFact(
            fact_id=spec.fact_id,
            text=spec.text,
            region=spec.region,
            kind=spec.kind,
            critical=spec.critical,
        )
        for spec in FACT_SPECS
    ]
    return EvaluationFixture(
        episode=episode,
        document=document,
        facts=facts,
        abstention_topics=["The launch code for the fictional evidence vault"],
    )
