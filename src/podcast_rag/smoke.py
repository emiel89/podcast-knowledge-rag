import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from podcast_rag.config import Settings
from podcast_rag.contracts import EpisodeRef, TranscriptDocument, TranscriptSegment
from podcast_rag.errors import GenerationError, PodcastRagError
from podcast_rag.evaluation.fixture import (
    MIN_SEGMENTS as EVALUATION_MIN_SEGMENTS,
)
from podcast_rag.evaluation.fixture import build_evaluation_fixture
from podcast_rag.generation.client import MistralApiClient
from podcast_rag.generation.pipeline import (
    GenerationClient,
    prepare_full_context,
    run_generation,
)
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.verification.core import verify_study_guide

MIN_SEGMENTS = 1
MAX_SEGMENTS = 120
DEFAULT_SEGMENTS = 24
FACTS = (
    "The alpha gate stores evidence before an answer is generated.",
    "The beta gate rejects every claim without a chunk identifier.",
    "The gamma gate compares timestamps with the source window.",
    "The delta gate preserves conflicting speaker positions.",
    "The epsilon gate writes exports only after validation succeeds.",
    "The zeta gate marks unsupported topics as absent from the transcript.",
)


@dataclass(frozen=True, slots=True)
class SmokeResult:
    model: str
    fixture: str
    full_context: bool
    segment_count: int
    chunk_count: int
    attempts: int
    summary_points: int
    concepts: int
    host_entries: int
    flashcards: int
    quiz_items: int
    abstentions: int
    verified: bool
    output_dir: Path
    json_path: Path

    def to_dict(self) -> dict[str, str | int | bool]:
        return {
            "model": self.model,
            "fixture": self.fixture,
            "full_context": self.full_context,
            "segment_count": self.segment_count,
            "chunk_count": self.chunk_count,
            "attempts": self.attempts,
            "summary_points": self.summary_points,
            "concepts": self.concepts,
            "host_entries": self.host_entries,
            "flashcards": self.flashcards,
            "quiz_items": self.quiz_items,
            "abstentions": self.abstentions,
            "verified": self.verified,
            "output_dir": str(self.output_dir),
            "json_path": str(self.json_path),
        }


def generated_text(index: int) -> str:
    speaker = "Alice" if index % 2 == 0 else "Bob"
    return " ".join(
        f"Record {index}-{offset}: {FACTS[(index + offset) % len(FACTS)]} "
        f"Marker {index}-{offset} belongs to speaker {speaker}."
        for offset in range(6)
    )


def build_smoke_fixture(segment_count: int) -> tuple[EpisodeRef, TranscriptDocument]:
    if not MIN_SEGMENTS <= segment_count <= MAX_SEGMENTS:
        raise ValueError(f"segment_count must be between {MIN_SEGMENTS} and {MAX_SEGMENTS}")
    episode = EpisodeRef.model_validate(
        {
            "guid": "smoke-episode",
            "feed_url": "https://example.com/feed.xml",
            "title": "Fictional Mistral Smoke Transcript",
            "transcript": {
                "url": "https://example.com/transcript.txt",
                "format": "txt",
                "source": "podcast_ns",
            },
        }
    )
    fixed_segments = (
        ("Alice", "Retrieval is a filter that grounds every answer in evidence."),
        ("Bob", "A contrasting view is also stated."),
    )
    segments = [
        TranscriptSegment(
            start_ms=index * 1000,
            end_ms=(index + 1) * 1000,
            speaker=fixed_segments[index][0]
            if index < len(fixed_segments)
            else ("Alice" if index % 2 == 0 else "Bob"),
            text=(
                fixed_segments[index][1] if index < len(fixed_segments) else generated_text(index)
            ),
        )
        for index in range(segment_count)
    ]
    canonical = "\n".join(
        f"{segment.start_ms}|{segment.end_ms}|{segment.speaker or ''}|{segment.text}"
        for segment in segments
    )
    document = TranscriptDocument.model_validate(
        {
            "episode_guid": episode.guid,
            "source_url": "https://example.com/transcript.txt",
            "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "segments": segments,
        }
    )
    return episode, document


def _fixture_parts(
    fixture: str,
    segment_count: int,
) -> tuple[EpisodeRef, TranscriptDocument, list[str] | None]:
    if fixture == "evaluation":
        evaluation = build_evaluation_fixture(segment_count)
        return (
            evaluation.episode,
            evaluation.document,
            evaluation.abstention_topics,
        )
    episode, document = build_smoke_fixture(segment_count)
    return episode, document, None


def run_smoke(
    settings: Settings,
    *,
    client_factory: Callable[[Settings], GenerationClient],
    output_dir: Path,
    segment_count: int,
    fixture: str = "smoke",
    full_context: bool = False,
) -> SmokeResult:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output_dir must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    episode, document, expected_abstention_topics = _fixture_parts(fixture, segment_count)
    embedder = HashingEmbedder(dimensions=64)

    with Ledger(output_dir / "smoke.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        indexing = run_indexing(ledger, embedder=embedder)
        if indexing.failed:
            raise GenerationError(f"Local indexing failed: {indexing.errors}")
        prepared = (
            prepare_full_context(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                topics=None,
                max_context_chars=settings.max_context_chars,
                expected_abstention_topics=expected_abstention_topics,
            )
            if full_context
            else None
        )
        client = client_factory(settings)
        generated = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=output_dir,
            embedder=embedder,
            top_k=50,
            max_attempts=1,
            prepared_retrieved=prepared,
            expected_abstention_topics=expected_abstention_topics,
        )
        verify_study_guide(ledger, generated.paths.json_path)

    guide = generated.guide
    return SmokeResult(
        model=settings.model,
        fixture=fixture,
        full_context=full_context,
        segment_count=segment_count,
        chunk_count=indexing.chunks,
        attempts=generated.attempts,
        summary_points=len(guide.summary.major_points),
        concepts=len(guide.summary.concepts),
        host_entries=len(guide.host_framing.entries),
        flashcards=len(guide.active_recall.flashcards),
        quiz_items=len(guide.active_recall.quiz_items),
        abstentions=len(guide.abstentions),
        verified=True,
        output_dir=output_dir,
        json_path=generated.paths.json_path,
    )


def redact(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]") if secret else text


def default_client_factory(settings: Settings) -> GenerationClient:
    return MistralApiClient(settings)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag-mistral-smoke",
        description="Run one paid Mistral API smoke test with a local synthetic transcript.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS)
    parser.add_argument("--fixture", choices=("smoke", "evaluation"), default="smoke")
    parser.add_argument("--full-context", action="store_true")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm exactly one paid Mistral API call",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: Callable[[Settings], GenerationClient] = default_client_factory,
) -> int:
    args = build_parser().parse_args(argv)
    secret = os.environ.get("PODCAST_RAG_API_KEY", "")
    if not args.yes:
        print("Refusing paid API call without --yes", file=sys.stderr)
        return 2
    minimum_segments = EVALUATION_MIN_SEGMENTS if args.fixture == "evaluation" else MIN_SEGMENTS
    if not minimum_segments <= args.segments <= MAX_SEGMENTS:
        print(
            f"segments must be between {minimum_segments} and {MAX_SEGMENTS}",
            file=sys.stderr,
        )
        return 2
    missing = [
        name
        for name in ("PODCAST_RAG_API_KEY", "PODCAST_RAG_MODEL")
        if not os.environ.get(name, "").strip()
    ]
    if missing:
        print(
            f"Missing required environment variables: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 2

    try:
        settings = Settings.from_env()
        _, document, _ = _fixture_parts(args.fixture, args.segments)
        characters = sum(len(segment.text) for segment in document.segments)
        print(
            redact(
                f"Prepared {args.segments} segments ({characters} characters). "
                f"One paid API call will use model {settings.model}.",
                secret,
            ),
            file=sys.stderr,
        )
        result = run_smoke(
            settings,
            client_factory=client_factory,
            output_dir=args.output_dir,
            segment_count=args.segments,
            fixture=args.fixture,
            full_context=args.full_context,
        )
        output = json.dumps(result.to_dict(), indent=2, sort_keys=True)
        print(redact(output, secret))
        return 0
    except (OSError, PodcastRagError, ValueError, sqlite3.Error) as exc:
        print(redact(f"Smoke test failed: {exc}", secret), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
