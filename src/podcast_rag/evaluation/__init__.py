import argparse
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from podcast_rag.errors import PodcastRagError
from podcast_rag.evaluation.fixture import DEFAULT_SEGMENTS, build_evaluation_fixture
from podcast_rag.evaluation.report import build_evaluation_report
from podcast_rag.generation.context import ContextBudget
from podcast_rag.generation.pipeline import collect_context, plan_full_context
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.indexing.store import IndexStore
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.retrieval.hybrid import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag-evaluate",
        description="Evaluate long-context coverage and cost without an API call.",
    )
    parser.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-context-chars", type=int, default=120_000)
    parser.add_argument("--max-output-tokens", type=int, default=16_000)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--model", default="mistral-5-flash")
    parser.add_argument("--input-cost-per-million", type=float, default=0.21)
    parser.add_argument("--output-cost-per-million", type=float, default=0.60)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("output_dir must be empty")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        budget = ContextBudget(
            max_context_chars=args.max_context_chars,
            max_output_tokens=args.max_output_tokens,
            timeout_seconds=args.timeout_seconds,
            max_attempts=args.max_attempts,
        )
        fixture = build_evaluation_fixture(args.segments)
        embedder = HashingEmbedder(dimensions=64)
        with Ledger(args.output_dir / "evaluation.sqlite3") as ledger:
            ledger.save_transcript(fixture.episode, fixture.document)
            indexing = run_indexing(ledger, embedder=embedder)
            if indexing.failed:
                raise ValueError(f"Local indexing failed: {indexing.errors}")
            store = IndexStore(ledger.connection, dimensions=64)
            retriever = HybridRetriever(store, embedder, vector_weight=0.5)
            baseline = collect_context(
                retriever,
                fixture.episode,
                topics=None,
                top_k=args.top_k,
            )
            selection = plan_full_context(
                ledger,
                feed_url=str(fixture.episode.feed_url),
                episode_guid=fixture.episode.guid,
                topics=None,
                max_context_chars=budget.max_context_chars,
            )
            chunks = store.current_chunk_metadata(
                str(fixture.episode.feed_url),
                fixture.episode.guid,
            )
        report = build_evaluation_report(
            fixture=fixture,
            chunks=chunks,
            baseline=baseline,
            selection=selection,
            budget=budget,
            model=args.model,
            input_cost_per_million_usd=args.input_cost_per_million,
            output_cost_per_million_usd=args.output_cost_per_million,
        )
        serialized = report.model_dump_json(indent=2)
        (args.output_dir / "evaluation-report.json").write_text(
            serialized + "\n",
            encoding="utf-8",
        )
    except (OSError, PodcastRagError, ValueError, sqlite3.Error) as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 2

    print(serialized)
    if not report.within_budget:
        print(
            "CONTEXT_BUDGET_EXCEEDED: "
            f"required {report.total_prompt_characters} characters, "
            f"budget {budget.max_context_chars}",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
