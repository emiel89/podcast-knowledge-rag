import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from podcast_rag.config import Settings
from podcast_rag.errors import PodcastRagError
from podcast_rag.generation.client import MistralApiClient
from podcast_rag.generation.pipeline import (
    preflight_generation,
    prepare_full_context,
    run_generation,
)
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.ingestion.ledger import Ledger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag generation",
        description="Generate strictly grounded episode study materials.",
    )
    parser.add_argument("--db", type=Path, help="SQLite ledger path")
    parser.add_argument("--feed-url", required=True)
    parser.add_argument("--episode-guid", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--topic", action="append", help="Requested topic; repeatable")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--embedding-dims", type=int)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--full-context", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        dimensions = (
            args.embedding_dims
            if args.embedding_dims is not None
            else settings.embedding_dimensions
        )
        with Ledger(args.db or settings.database_path) as ledger:
            preflight_generation(
                ledger,
                feed_url=args.feed_url,
                episode_guid=args.episode_guid,
            )
            prepared = (
                prepare_full_context(
                    ledger,
                    feed_url=args.feed_url,
                    episode_guid=args.episode_guid,
                    topics=args.topic,
                    max_context_chars=settings.max_context_chars,
                )
                if args.full_context
                else None
            )
            client = MistralApiClient(settings)
            result = run_generation(
                ledger,
                feed_url=args.feed_url,
                episode_guid=args.episode_guid,
                client=client,
                output_dir=args.output_dir or settings.output_dir,
                embedder=HashingEmbedder(dimensions=dimensions),
                topics=args.topic,
                top_k=args.top_k if args.top_k is not None else settings.retrieval_top_k,
                vector_weight=settings.vector_weight,
                max_attempts=(
                    args.max_attempts
                    if args.max_attempts is not None
                    else settings.generation_max_attempts
                ),
                prepared_retrieved=prepared,
            )
    except (OSError, PodcastRagError, ValueError, sqlite3.Error) as exc:
        print(f"generation failed: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "attempts": result.attempts,
                "episode_guid": result.guide.episode_guid,
                "paths": {
                    "json": str(result.paths.json_path),
                    "markdown": str(result.paths.markdown_path),
                    "obsidian": str(result.paths.obsidian_path),
                    "anki": str(result.paths.anki_path),
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
