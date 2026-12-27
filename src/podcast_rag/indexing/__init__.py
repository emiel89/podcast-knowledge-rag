import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from podcast_rag.config import Settings
from podcast_rag.errors import PodcastRagError
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag indexing",
        description="Chunk and index stored transcripts.",
    )
    parser.add_argument("--db", type=Path, help="SQLite ledger path")
    parser.add_argument("--episode-guid", help="Only index this episode GUID")
    parser.add_argument("--chunk-chars", type=int, help="Maximum characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, help="Overlap for long segments")
    parser.add_argument("--embedding-dims", type=int, help="Local embedding dimensions")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        embedder = HashingEmbedder(
            dimensions=(
                args.embedding_dims
                if args.embedding_dims is not None
                else settings.embedding_dimensions
            )
        )
        with Ledger(args.db or settings.database_path) as ledger:
            summary = run_indexing(
                ledger,
                embedder=embedder,
                max_chars=(
                    args.chunk_chars if args.chunk_chars is not None else settings.chunk_max_chars
                ),
                overlap=(
                    args.chunk_overlap
                    if args.chunk_overlap is not None
                    else settings.chunk_overlap_chars
                ),
                episode_guid=args.episode_guid,
            )
    except (OSError, PodcastRagError, ValueError, sqlite3.Error) as exc:
        print(f"indexing failed: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(asdict(summary), indent=2, sort_keys=True))
    return 1 if summary.failed else 0
