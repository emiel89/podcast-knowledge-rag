import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from podcast_rag.config import Settings
from podcast_rag.errors import PodcastRagError
from podcast_rag.ingestion.http import HttpClient
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.pipeline import run_ingestion


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag ingestion",
        description="Ingest OPML feeds and existing podcast transcripts.",
    )
    parser.add_argument("--opml", required=True, type=Path, help="Path to an OPML file")
    parser.add_argument("--db", type=Path, help="SQLite ledger path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        database_path = args.db or settings.database_path
        client = HttpClient(
            max_attempts=settings.http_max_attempts,
            timeout_seconds=settings.request_timeout_seconds,
            max_bytes=settings.max_response_bytes,
        )
        with Ledger(database_path) as ledger:
            summary = run_ingestion(args.opml, ledger=ledger, client=client)
    except (OSError, PodcastRagError, ValueError) as exc:
        print(f"ingestion failed: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(asdict(summary), indent=2, sort_keys=True))
    return 1 if summary.failed else 0
