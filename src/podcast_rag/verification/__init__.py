import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from podcast_rag.config import Settings
from podcast_rag.errors import PodcastRagError
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.verification.core import verify_study_guide


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag verification",
        description="Verify a study guide against current retrieved transcript chunks.",
    )
    parser.add_argument("--db", type=Path, help="SQLite ledger path")
    parser.add_argument("--guide", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        with Ledger(args.db or settings.database_path, readonly=True) as ledger:
            guide = verify_study_guide(ledger, args.guide)
    except (OSError, PodcastRagError, ValueError, sqlite3.Error) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "valid": True,
                "episode_guid": guide.episode_guid,
                "transcript_sha256": guide.transcript_sha256,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0
