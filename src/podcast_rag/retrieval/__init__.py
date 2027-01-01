import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from podcast_rag.config import Settings
from podcast_rag.contracts import RetrievalQuery
from podcast_rag.errors import PodcastRagError
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.store import IndexStore
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.retrieval.hybrid import HybridRetriever


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag retrieval",
        description="Retrieve episode-scoped transcript chunks.",
    )
    parser.add_argument("--db", type=Path, help="SQLite ledger path")
    parser.add_argument("--feed-url", required=True)
    parser.add_argument("--episode-guid", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--embedding-dims", type=int)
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
        embedder = HashingEmbedder(dimensions=dimensions)
        query = RetrievalQuery.model_validate(
            {
                "episode_guid": args.episode_guid,
                "query": args.query,
                "top_k": args.top_k if args.top_k is not None else settings.retrieval_top_k,
            }
        )
        with Ledger(args.db or settings.database_path, readonly=True) as ledger:
            store = IndexStore(
                ledger.connection,
                dimensions=dimensions,
                initialize=False,
            )
            retriever = HybridRetriever(
                store,
                embedder,
                vector_weight=settings.vector_weight,
            )
            results = retriever.retrieve(query, feed_url=args.feed_url)
    except (OSError, PodcastRagError, ValueError, sqlite3.Error) as exc:
        print(f"retrieval failed: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            [result.model_dump(mode="json") for result in results],
            indent=2,
            sort_keys=True,
        )
    )
    return 0
