import argparse
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import cast

COMMAND_MODULES = {
    "ingestion": "podcast_rag.ingestion",
    "discovery": "podcast_rag.ingestion.discovery",
    "indexing": "podcast_rag.indexing",
    "retrieval": "podcast_rag.retrieval",
    "generation": "podcast_rag.generation",
    "evaluation": "podcast_rag.evaluation",
    "verification": "podcast_rag.verification",
    "golden-set": "podcast_rag.verification.golden_sets",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="podcast-rag",
        description="Build strictly grounded study materials from podcast transcripts.",
    )
    parser.add_argument("command", choices=COMMAND_MODULES)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    module = import_module(COMMAND_MODULES[args.command])
    stage_main = cast(Callable[[Sequence[str]], int], module.main)
    return stage_main(args.arguments)
