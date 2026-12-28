from pathlib import Path

import pytest

from podcast_rag.errors import ContextBudgetError
from podcast_rag.generation.grounding import cited_items
from podcast_rag.generation.pipeline import (
    plan_full_context,
    prepare_full_context,
    run_generation,
)
from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.smoke import build_smoke_fixture
from tests.grounding_helpers import make_final_guide
from tests.test_generation_pipeline import FakeGenerationClient


def test_plan_and_prepare_full_context_include_all_current_chunks(
    tmp_path: Path,
) -> None:
    episode, document = build_smoke_fixture(24)
    embedder = HashingEmbedder(dimensions=64)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)

        selection = plan_full_context(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            topics=None,
            max_context_chars=120_000,
        )
        prepared = prepare_full_context(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            topics=None,
            max_context_chars=120_000,
        )

    chunks = chunk_transcript(episode, document)
    assert selection.within_budget is True
    assert [item.chunk.chunk_id for item in prepared] == [chunk.chunk_id for chunk in chunks]
    assert all(
        item.vector_score == 0 and item.bm25_score == 0 and item.hybrid_score == 0
        for item in prepared
    )


def test_full_context_overflow_plan_and_preflight(tmp_path: Path) -> None:
    episode, document = build_smoke_fixture(24)
    embedder = HashingEmbedder(dimensions=64)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)

        selection = plan_full_context(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            topics=None,
            max_context_chars=1,
        )
        with pytest.raises(ContextBudgetError, match="CONTEXT_BUDGET_EXCEEDED"):
            prepare_full_context(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                topics=None,
                max_context_chars=1,
            )

    assert selection.within_budget is False
    assert len(selection.missing_chunk_ids) == len(chunk_transcript(episode, document))


def test_full_context_budget_includes_expected_abstention_topics(tmp_path: Path) -> None:
    episode, document = build_smoke_fixture(24)
    embedder = HashingEmbedder(dimensions=64)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)
        baseline = plan_full_context(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            topics=None,
            max_context_chars=120_000,
        )
        with_abstention = plan_full_context(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            topics=None,
            max_context_chars=120_000,
            expected_abstention_topics=["Launch code"],
        )

        assert with_abstention.fixed_prompt_characters > baseline.fixed_prompt_characters
        with pytest.raises(ContextBudgetError, match="CONTEXT_BUDGET_EXCEEDED"):
            prepare_full_context(
                ledger,
                feed_url=str(episode.feed_url),
                episode_guid=episode.guid,
                topics=None,
                max_context_chars=baseline.total_prompt_characters,
                expected_abstention_topics=["Launch code"],
            )


def test_generation_uses_prepared_full_context(tmp_path: Path) -> None:
    episode, document = build_smoke_fixture(24)
    chunks = chunk_transcript(episode, document)
    guide = make_final_guide(chunks[0], episode)
    for _, _, citations in cited_items(guide):
        for citation in citations:
            citation.start_ms = chunks[0].start_ms
            citation.end_ms = chunks[0].end_ms
    client = FakeGenerationClient([guide.model_dump_json()])
    embedder = HashingEmbedder(dimensions=64)

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)
        prepared = prepare_full_context(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            topics=None,
            max_context_chars=120_000,
        )
        result = run_generation(
            ledger,
            feed_url=str(episode.feed_url),
            episode_guid=episode.guid,
            client=client,
            output_dir=tmp_path / "out",
            embedder=embedder,
            prepared_retrieved=prepared,
            max_attempts=1,
        )

    assert result.attempts == 1
    assert chunks[-1].text in client.calls[0][1]
    assert document.sha256 in client.calls[0][1]
