import hashlib
import math
from pathlib import Path

from podcast_rag.contracts import (
    EpisodeRef,
    RetrievalQuery,
    TranscriptDocument,
    TranscriptRef,
    TranscriptSegment,
)
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.pipeline import run_indexing
from podcast_rag.indexing.store import IndexStore
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.retrieval.hybrid import HybridRetriever


def make_episode(feed_url: str, guid: str = "shared") -> EpisodeRef:
    return EpisodeRef(
        guid=guid,
        feed_url=feed_url,
        title=f"Episode {guid}",
        transcript=TranscriptRef(
            url="https://example.com/transcript.srt",
            format="srt",
            source="podcast_ns",
        ),
    )


def make_document(episode: EpisodeRef, texts: list[str]) -> TranscriptDocument:
    raw = "\n".join(texts).encode()
    return TranscriptDocument(
        episode_guid=episode.guid,
        source_url="https://example.com/transcript.srt",
        sha256=hashlib.sha256(raw).hexdigest(),
        segments=[
            TranscriptSegment(
                start_ms=index * 5_000,
                end_ms=(index + 1) * 5_000,
                speaker="Alice" if index == 0 else "Bob",
                text=text,
            )
            for index, text in enumerate(texts)
        ],
    )


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dimensions=16)

    first = embedder.embed(["Retrieval grounds answers"])[0]
    second = embedder.embed(["Retrieval grounds answers"])[0]
    different = embedder.embed(["Cooking pasta"])[0]

    assert first == second
    assert first != different
    assert len(first) == 16
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0)


def test_indexing_pipeline_and_hybrid_retrieval(tmp_path: Path) -> None:
    episode = make_episode("https://example.com/feed.xml")
    document = make_document(
        episode,
        [
            "Retrieval augmented generation grounds every answer in transcript evidence.",
            "Cooking pasta is discussed as an unrelated example.",
        ],
    )
    embedder = HashingEmbedder(dimensions=32)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        summary = run_indexing(
            ledger,
            embedder=embedder,
            max_chars=100,
            overlap=0,
        )

        assert summary.indexed == 1
        assert summary.chunks >= 2
        assert summary.failed == 0
        entry = ledger.get_entry(str(episode.feed_url), episode.guid)
        assert entry is not None and entry.status == "indexed"

        second = run_indexing(ledger, embedder=embedder, max_chars=100, overlap=0)
        assert second.indexed == 0

        store = IndexStore(ledger.connection, dimensions=32)
        retriever = HybridRetriever(store, embedder, vector_weight=0.5)
        results = retriever.retrieve(
            RetrievalQuery(
                episode_guid=episode.guid,
                query="retrieval grounds transcript evidence",
                top_k=2,
            ),
            feed_url=str(episode.feed_url),
        )
        assert results
        assert "Retrieval" in results[0].chunk.text
        assert all(result.chunk.feed_url == episode.feed_url for result in results)
        assert all(0 <= result.hybrid_score <= 1 for result in results)


def test_retrieval_isolates_feeds_and_excludes_stale_versions(tmp_path: Path) -> None:
    first_episode = make_episode("https://example.com/one.xml")
    second_episode = make_episode("https://example.com/two.xml")
    first_document = make_document(first_episode, ["Retrieval evidence from feed one."])
    second_document = make_document(second_episode, ["Cooking pasta from feed two."])
    embedder = HashingEmbedder(dimensions=32)

    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(first_episode, first_document)
        ledger.save_transcript(second_episode, second_document)
        run_indexing(ledger, embedder=embedder, max_chars=200, overlap=0)
        store = IndexStore(ledger.connection, dimensions=32)
        retriever = HybridRetriever(store, embedder)

        results = retriever.retrieve(
            RetrievalQuery(episode_guid="shared", query="cooking pasta"),
            feed_url=str(second_episode.feed_url),
        )
        assert results
        assert all(result.chunk.feed_url == second_episode.feed_url for result in results)
        assert "Cooking" in results[0].chunk.text

        updated_document = make_document(second_episode, ["Updated quantum indexing details."])
        ledger.save_transcript(second_episode, updated_document)
        assert (
            retriever.retrieve(
                RetrievalQuery(episode_guid="shared", query="cooking"),
                feed_url=str(second_episode.feed_url),
            )
            == []
        )

        run_indexing(ledger, embedder=embedder, max_chars=200, overlap=0)
        updated_results = retriever.retrieve(
            RetrievalQuery(episode_guid="shared", query="quantum"),
            feed_url=str(second_episode.feed_url),
        )
        assert len(updated_results) == 1
        assert "Updated quantum" in updated_results[0].chunk.text


def test_retrieval_sanitizes_fts_query_punctuation(tmp_path: Path) -> None:
    episode = make_episode("https://example.com/feed.xml")
    document = make_document(episode, ["Retrieval evidence with punctuation."])
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)
        retriever = HybridRetriever(
            IndexStore(ledger.connection, dimensions=16),
            embedder,
        )

        results = retriever.retrieve(
            RetrievalQuery(
                episode_guid=episode.guid,
                query='retrieval OR "evidence" ???',
            ),
            feed_url=str(episode.feed_url),
        )
        assert results


def test_current_chunk_metadata_excludes_embeddings(tmp_path: Path) -> None:
    episode = make_episode("https://example.com/feed.xml")
    document = make_document(episode, ["Retrieval evidence without vectors."])
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        ledger.save_transcript(episode, document)
        run_indexing(ledger, embedder=embedder)
        store = IndexStore(ledger.connection, dimensions=16)
        statements: list[str] = []
        ledger.connection.set_trace_callback(statements.append)

        metadata = store.current_chunk_metadata(
            str(episode.feed_url),
            episode.guid,
        )
        ledger.connection.set_trace_callback(None)
        stored = store.current_chunks(str(episode.feed_url), episode.guid)

    assert metadata == [item.chunk for item in stored]
    selects = [statement for statement in statements if statement.lstrip().startswith("SELECT")]
    assert selects
    assert all("embedding_json" not in statement for statement in selects)
