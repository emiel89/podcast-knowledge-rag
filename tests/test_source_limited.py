import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from podcast_rag.contracts import (
    EpisodeRef,
    RetrievalQuery,
    SourceLimitedChunk,
    SourceLimitedDocument,
    SourceLimitedRetrievalQuery,
    SourceLimitedSegment,
    TranscriptRef,
)
from podcast_rag.errors import InputFormatError
from podcast_rag.indexing.embeddings import HashingEmbedder
from podcast_rag.indexing.source_limited_store import SourceLimitedStore
from podcast_rag.indexing.store import IndexStore
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.source_limited import (
    chunk_source_limited,
    parse_source_limited_txt,
)
from podcast_rag.retrieval.source_limited import SourceLimitedHybridRetriever


def parse_content(content: str | bytes, **overrides: Any):
    arguments: dict[str, Any] = {
        "local_episode_key": "synthetic-episode",
        "identity_status": "user_supplied",
    }
    arguments.update(overrides)
    data = content.encode() if isinstance(content, str) else content
    return parse_source_limited_txt(data, **arguments)


def test_timed_but_unlabelled_txt_preserves_derived_time_without_speakers() -> None:
    content = "[00:03] First line\n[00:10] Second line\n"

    document = parse_content(content, expected_duration_ms=20_000)

    assert document.profile == "source_limited"
    assert document.local_episode_key == "synthetic-episode"
    assert document.identity_status == "user_supplied"
    assert document.metadata_status == "incomplete"
    assert document.timing_status == "derived"
    assert document.speaker_status == "unlabelled"
    assert document.completeness_status == "unverified"
    assert document.coverage_status == "selective"
    assert document.content_sha256 == hashlib.sha256(content.encode()).hexdigest()
    assert document.content_preserved is True
    assert [segment.ordinal for segment in document.segments] == [0, 1]
    assert [segment.start_ms for segment in document.segments] == [3_000, 10_000]
    assert [segment.end_ms for segment in document.segments] == [10_000, 20_000]
    assert all(segment.speaker is None for segment in document.segments)

    chunks = chunk_source_limited(document, max_chars=100, overlap=0)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.local_episode_key == document.local_episode_key
    assert chunk.source_sha256 == document.content_sha256
    assert chunk.start_ms == 3_000
    assert chunk.end_ms == 20_000
    assert chunk.timing_status == "derived"
    assert chunk.speaker_status == "unlabelled"
    assert chunk.speakers == []
    assert chunk.chunk_id == chunk_source_limited(document, max_chars=100, overlap=0)[0].chunk_id


def test_untimed_plain_txt_uses_null_times_and_deterministic_local_identity() -> None:
    content = "First plain line.\nSecond plain line.\n"
    arguments = {"local_episode_key": None, "identity_status": "unverified"}

    first = parse_content(content, **arguments)
    second = parse_content(content, **arguments)
    different = parse_content("Different plain text.", **arguments)

    assert first.identity_status == "unverified"
    assert first.local_episode_key.startswith("local-")
    assert first.local_episode_key == second.local_episode_key
    assert first.local_episode_key != different.local_episode_key
    assert first.timing_status == "unavailable"
    assert first.speaker_status == "unlabelled"
    assert all(segment.start_ms is None and segment.end_ms is None for segment in first.segments)
    chunks = chunk_source_limited(first, max_chars=80, overlap=0)
    assert all(chunk.start_ms is None and chunk.end_ms is None for chunk in chunks)
    assert all(chunk.timing_status == "unavailable" for chunk in chunks)
    assert first.model_dump_json() == second.model_dump_json()


def test_partial_speakers_are_derived_without_inferring_dialogue_colons() -> None:
    document = parse_content(
        "Alice: Known speaker.\nMallory: Unknown speaker.\nThird line.",
        speaker_names=["Alice"],
    )

    assert document.speaker_status == "partial"
    assert [segment.speaker for segment in document.segments] == ["Alice", None, None]
    assert document.segments[1].text == "Mallory: Unknown speaker."
    assert document.content_preserved is True
    chunks = chunk_source_limited(document, max_chars=50, overlap=0)
    assert any(chunk.speaker_status == "partial" for chunk in chunks)
    assert all(chunk.speaker_status != "labelled" for chunk in chunks)

    dialogue = parse_content("We ask: why is this claim supported?\n")
    assert dialogue.speaker_status == "unlabelled"
    assert dialogue.segments[0].speaker is None
    assert dialogue.segments[0].text == "We ask: why is this claim supported?"


def test_unverified_completeness_cannot_claim_comprehensive_coverage() -> None:
    with pytest.raises(ValueError, match="comprehensive"):
        parse_content(
            "Selective evidence only.",
            completeness_status="unverified",
            coverage_status="comprehensive",
        )

    selective = parse_content("Selective evidence only.", completeness_status="verified")
    assert selective.completeness_status == "verified"
    assert selective.coverage_status == "selective"

    comprehensive = parse_content(
        "Verified complete evidence.",
        completeness_status="verified",
        coverage_status="comprehensive",
    )
    assert comprehensive.coverage_status == "comprehensive"


def test_user_supplied_and_rss_identities_are_explicit() -> None:
    with pytest.raises(ValueError, match="local_episode_key"):
        parse_content("Missing key.", local_episode_key=None, identity_status="user_supplied")

    with pytest.raises(ValueError, match="RSS"):
        parse_content(
            "Unverified RSS claim.",
            identity_status="rss_verified",
            rss_guid="episode-guid",
            feed_url="https://example.com/feed.xml",
        )

    episode = EpisodeRef(
        guid="episode-guid",
        feed_url="https://example.com/feed.xml",
        title="Synthetic episode",
        transcript=TranscriptRef(
            url="https://example.com/transcript.txt",
            format="txt",
            source="show_notes",
        ),
    )
    arguments = {
        "local_episode_key": None,
        "identity_status": "rss_verified",
        "rss_guid": episode.guid,
        "feed_url": str(episode.feed_url),
        "episode_metadata": episode,
        "source_url": "https://example.com/transcript.txt",
    }
    first = parse_content("RSS identified text.", **arguments)
    second = parse_content("RSS identified text.", **arguments)
    assert first.identity_status == "rss_verified"
    assert first.metadata_status == "complete"
    assert first.episode_title == "Synthetic episode"
    assert first.local_episode_key.startswith("rss-")
    assert first.local_episode_key != episode.guid
    assert first.local_episode_key == second.local_episode_key


def test_source_limited_models_reject_placeholder_or_incomplete_exact_timing() -> None:
    with pytest.raises(ValueError, match="unavailable"):
        SourceLimitedSegment(
            ordinal=0,
            start_ms=None,
            end_ms=0,
            speaker=None,
            text="Invalid null timing",
            timing="unavailable",
        )

    with pytest.raises(ValueError, match="unavailable"):
        SourceLimitedChunk(
            chunk_id="placeholder",
            local_episode_key="synthetic-episode",
            source_sha256="0" * 64,
            ordinal=0,
            start_ms=0,
            end_ms=0,
            speakers=[],
            text="Placeholder timestamps are forbidden",
            timing_status="unavailable",
            speaker_status="unlabelled",
        )

    with pytest.raises(ValueError, match="exact"):
        SourceLimitedChunk(
            chunk_id="exact",
            local_episode_key="synthetic-episode",
            source_sha256="0" * 64,
            ordinal=0,
            start_ms=0,
            end_ms=None,
            speakers=[],
            text="Exact timing needs an end",
            timing_status="exact",
            speaker_status="unlabelled",
        )


def test_long_chunks_never_interpolate_or_fabricate_timestamps() -> None:
    untimed = parse_content("abcdefghijklmnopqrstuvwxyz0123456789")
    untimed_chunks = chunk_source_limited(untimed, max_chars=20, overlap=5)
    assert len(untimed_chunks) > 1
    assert all(chunk.start_ms is None and chunk.end_ms is None for chunk in untimed_chunks)
    assert untimed_chunks[0].text[-5:] == untimed_chunks[1].text[:5]

    timed = parse_content("[Alice] (0:00 - 0:10)\nabcdefghijklmnopqrstuvwxyz0123456789")
    timed_chunks = chunk_source_limited(timed, max_chars=20, overlap=5)
    assert len(timed_chunks) > 1
    assert all(chunk.start_ms == 0 and chunk.end_ms == 10_000 for chunk in timed_chunks)
    assert all(chunk.timing_status == "exact" for chunk in timed_chunks)


def test_source_limited_parser_fails_closed_on_truncation_and_bad_time() -> None:
    with pytest.raises(InputFormatError, match="truncation|preserv"):
        parse_content("Partial transcript [content truncated]")

    with pytest.raises(InputFormatError, match="monotonic|increasing"):
        parse_content("[00:10] Late\n[00:03] Early\n")


def test_chunking_rejects_invalid_window_and_is_idempotent() -> None:
    document = parse_content("One\nTwo\nThree\n")
    with pytest.raises(ValueError, match="overlap"):
        chunk_source_limited(document, max_chars=20, overlap=20)

    first = chunk_source_limited(document, max_chars=20, overlap=0)
    second = chunk_source_limited(document, max_chars=20, overlap=0)
    assert [chunk.model_dump_json() for chunk in first] == [
        chunk.model_dump_json() for chunk in second
    ]
    assert [chunk.ordinal for chunk in first] == list(range(len(first)))


def replace_store_document(
    store: SourceLimitedStore,
    document: SourceLimitedDocument,
    embedder: HashingEmbedder,
    *,
    max_chars: int = 100,
) -> list[SourceLimitedChunk]:
    chunks = chunk_source_limited(document, max_chars=max_chars, overlap=0)
    store.replace_document(
        document,
        chunks,
        embedder,
        max_chars=max_chars,
        overlap=0,
    )
    return chunks


def test_source_limited_store_preserves_null_timing_and_is_idempotent(
    tmp_path: Path,
) -> None:
    document = parse_content(
        "First untimed retrieval evidence.\nSecond untimed cooking evidence.\n",
        local_episode_key="plain-episode",
    )
    embedder = HashingEmbedder(dimensions=32)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=32)
        chunks = replace_store_document(store, document, embedder, max_chars=60)
        replace_store_document(store, document, embedder, max_chars=60)

        assert (
            store.current_document(document.local_episode_key, document.content_sha256) == document
        )
        stored = store.current_chunks(document.local_episode_key, document.content_sha256)
        assert [item.chunk for item in stored] == chunks
        assert all(item.chunk.start_ms is None for item in stored)
        assert all(item.chunk.end_ms is None for item in stored)
        counts = {
            "documents": ledger.connection.execute(
                "SELECT COUNT(*) FROM source_limited_documents"
            ).fetchone()[0],
            "chunks": ledger.connection.execute(
                "SELECT COUNT(*) FROM source_limited_chunks"
            ).fetchone()[0],
            "fts": ledger.connection.execute(
                "SELECT COUNT(*) FROM source_limited_chunks_fts"
            ).fetchone()[0],
        }
        assert counts == {
            "documents": 1,
            "chunks": len(chunks),
            "fts": len(chunks),
        }


def test_source_limited_store_preserves_partial_timing(tmp_path: Path) -> None:
    document = parse_content(
        "[00:03] First timed line\n[00:10] Final line without an end\n",
        local_episode_key="partial-time",
    )
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=16)
        chunks = replace_store_document(store, document, embedder, max_chars=200)

        assert document.timing_status == "partial"
        assert len(chunks) == 1
        assert chunks[0].start_ms == 3_000
        assert chunks[0].end_ms is None
        stored = store.current_chunks(document.local_episode_key, document.content_sha256)
        assert stored[0].chunk.start_ms == 3_000
        assert stored[0].chunk.end_ms is None
        assert stored[0].chunk.timing_status == "partial"


def test_source_limited_retrieval_is_deterministic_and_isolated(tmp_path: Path) -> None:
    first = parse_content(
        "Retrieval augmented generation grounds answers in transcript evidence.\n"
        "Cooking pasta is an unrelated example.\n",
        local_episode_key="episode-one",
    )
    second = parse_content(
        "Quantum indexing belongs to another local episode.\n",
        local_episode_key="episode-two",
    )
    embedder = HashingEmbedder(dimensions=32)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=32)
        replace_store_document(store, first, embedder)
        replace_store_document(store, second, embedder)
        retriever = SourceLimitedHybridRetriever(store, embedder, vector_weight=0.5)
        query = SourceLimitedRetrievalQuery(
            local_episode_key=first.local_episode_key,
            source_sha256=first.content_sha256,
            query="retrieval grounds transcript evidence",
            top_k=2,
        )

        results = retriever.retrieve(query)
        repeated = retriever.retrieve(query)

        assert results
        assert "Retrieval" in results[0].chunk.text
        assert all(item.chunk.local_episode_key == first.local_episode_key for item in results)
        assert all(item.chunk.source_sha256 == first.content_sha256 for item in results)
        assert all(0 <= item.hybrid_score <= 1 for item in results)
        assert [item.model_dump_json() for item in results] == [
            item.model_dump_json() for item in repeated
        ]
        assert all(item.chunk.start_ms is None for item in results)


def test_source_limited_retrieval_excludes_stale_hashes(tmp_path: Path) -> None:
    original = parse_content(
        "Original cooking evidence.",
        local_episode_key="versioned-episode",
    )
    updated = parse_content(
        "Updated quantum indexing evidence.",
        local_episode_key="versioned-episode",
    )
    embedder = HashingEmbedder(dimensions=32)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=32)
        replace_store_document(store, original, embedder)
        retriever = SourceLimitedHybridRetriever(store, embedder)
        old_query = SourceLimitedRetrievalQuery(
            local_episode_key=original.local_episode_key,
            source_sha256=original.content_sha256,
            query="cooking",
        )
        assert retriever.retrieve(old_query)

        replace_store_document(store, updated, embedder)

        assert retriever.retrieve(old_query) == []
        assert store.current_chunks(original.local_episode_key, original.content_sha256) == []
        assert store.current_document(original.local_episode_key, original.content_sha256) is None
        new_query = SourceLimitedRetrievalQuery(
            local_episode_key=updated.local_episode_key,
            source_sha256=updated.content_sha256,
            query="quantum",
        )
        results = retriever.retrieve(new_query)
        assert len(results) == 1
        assert "Updated quantum" in results[0].chunk.text


def test_source_limited_store_rejects_stale_or_tampered_chunks_without_replacement(
    tmp_path: Path,
) -> None:
    original = parse_content("Original evidence.", local_episode_key="atomic-episode")
    updated = parse_content("Updated evidence.", local_episode_key="atomic-episode")
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=16)
        original_chunks = replace_store_document(store, original, embedder)

        with pytest.raises(ValueError, match="hash"):
            store.replace_document(updated, original_chunks, embedder, max_chars=100, overlap=0)
        assert (
            store.current_document(original.local_episode_key, original.content_sha256) == original
        )

        updated_chunks = chunk_source_limited(updated, max_chars=100, overlap=0)
        tampered = updated_chunks[0].model_copy(update={"text": "Tampered evidence"})
        with pytest.raises(ValueError, match="deterministic"):
            store.replace_document(updated, [tampered], embedder, max_chars=100, overlap=0)
        assert (
            store.current_document(original.local_episode_key, original.content_sha256) == original
        )
        assert store.current_document(updated.local_episode_key, updated.content_sha256) is None


def test_source_limited_invalid_embedding_preserves_previous_version(tmp_path: Path) -> None:
    original = parse_content("Original valid evidence.", local_episode_key="vector-atomic")
    updated = parse_content("Updated invalid evidence.", local_episode_key="vector-atomic")
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=16)
        replace_store_document(store, original, embedder)
        updated_chunks = chunk_source_limited(updated, max_chars=100, overlap=0)

        def invalid_embed(texts: list[str]) -> list[list[float]]:
            return [[float("nan")] * 16 for _ in texts]

        embedder.embed = invalid_embed
        with pytest.raises(ValueError, match="invalid vector"):
            store.replace_document(updated, updated_chunks, embedder, max_chars=100, overlap=0)

        assert (
            store.current_document(original.local_episode_key, original.content_sha256) == original
        )
        assert store.current_document(updated.local_episode_key, updated.content_sha256) is None


def test_source_limited_store_does_not_modify_strict_tables(tmp_path: Path) -> None:
    document = parse_content("Additive evidence.", local_episode_key="additive-episode")
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        IndexStore(ledger.connection, dimensions=16)
        before = ledger.connection.execute(
            """
            SELECT name, sql FROM sqlite_master
            WHERE name IN ('episodes', 'transcripts', 'chunks', 'chunks_fts')
            ORDER BY name
            """
        ).fetchall()
        store = SourceLimitedStore(ledger.connection, dimensions=16)
        replace_store_document(store, document, embedder)
        after = ledger.connection.execute(
            """
            SELECT name, sql FROM sqlite_master
            WHERE name IN ('episodes', 'transcripts', 'chunks', 'chunks_fts')
            ORDER BY name
            """
        ).fetchall()

        assert [tuple(row) for row in after] == [tuple(row) for row in before]
        assert ledger.connection.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 0
        assert ledger.connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_source_limited_metadata_excludes_embeddings_and_fts_is_sanitized(
    tmp_path: Path,
) -> None:
    document = parse_content(
        "Retrieval evidence with punctuation.",
        local_episode_key="metadata-episode",
    )
    embedder = HashingEmbedder(dimensions=16)
    with Ledger(tmp_path / "ledger.sqlite3") as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=16)
        chunks = replace_store_document(store, document, embedder)
        statements: list[str] = []
        ledger.connection.set_trace_callback(statements.append)
        metadata = store.current_chunk_metadata(
            document.local_episode_key,
            document.content_sha256,
        )
        ledger.connection.set_trace_callback(None)
        retriever = SourceLimitedHybridRetriever(store, embedder)
        results = retriever.retrieve(
            SourceLimitedRetrievalQuery(
                local_episode_key=document.local_episode_key,
                source_sha256=document.content_sha256,
                query='retrieval OR "evidence" ???',
            )
        )

        assert metadata == chunks
        selects = [statement for statement in statements if statement.lstrip().startswith("SELECT")]
        assert selects
        assert all("embedding_json" not in statement for statement in selects)
        assert results


def test_source_limited_readonly_store_retrieves_but_rejects_writes(tmp_path: Path) -> None:
    document = parse_content("Readonly evidence.", local_episode_key="readonly-episode")
    embedder = HashingEmbedder(dimensions=16)
    database = tmp_path / "ledger.sqlite3"
    with Ledger(database) as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=16)
        chunks = replace_store_document(store, document, embedder)

    with Ledger(database, readonly=True) as ledger:
        store = SourceLimitedStore(ledger.connection, dimensions=16, initialize=False)
        retriever = SourceLimitedHybridRetriever(store, embedder)
        results = retriever.retrieve(
            SourceLimitedRetrievalQuery(
                local_episode_key=document.local_episode_key,
                source_sha256=document.content_sha256,
                query="readonly",
            )
        )
        assert results
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            store.replace_document(document, chunks, embedder, max_chars=100, overlap=0)


def test_source_limited_query_rejects_strict_profile_fields() -> None:
    with pytest.raises(ValueError):
        SourceLimitedRetrievalQuery(
            episode_guid="strict-episode",
            source_sha256="0" * 64,
            query="cross profile",
        )
    with pytest.raises(ValueError):
        RetrievalQuery(
            local_episode_key="source-limited-episode",
            query="cross profile",
        )
