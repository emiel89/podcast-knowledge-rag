import sqlite3
from dataclasses import dataclass, field

from podcast_rag.indexing.chunking import chunk_transcript
from podcast_rag.indexing.embeddings import Embedder, HashingEmbedder
from podcast_rag.indexing.store import IndexStore
from podcast_rag.ingestion.ledger import Ledger
from podcast_rag.ingestion.txt_layouts import require_txt_indexing_eligible


@dataclass(slots=True)
class IndexingSummary:
    indexed: int = 0
    chunks: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


def run_indexing(
    ledger: Ledger,
    *,
    embedder: Embedder | None = None,
    max_chars: int = 1200,
    overlap: int = 200,
    episode_guid: str | None = None,
) -> IndexingSummary:
    active_embedder = embedder or HashingEmbedder()
    store = IndexStore(ledger.connection, dimensions=active_embedder.dimensions)
    pending = ledger.list_transcripts("transcript_found")
    if episode_guid is not None:
        pending = [stored for stored in pending if stored.episode.guid == episode_guid]

    summary = IndexingSummary()
    for stored in pending:
        episode = stored.episode
        try:
            require_txt_indexing_eligible(stored.document)
            chunks = chunk_transcript(
                episode,
                stored.document,
                max_chars=max_chars,
                overlap=overlap,
            )
            store.replace_chunks(episode, chunks, active_embedder)
            ledger.mark_indexed(
                str(episode.feed_url),
                episode.guid,
                stored.document.sha256,
            )
        except (sqlite3.Error, ValueError, KeyError) as exc:
            ledger.record_failure(episode, str(exc))
            summary.failed += 1
            summary.errors.append(f"{episode.guid}: {exc}")
            continue
        summary.indexed += 1
        summary.chunks += len(chunks)
    return summary
