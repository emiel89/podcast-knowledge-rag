import json
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import cast

from podcast_rag.contracts import Chunk, EpisodeRef
from podcast_rag.indexing.embeddings import Embedder

TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class StoredChunk:
    chunk: Chunk
    embedding: list[float]


class IndexStore:
    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        dimensions: int | None = None,
        initialize: bool = True,
    ) -> None:
        if dimensions is not None and dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.connection = connection
        self.dimensions = dimensions
        if initialize:
            self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    feed_url TEXT NOT NULL,
                    episode_guid TEXT NOT NULL,
                    transcript_sha256 TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    speakers_json TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    UNIQUE (feed_url, episode_guid, transcript_sha256, ordinal),
                    FOREIGN KEY (feed_url, episode_guid)
                        REFERENCES episodes (feed_url, guid) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    feed_url UNINDEXED,
                    episode_guid UNINDEXED,
                    transcript_sha256 UNINDEXED,
                    chunk_id UNINDEXED,
                    text
                );
                """
            )

    def replace_chunks(
        self,
        episode: EpisodeRef,
        chunks: list[Chunk],
        embedder: Embedder,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty chunk list")
        feed_url = str(episode.feed_url)
        transcript_hashes = {chunk.transcript_sha256 for chunk in chunks}
        if len(transcript_hashes) != 1 or any(
            chunk.episode_guid != episode.guid or str(chunk.feed_url) != feed_url
            for chunk in chunks
        ):
            raise ValueError("All chunks must belong to the same episode and transcript")
        dimensions = self.dimensions
        if dimensions is None:
            raise ValueError("Index store has no embedding dimensions")
        if embedder.dimensions != dimensions:
            raise ValueError("Embedder dimensions do not match the index")

        embeddings = embedder.embed([chunk.text for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise ValueError("Embedder returned the wrong number of vectors")
        for vector in embeddings:
            if len(vector) != dimensions or not all(math.isfinite(value) for value in vector):
                raise ValueError("Embedder returned an invalid vector")

        with self.connection:
            self.connection.execute(
                "DELETE FROM chunks_fts WHERE feed_url = ? AND episode_guid = ?",
                (feed_url, episode.guid),
            )
            self.connection.execute(
                "DELETE FROM chunks WHERE feed_url = ? AND episode_guid = ?",
                (feed_url, episode.guid),
            )
            self.connection.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, feed_url, episode_guid, transcript_sha256, ordinal,
                    start_ms, end_ms, speakers_json, text, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        feed_url,
                        episode.guid,
                        chunk.transcript_sha256,
                        chunk.ordinal,
                        chunk.start_ms,
                        chunk.end_ms,
                        json.dumps(chunk.speakers),
                        chunk.text,
                        json.dumps(vector),
                    )
                    for chunk, vector in zip(chunks, embeddings, strict=True)
                ],
            )
            self.connection.executemany(
                """
                INSERT INTO chunks_fts (
                    feed_url, episode_guid, transcript_sha256, chunk_id, text
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        feed_url,
                        episode.guid,
                        chunk.transcript_sha256,
                        chunk.chunk_id,
                        chunk.text,
                    )
                    for chunk in chunks
                ],
            )

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> Chunk:
        return Chunk.model_validate(
            {
                "chunk_id": row["chunk_id"],
                "episode_guid": row["episode_guid"],
                "feed_url": row["feed_url"],
                "transcript_sha256": row["transcript_sha256"],
                "ordinal": row["ordinal"],
                "start_ms": row["start_ms"],
                "end_ms": row["end_ms"],
                "speakers": json.loads(row["speakers_json"]),
                "text": row["text"],
            }
        )

    @staticmethod
    def _stored_from_row(row: sqlite3.Row) -> StoredChunk:
        return StoredChunk(
            chunk=IndexStore._chunk_from_row(row),
            embedding=cast(list[float], json.loads(row["embedding_json"])),
        )

    def current_chunks(self, feed_url: str, episode_guid: str) -> list[StoredChunk]:
        rows = self.connection.execute(
            """
            SELECT c.* FROM chunks c
            JOIN episodes e
              ON e.feed_url = c.feed_url
             AND e.guid = c.episode_guid
             AND e.transcript_sha256 = c.transcript_sha256
            WHERE c.feed_url = ? AND c.episode_guid = ?
              AND e.status IN ('indexed', 'generated')
            ORDER BY c.ordinal
            """,
            (feed_url, episode_guid),
        ).fetchall()
        return [self._stored_from_row(row) for row in rows]

    def current_chunk_metadata(self, feed_url: str, episode_guid: str) -> list[Chunk]:
        rows = self.connection.execute(
            """
            SELECT c.chunk_id, c.episode_guid, c.feed_url, c.transcript_sha256,
                   c.ordinal, c.start_ms, c.end_ms, c.speakers_json, c.text
            FROM chunks c
            JOIN episodes e
              ON e.feed_url = c.feed_url
             AND e.guid = c.episode_guid
             AND e.transcript_sha256 = c.transcript_sha256
            WHERE c.feed_url = ? AND c.episode_guid = ?
              AND e.status IN ('indexed', 'generated')
            ORDER BY c.ordinal
            """,
            (feed_url, episode_guid),
        ).fetchall()
        return [self._chunk_from_row(row) for row in rows]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        row = self.connection.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        return self._chunk_from_row(row) if row is not None else None

    def bm25_scores(
        self,
        feed_url: str,
        episode_guid: str,
        query: str,
    ) -> dict[str, float]:
        terms = TOKEN_PATTERN.findall(query.casefold())
        if not terms:
            return {}
        match_query = " OR ".join(f'"{term}"' for term in terms)
        rows = self.connection.execute(
            """
            SELECT chunks_fts.chunk_id AS chunk_id, bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN episodes e
              ON e.feed_url = chunks_fts.feed_url
             AND e.guid = chunks_fts.episode_guid
             AND e.transcript_sha256 = chunks_fts.transcript_sha256
            WHERE chunks_fts MATCH ?
              AND chunks_fts.feed_url = ?
              AND chunks_fts.episode_guid = ?
              AND e.status IN ('indexed', 'generated')
            """,
            (match_query, feed_url, episode_guid),
        ).fetchall()
        return {row["chunk_id"]: float(row["score"]) for row in rows}
