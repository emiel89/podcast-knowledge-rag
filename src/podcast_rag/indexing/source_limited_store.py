import json
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import cast

from podcast_rag.contracts import SourceLimitedChunk, SourceLimitedDocument
from podcast_rag.indexing.embeddings import Embedder
from podcast_rag.ingestion.source_limited import chunk_source_limited

TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class StoredSourceLimitedChunk:
    chunk: SourceLimitedChunk
    embedding: list[float]


class SourceLimitedStore:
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
                CREATE TABLE IF NOT EXISTS source_limited_documents (
                    local_episode_key TEXT PRIMARY KEY,
                    content_sha256 TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    chunk_max_chars INTEGER NOT NULL,
                    chunk_overlap INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_limited_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    local_episode_key TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    start_ms INTEGER,
                    end_ms INTEGER,
                    speakers_json TEXT NOT NULL,
                    text TEXT NOT NULL,
                    timing_status TEXT NOT NULL,
                    speaker_status TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    UNIQUE (local_episode_key, source_sha256, ordinal),
                    FOREIGN KEY (local_episode_key)
                        REFERENCES source_limited_documents (local_episode_key)
                        ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS source_limited_chunks_fts USING fts5(
                    local_episode_key UNINDEXED,
                    source_sha256 UNINDEXED,
                    chunk_id UNINDEXED,
                    text
                );
                """
            )

    def replace_document(
        self,
        document: SourceLimitedDocument,
        chunks: list[SourceLimitedChunk],
        embedder: Embedder,
        *,
        max_chars: int = 1200,
        overlap: int = 200,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot index an empty source-limited chunk list")
        if any(chunk.local_episode_key != document.local_episode_key for chunk in chunks):
            raise ValueError("All chunks must belong to the source-limited document")
        if any(chunk.source_sha256 != document.content_sha256 for chunk in chunks):
            raise ValueError("All chunks must match the current source hash")
        expected = chunk_source_limited(document, max_chars=max_chars, overlap=overlap)
        if [chunk.model_dump(mode="json") for chunk in chunks] != [
            chunk.model_dump(mode="json") for chunk in expected
        ]:
            raise ValueError("Chunks do not match deterministic source-limited chunking")
        dimensions = self.dimensions
        if dimensions is None:
            raise ValueError("Source-limited store has no embedding dimensions")
        if embedder.dimensions != dimensions:
            raise ValueError("Embedder dimensions do not match the source-limited store")
        embeddings = embedder.embed([chunk.text for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise ValueError("Embedder returned the wrong number of vectors")
        for vector in embeddings:
            if len(vector) != dimensions or not all(math.isfinite(value) for value in vector):
                raise ValueError("Embedder returned an invalid vector")

        with self.connection:
            self.connection.execute(
                "DELETE FROM source_limited_chunks_fts WHERE local_episode_key = ?",
                (document.local_episode_key,),
            )
            self.connection.execute(
                "DELETE FROM source_limited_chunks WHERE local_episode_key = ?",
                (document.local_episode_key,),
            )
            self.connection.execute(
                "DELETE FROM source_limited_documents WHERE local_episode_key = ?",
                (document.local_episode_key,),
            )
            self.connection.execute(
                """
                INSERT INTO source_limited_documents (
                    local_episode_key, content_sha256, document_json,
                    chunk_max_chars, chunk_overlap
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document.local_episode_key,
                    document.content_sha256,
                    document.model_dump_json(),
                    max_chars,
                    overlap,
                ),
            )
            self.connection.executemany(
                """
                INSERT INTO source_limited_chunks (
                    chunk_id, local_episode_key, source_sha256, ordinal,
                    start_ms, end_ms, speakers_json, text,
                    timing_status, speaker_status, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.local_episode_key,
                        chunk.source_sha256,
                        chunk.ordinal,
                        chunk.start_ms,
                        chunk.end_ms,
                        json.dumps(chunk.speakers),
                        chunk.text,
                        chunk.timing_status,
                        chunk.speaker_status,
                        json.dumps(vector),
                    )
                    for chunk, vector in zip(chunks, embeddings, strict=True)
                ],
            )
            self.connection.executemany(
                """
                INSERT INTO source_limited_chunks_fts (
                    local_episode_key, source_sha256, chunk_id, text
                ) VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        chunk.local_episode_key,
                        chunk.source_sha256,
                        chunk.chunk_id,
                        chunk.text,
                    )
                    for chunk in chunks
                ],
            )

    def current_document(
        self,
        local_episode_key: str,
        source_sha256: str,
    ) -> SourceLimitedDocument | None:
        row = self.connection.execute(
            """
            SELECT document_json FROM source_limited_documents
            WHERE local_episode_key = ? AND content_sha256 = ?
            """,
            (local_episode_key, source_sha256),
        ).fetchone()
        if row is None:
            return None
        return SourceLimitedDocument.model_validate_json(row["document_json"])

    @staticmethod
    def _chunk_from_row(row: sqlite3.Row) -> SourceLimitedChunk:
        return SourceLimitedChunk.model_validate(
            {
                "chunk_id": row["chunk_id"],
                "local_episode_key": row["local_episode_key"],
                "source_sha256": row["source_sha256"],
                "ordinal": row["ordinal"],
                "start_ms": row["start_ms"],
                "end_ms": row["end_ms"],
                "speakers": json.loads(row["speakers_json"]),
                "text": row["text"],
                "timing_status": row["timing_status"],
                "speaker_status": row["speaker_status"],
            }
        )

    @staticmethod
    def _stored_from_row(row: sqlite3.Row) -> StoredSourceLimitedChunk:
        return StoredSourceLimitedChunk(
            chunk=SourceLimitedStore._chunk_from_row(row),
            embedding=cast(list[float], json.loads(row["embedding_json"])),
        )

    def current_chunks(
        self,
        local_episode_key: str,
        source_sha256: str,
    ) -> list[StoredSourceLimitedChunk]:
        rows = self.connection.execute(
            """
            SELECT c.* FROM source_limited_chunks c
            JOIN source_limited_documents d
              ON d.local_episode_key = c.local_episode_key
             AND d.content_sha256 = c.source_sha256
            WHERE c.local_episode_key = ? AND d.content_sha256 = ?
            ORDER BY c.ordinal
            """,
            (local_episode_key, source_sha256),
        ).fetchall()
        return [self._stored_from_row(row) for row in rows]

    def current_chunk_metadata(
        self,
        local_episode_key: str,
        source_sha256: str,
    ) -> list[SourceLimitedChunk]:
        rows = self.connection.execute(
            """
            SELECT c.chunk_id, c.local_episode_key, c.source_sha256, c.ordinal,
                   c.start_ms, c.end_ms, c.speakers_json, c.text,
                   c.timing_status, c.speaker_status
            FROM source_limited_chunks c
            JOIN source_limited_documents d
              ON d.local_episode_key = c.local_episode_key
             AND d.content_sha256 = c.source_sha256
            WHERE c.local_episode_key = ? AND d.content_sha256 = ?
            ORDER BY c.ordinal
            """,
            (local_episode_key, source_sha256),
        ).fetchall()
        return [self._chunk_from_row(row) for row in rows]

    def bm25_scores(
        self,
        local_episode_key: str,
        source_sha256: str,
        query: str,
    ) -> dict[str, float]:
        terms = TOKEN_PATTERN.findall(query.casefold())
        if not terms:
            return {}
        match_query = " OR ".join(f'"{term}"' for term in terms)
        rows = self.connection.execute(
            """
            SELECT source_limited_chunks_fts.chunk_id AS chunk_id,
                   bm25(source_limited_chunks_fts) AS score
            FROM source_limited_chunks_fts
            JOIN source_limited_documents d
              ON d.local_episode_key = source_limited_chunks_fts.local_episode_key
             AND d.content_sha256 = source_limited_chunks_fts.source_sha256
            WHERE source_limited_chunks_fts MATCH ?
              AND source_limited_chunks_fts.local_episode_key = ?
              AND d.content_sha256 = ?
            """,
            (match_query, local_episode_key, source_sha256),
        ).fetchall()
        return {row["chunk_id"]: float(row["score"]) for row in rows}
