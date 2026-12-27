import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Literal, cast

from podcast_rag.contracts import EpisodeRef, TranscriptDocument

EpisodeStatus = Literal[
    "discovered",
    "transcript_found",
    "indexed",
    "generated",
    "skipped_no_transcript",
    "failed",
]


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    episode: EpisodeRef
    status: EpisodeStatus
    transcript_sha256: str | None
    attempt_count: int
    last_error: str | None


@dataclass(frozen=True, slots=True)
class StoredTranscript:
    entry: LedgerEntry
    document: TranscriptDocument

    @property
    def episode(self) -> EpisodeRef:
        return self.entry.episode


class Ledger:
    def __init__(self, database_path: Path, *, readonly: bool = False) -> None:
        if readonly:
            database_uri = f"{database_path.resolve().as_uri()}?mode=ro"
            self.connection = sqlite3.connect(database_uri, uri=True)
        else:
            database_path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(str(database_path))
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        if readonly:
            self.connection.execute("PRAGMA query_only = ON")
        else:
            self.connection.execute("PRAGMA journal_mode = WAL")
            self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    feed_url TEXT NOT NULL,
                    guid TEXT NOT NULL,
                    title TEXT NOT NULL,
                    published_at TEXT,
                    episode_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'discovered', 'transcript_found', 'indexed', 'generated',
                        'skipped_no_transcript', 'failed'
                    )),
                    transcript_url TEXT,
                    transcript_format TEXT,
                    transcript_source TEXT,
                    transcript_sha256 TEXT,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (feed_url, guid)
                );

                CREATE TABLE IF NOT EXISTS transcripts (
                    feed_url TEXT NOT NULL,
                    episode_guid TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    format TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    PRIMARY KEY (feed_url, episode_guid, sha256),
                    FOREIGN KEY (feed_url, episode_guid)
                        REFERENCES episodes (feed_url, guid) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()

    def upsert_episode(self, episode: EpisodeRef) -> None:
        now = self._now()
        transcript = episode.transcript
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO episodes (
                    feed_url, guid, title, published_at, episode_json, status,
                    transcript_url, transcript_format, transcript_source,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'discovered', ?, ?, ?, ?, ?)
                ON CONFLICT (feed_url, guid) DO UPDATE SET
                    title = excluded.title,
                    published_at = excluded.published_at,
                    episode_json = excluded.episode_json,
                    transcript_url = excluded.transcript_url,
                    transcript_format = excluded.transcript_format,
                    transcript_source = excluded.transcript_source,
                    updated_at = excluded.updated_at
                """,
                (
                    str(episode.feed_url),
                    episode.guid,
                    episode.title,
                    episode.published_at.isoformat() if episode.published_at else None,
                    episode.model_dump_json(),
                    str(transcript.url) if transcript else None,
                    transcript.format if transcript else None,
                    transcript.source if transcript else None,
                    now,
                    now,
                ),
            )

    def save_transcript(
        self,
        episode: EpisodeRef,
        document: TranscriptDocument,
    ) -> bool:
        if episode.guid != document.episode_guid:
            raise ValueError("Transcript episode_guid does not match the episode")
        if episode.transcript is None:
            raise ValueError("Episode has no transcript reference")
        self.upsert_episode(episode)
        feed_url = str(episode.feed_url)
        with self.connection:
            row = self.connection.execute(
                "SELECT status, transcript_sha256 FROM episodes WHERE feed_url = ? AND guid = ?",
                (feed_url, episode.guid),
            ).fetchone()
            if row is not None and row["transcript_sha256"] == document.sha256:
                status = (
                    row["status"]
                    if row["status"] in {"indexed", "generated"}
                    else "transcript_found"
                )
                self.connection.execute(
                    """
                    UPDATE episodes
                    SET status = ?, attempt_count = attempt_count + 1,
                        last_error = NULL, updated_at = ?
                    WHERE feed_url = ? AND guid = ?
                    """,
                    (status, self._now(), feed_url, episode.guid),
                )
                return False

            self.connection.execute(
                """
                INSERT INTO transcripts (
                    feed_url, episode_guid, sha256, source_url, format, document_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (feed_url, episode_guid, sha256) DO UPDATE SET
                    source_url = excluded.source_url,
                    format = excluded.format,
                    document_json = excluded.document_json
                """,
                (
                    feed_url,
                    episode.guid,
                    document.sha256,
                    str(document.source_url),
                    episode.transcript.format,
                    document.model_dump_json(),
                ),
            )
            self.connection.execute(
                """
                DELETE FROM transcripts
                WHERE feed_url = ? AND episode_guid = ? AND sha256 != ?
                """,
                (feed_url, episode.guid, document.sha256),
            )
            self.connection.execute(
                """
                UPDATE episodes
                SET status = 'transcript_found', transcript_sha256 = ?,
                    attempt_count = attempt_count + 1, last_error = NULL, updated_at = ?
                WHERE feed_url = ? AND guid = ?
                """,
                (document.sha256, self._now(), feed_url, episode.guid),
            )
        return True

    def record_skipped(self, episode: EpisodeRef, reason: str) -> None:
        self.upsert_episode(episode)
        with self.connection:
            self.connection.execute(
                """
                UPDATE episodes
                SET status = 'skipped_no_transcript', transcript_sha256 = NULL,
                    last_error = ?, updated_at = ?
                WHERE feed_url = ? AND guid = ?
                """,
                (reason, self._now(), str(episode.feed_url), episode.guid),
            )
            self.connection.execute(
                "DELETE FROM transcripts WHERE feed_url = ? AND episode_guid = ?",
                (str(episode.feed_url), episode.guid),
            )

    def record_failure(self, episode: EpisodeRef, reason: str) -> None:
        self.upsert_episode(episode)
        with self.connection:
            self.connection.execute(
                """
                UPDATE episodes
                SET status = 'failed', attempt_count = attempt_count + 1,
                    last_error = ?, updated_at = ?
                WHERE feed_url = ? AND guid = ?
                """,
                (reason[:2000], self._now(), str(episode.feed_url), episode.guid),
            )

    @staticmethod
    def _entry_from_row(row: sqlite3.Row) -> LedgerEntry:
        return LedgerEntry(
            episode=EpisodeRef.model_validate_json(row["episode_json"]),
            status=cast(EpisodeStatus, row["status"]),
            transcript_sha256=row["transcript_sha256"],
            attempt_count=row["attempt_count"],
            last_error=row["last_error"],
        )

    def get_entry(self, feed_url: str, guid: str) -> LedgerEntry | None:
        row = self.connection.execute(
            "SELECT * FROM episodes WHERE feed_url = ? AND guid = ?",
            (feed_url, guid),
        ).fetchone()
        return self._entry_from_row(row) if row is not None else None

    @staticmethod
    def _stored_from_row(row: sqlite3.Row) -> StoredTranscript:
        return StoredTranscript(
            entry=Ledger._entry_from_row(row),
            document=TranscriptDocument.model_validate_json(row["document_json"]),
        )

    def get_transcript(self, feed_url: str, guid: str) -> StoredTranscript | None:
        row = self.connection.execute(
            """
            SELECT e.*, t.document_json
            FROM episodes e
            JOIN transcripts t
              ON t.feed_url = e.feed_url
             AND t.episode_guid = e.guid
             AND t.sha256 = e.transcript_sha256
            WHERE e.feed_url = ? AND e.guid = ?
            """,
            (feed_url, guid),
        ).fetchone()
        return self._stored_from_row(row) if row is not None else None

    def list_transcripts(
        self,
        status: EpisodeStatus | None = None,
    ) -> list[StoredTranscript]:
        query = """
            SELECT e.*, t.document_json
            FROM episodes e
            JOIN transcripts t
              ON t.feed_url = e.feed_url
             AND t.episode_guid = e.guid
             AND t.sha256 = e.transcript_sha256
        """
        parameters: tuple[str, ...] = ()
        if status is not None:
            query += " WHERE e.status = ?"
            parameters = (status,)
        query += " ORDER BY e.feed_url, e.guid"
        rows = self.connection.execute(query, parameters).fetchall()
        return [self._stored_from_row(row) for row in rows]

    def _mark_status(
        self,
        status: Literal["indexed", "generated"],
        feed_url: str,
        guid: str,
        transcript_sha256: str,
    ) -> None:
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE episodes SET status = ?, updated_at = ?
                WHERE feed_url = ? AND guid = ? AND transcript_sha256 = ?
                """,
                (status, self._now(), feed_url, guid, transcript_sha256),
            )
        if cursor.rowcount != 1:
            raise KeyError("Episode or current transcript hash was not found")

    def mark_indexed(
        self,
        feed_url: str,
        guid: str,
        transcript_sha256: str,
    ) -> None:
        self._mark_status("indexed", feed_url, guid, transcript_sha256)

    def mark_generated(
        self,
        feed_url: str,
        guid: str,
        transcript_sha256: str,
    ) -> None:
        self._mark_status("generated", feed_url, guid, transcript_sha256)
