import hashlib
from dataclasses import dataclass

from podcast_rag.contracts import Chunk, EpisodeRef, TranscriptDocument, TranscriptSegment


@dataclass(frozen=True, slots=True)
class Piece:
    text: str
    speaker: str | None
    start_ms: int
    end_ms: int


def segment_pieces(
    segment: TranscriptSegment,
    *,
    max_chars: int,
    overlap: int,
) -> list[Piece]:
    cleaned_text = " ".join(segment.text.split())
    if not cleaned_text:
        return []
    text = f"{segment.speaker}: {cleaned_text}" if segment.speaker else cleaned_text
    if len(text) <= max_chars:
        return [
            Piece(
                text=text,
                speaker=segment.speaker,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
            )
        ]

    pieces: list[Piece] = []
    start = 0
    duration = segment.end_ms - segment.start_ms
    while start < len(text):
        end = min(start + max_chars, len(text))
        pieces.append(
            Piece(
                text=text[start:end],
                speaker=segment.speaker,
                start_ms=segment.start_ms + duration * start // len(text),
                end_ms=segment.start_ms + duration * end // len(text),
            )
        )
        if end == len(text):
            break
        start = end - overlap
    return pieces


def chunk_identity(chunk: Chunk) -> str:
    return "\0".join(
        (
            str(chunk.feed_url),
            chunk.episode_guid,
            chunk.transcript_sha256,
            str(chunk.ordinal),
            chunk.text,
        )
    )


def chunk_transcript(
    episode: EpisodeRef,
    document: TranscriptDocument,
    *,
    max_chars: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be nonnegative and smaller than max_chars")
    if episode.guid != document.episode_guid:
        raise ValueError("Transcript episode_guid does not match the episode")

    pieces = [
        piece
        for segment in document.segments
        for piece in segment_pieces(segment, max_chars=max_chars, overlap=overlap)
    ]
    if not pieces:
        raise ValueError("Transcript has no chunkable text")

    groups: list[list[Piece]] = []
    current: list[Piece] = []
    current_length = 0
    for piece in pieces:
        additional_length = len(piece.text) + (1 if current else 0)
        if current and current_length + additional_length > max_chars:
            groups.append(current)
            current = []
            current_length = 0
            additional_length = len(piece.text)
        current.append(piece)
        current_length += additional_length
    if current:
        groups.append(current)

    chunks: list[Chunk] = []
    for group in groups:
        ordinal = len(chunks)
        text = "\n".join(piece.text for piece in group)
        speakers = list(
            dict.fromkeys(piece.speaker for piece in group if piece.speaker is not None)
        )
        chunk = Chunk(
            chunk_id="pending",
            episode_guid=episode.guid,
            feed_url=episode.feed_url,
            transcript_sha256=document.sha256,
            ordinal=ordinal,
            start_ms=group[0].start_ms,
            end_ms=max(piece.end_ms for piece in group),
            speakers=speakers,
            text=text,
        )
        digest = hashlib.sha256(chunk_identity(chunk).encode()).hexdigest()[:24]
        chunks.append(chunk.model_copy(update={"chunk_id": digest}))
    return chunks
