import hashlib
import re
from dataclasses import dataclass

from pydantic import HttpUrl

from podcast_rag.contracts import (
    SOURCE_LIMITED_LOCAL_KEY_PATTERN,
    EpisodeRef,
    SourceLimitedChunk,
    SourceLimitedCompletenessStatus,
    SourceLimitedCoverageStatus,
    SourceLimitedDocument,
    SourceLimitedIdentityStatus,
    SourceLimitedSegment,
    SourceLimitedSpeakerStatus,
    SourceLimitedTimingStatus,
    TxtTiming,
)
from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.txt_layouts import parse_txt_result


@dataclass(frozen=True, slots=True)
class _Piece:
    text: str
    speaker: str | None
    start_ms: int | None
    end_ms: int | None
    timing: TxtTiming


def _normalized_local_key(value: str | None, *, required: bool) -> str | None:
    if value is None:
        if required:
            raise ValueError("local_episode_key is required for user-supplied identity")
        return None
    normalized = value.strip()
    if not normalized or len(normalized) > 128:
        raise ValueError("local_episode_key must contain 1 to 128 characters")
    if re.fullmatch(SOURCE_LIMITED_LOCAL_KEY_PATTERN, normalized) is None:
        raise ValueError("local_episode_key contains unsupported characters")
    return normalized


def _derive_local_episode_key(
    content_sha256: str,
    *,
    local_episode_key: str | None,
    identity_status: SourceLimitedIdentityStatus,
    rss_guid: str | None,
    feed_url: str | None,
) -> str:
    if identity_status == "user_supplied":
        if rss_guid is not None or feed_url is not None:
            raise ValueError("RSS identity fields require rss_verified status")
        key = _normalized_local_key(local_episode_key, required=True)
        if key is None:
            raise ValueError("local_episode_key is required for user-supplied identity")
        return key
    if identity_status == "unverified":
        if rss_guid is not None or feed_url is not None:
            raise ValueError("RSS identity fields require rss_verified status")
        key = _normalized_local_key(local_episode_key, required=False)
        if key is not None:
            return key
        digest = hashlib.sha256(content_sha256.encode()).hexdigest()[:24]
        return f"local-{digest}"
    if local_episode_key is not None or rss_guid is None or feed_url is None:
        raise ValueError("RSS-verified identity requires RSS fields and no local key override")
    normalized_feed = str(HttpUrl(feed_url))
    digest = hashlib.sha256(f"{normalized_feed}\0{rss_guid}".encode()).hexdigest()[:24]
    return f"rss-{digest}"


def _validate_rss_identity(
    *,
    identity_status: SourceLimitedIdentityStatus,
    rss_guid: str | None,
    feed_url: str | None,
    episode_metadata: EpisodeRef | None,
) -> None:
    if identity_status != "rss_verified":
        return
    if episode_metadata is None or rss_guid is None or feed_url is None:
        raise ValueError("RSS-verified identity requires matching RSS episode metadata")
    if rss_guid != episode_metadata.guid or str(HttpUrl(feed_url)) != str(
        episode_metadata.feed_url
    ):
        raise ValueError("RSS identity does not match the supplied episode metadata")


def parse_source_limited_txt(
    content: bytes,
    *,
    local_episode_key: str | None = None,
    identity_status: SourceLimitedIdentityStatus = "unverified",
    rss_guid: str | None = None,
    feed_url: str | None = None,
    episode_metadata: EpisodeRef | None = None,
    source_url: str | None = None,
    expected_duration_ms: int | None = None,
    completeness_status: SourceLimitedCompletenessStatus = "unverified",
    coverage_status: SourceLimitedCoverageStatus = "selective",
    speaker_names: list[str] | None = None,
) -> SourceLimitedDocument:
    _validate_rss_identity(
        identity_status=identity_status,
        rss_guid=rss_guid,
        feed_url=feed_url,
        episode_metadata=episode_metadata,
    )
    result = parse_txt_result(
        content,
        episode_metadata=episode_metadata,
        source_url=source_url,
        expected_duration_ms=expected_duration_ms,
        completeness_status=completeness_status,
        speaker_names=speaker_names,
    )
    if result.report.errors or not result.report.content_preserved:
        details = "; ".join(result.report.errors) or "content preservation failed"
        raise InputFormatError(f"source-limited TXT evidence is invalid: {details}")
    segments = [
        SourceLimitedSegment(
            ordinal=ordinal,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            speaker=segment.speaker,
            text=segment.text,
            timing=segment.timing,
        )
        for ordinal, segment in enumerate(result.segments)
    ]
    labelled = sum(segment.speaker is not None for segment in segments)
    speaker_status: SourceLimitedSpeakerStatus = (
        "unlabelled" if labelled == 0 else "labelled" if labelled == len(segments) else "partial"
    )
    key = _derive_local_episode_key(
        result.report.sha256,
        local_episode_key=local_episode_key,
        identity_status=identity_status,
        rss_guid=rss_guid,
        feed_url=feed_url,
    )
    return SourceLimitedDocument(
        local_episode_key=key,
        content_sha256=result.report.sha256,
        identity_status=identity_status,
        metadata_status=result.report.metadata_status,
        timing_status=result.report.timing_status,
        speaker_status=speaker_status,
        completeness_status=result.report.completeness_status,
        coverage_status=coverage_status,
        layout=result.report.layout,
        source_url=HttpUrl(source_url) if source_url is not None else None,
        episode_title=episode_metadata.title if episode_metadata is not None else None,
        metadata_lines=result.metadata_lines,
        segments=segments,
    )


def _segment_pieces(
    segment: SourceLimitedSegment,
    *,
    max_chars: int,
    overlap: int,
) -> list[_Piece]:
    cleaned_text = " ".join(segment.text.split())
    if not cleaned_text:
        return []
    text = f"{segment.speaker}: {cleaned_text}" if segment.speaker else cleaned_text
    if len(text) <= max_chars:
        return [
            _Piece(
                text=text,
                speaker=segment.speaker,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                timing=segment.timing,
            )
        ]
    pieces: list[_Piece] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        pieces.append(
            _Piece(
                text=text[start:end],
                speaker=segment.speaker,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                timing=segment.timing,
            )
        )
        if end == len(text):
            break
        start = end - overlap
    return pieces


def _piece_timing_status(pieces: list[_Piece]) -> SourceLimitedTimingStatus:
    if all(
        piece.timing == "source" and piece.start_ms is not None and piece.end_ms is not None
        for piece in pieces
    ):
        return "exact"
    if all(piece.start_ms is not None and piece.end_ms is not None for piece in pieces):
        return "derived"
    if all(
        piece.timing == "unavailable" and piece.start_ms is None and piece.end_ms is None
        for piece in pieces
    ):
        return "unavailable"
    return "partial"


def chunk_source_limited(
    document: SourceLimitedDocument,
    *,
    max_chars: int = 1200,
    overlap: int = 200,
) -> list[SourceLimitedChunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be nonnegative and smaller than max_chars")
    pieces = [
        piece
        for segment in document.segments
        for piece in _segment_pieces(segment, max_chars=max_chars, overlap=overlap)
    ]
    if not pieces:
        raise ValueError("source-limited document has no chunkable text")

    groups: list[list[_Piece]] = []
    current: list[_Piece] = []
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

    chunks: list[SourceLimitedChunk] = []
    for group in groups:
        ordinal = len(chunks)
        end_values = [piece.end_ms for piece in group if piece.end_ms is not None]
        start_ms = group[0].start_ms if all(piece.start_ms is not None for piece in group) else None
        end_ms = max(end_values) if len(end_values) == len(group) else None
        labelled = sum(piece.speaker is not None for piece in group)
        speaker_status: SourceLimitedSpeakerStatus = (
            "unlabelled" if labelled == 0 else "labelled" if labelled == len(group) else "partial"
        )
        speakers = list(
            dict.fromkeys(piece.speaker for piece in group if piece.speaker is not None)
        )
        chunk = SourceLimitedChunk(
            chunk_id="pending",
            local_episode_key=document.local_episode_key,
            source_sha256=document.content_sha256,
            ordinal=ordinal,
            start_ms=start_ms,
            end_ms=end_ms,
            speakers=speakers,
            text="\n".join(piece.text for piece in group),
            timing_status=_piece_timing_status(group),
            speaker_status=speaker_status,
        )
        identity = "\0".join(
            (
                document.local_episode_key,
                document.content_sha256,
                str(ordinal),
                chunk.text,
            )
        )
        digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
        chunks.append(chunk.model_copy(update={"chunk_id": digest}))
    return chunks
