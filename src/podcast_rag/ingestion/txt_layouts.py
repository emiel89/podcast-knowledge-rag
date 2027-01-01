import hashlib
import html
import re
from dataclasses import dataclass

from pydantic import HttpUrl

from podcast_rag.contracts import (
    EpisodeRef,
    TranscriptDocument,
    TranscriptSegment,
    TxtCompletenessStatus,
    TxtLayout,
    TxtMetadataStatus,
    TxtParseReport,
    TxtParseResult,
    TxtSegment,
    TxtSpeakerStatus,
    TxtTimingStatus,
)
from podcast_rag.errors import GenerationError, InputFormatError

CLOCK_PATTERN = re.compile(r"^(?:(\d+):)?(\d+):(\d{2})$")
TIMED_TEXT_MARKER_PATTERN = re.compile(r"^\[[^\]\r\n]{1,100}\](?:\s*\(|\s+\d+:\d{2})")
TIMED_TEXT_PATTERN = re.compile(
    r"^\[([^\]\r\n]{1,100})\]\s*"
    r"\((\d+:\d{2}(?::\d{2})?)\s*-\s*(\d+:\d{2}(?::\d{2})?)\)"
    r"[ \t]*(?:\r?\n)?(.*)$",
    re.DOTALL,
)
TAG_PATTERN = re.compile(r"<[^>]+>")
SPEAKER_PATTERN = re.compile(r"^([^:]{1,100}):\s+(.+)$", re.DOTALL)
NUMERIC_TXT_MARKER_PATTERN = re.compile(r"^\[(\d+:\d{2}(?::\d{2})?)\]\s*(.*)$")
NUMERIC_TXT_PREFIX_PATTERN = re.compile(r"^\[\d+:\d{2}(?::\d{2})?\]")
YOUTUBE_HEADER_PATTERN = re.compile(r"^\(\d+\)\s+.+\s+-\s+YouTube$", re.IGNORECASE)
TRANSCRIPT_RANGE_PREFIX_PATTERN = re.compile(r"^\[[^\]]+\]\s*\([^)]*\)\s*")


def clock_milliseconds(raw_value: str) -> int:
    match = CLOCK_PATTERN.fullmatch(raw_value.strip())
    if match is None:
        raise InputFormatError(f"Invalid timed TXT timestamp: {raw_value}")
    hours_raw, minutes_raw, seconds_raw = match.groups()
    hours = int(hours_raw or 0)
    minutes = int(minutes_raw)
    seconds = int(seconds_raw)
    if seconds >= 60 or (hours_raw is not None and minutes >= 60):
        raise InputFormatError(f"Invalid timed TXT timestamp: {raw_value}")
    return (hours * 3600 + minutes * 60 + seconds) * 1000


def timed_text_content(raw_text: str) -> str:
    text = " ".join(line.strip() for line in raw_text.splitlines()).strip()
    return html.unescape(TAG_PATTERN.sub("", text)).strip()


def parse_timed_text_segments(paragraphs: list[str]) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    for paragraph in paragraphs:
        candidate = paragraph.strip()
        match = TIMED_TEXT_PATTERN.fullmatch(candidate)
        if match is None:
            if TIMED_TEXT_MARKER_PATTERN.match(candidate):
                raise InputFormatError("Invalid timed TXT marker")
            if not segments:
                raise InputFormatError("Timed TXT continuation appears before the first segment")
            continuation = timed_text_content(paragraph)
            if continuation:
                segments[-1].text = f"{segments[-1].text} {continuation}".strip()
            continue

        speaker, start_raw, end_raw, raw_text = match.groups()
        start_ms = clock_milliseconds(start_raw)
        end_ms = clock_milliseconds(end_raw)
        if end_ms < start_ms:
            raise InputFormatError("Timed TXT segment ends before it starts")
        segment_text = timed_text_content(raw_text)
        if not segment_text:
            raise InputFormatError("Timed TXT segment contains no text")
        segments.append(
            TranscriptSegment(
                start_ms=start_ms,
                end_ms=end_ms,
                speaker=speaker.strip(),
                text=segment_text,
            )
        )
    if not segments:
        raise InputFormatError("Timed TXT transcript contains no segments")
    return segments


def _clean_text(raw_text: str) -> str:
    return timed_text_content(raw_text)


def _split_speaker(
    raw_text: str,
    speaker_names: list[str] | None = None,
) -> tuple[str | None, str]:
    text = _clean_text(raw_text)
    match = SPEAKER_PATTERN.fullmatch(text)
    if match is None:
        return None, text
    speaker, content = match.groups()
    normalized_speaker = speaker.strip().casefold()
    allowed = {name.strip().casefold() for name in speaker_names or []}
    if speaker_names is None or normalized_speaker not in allowed:
        return None, text
    return speaker.strip(), content.strip()


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _decode_content(content: bytes) -> str:
    if not content:
        raise InputFormatError("Transcript response is empty")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputFormatError("Transcript must be UTF-8 encoded") from exc
    if not text.strip():
        raise InputFormatError("Transcript contains no text")
    return text


def _legacy_to_txt_segments(segments: list[TranscriptSegment]) -> list[TxtSegment]:
    return [
        TxtSegment(
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            speaker=segment.speaker,
            text=segment.text,
            timing="source",
        )
        for segment in segments
    ]


def _parse_plain_lines(
    lines: list[str],
    speaker_names: list[str] | None,
) -> tuple[list[TxtSegment], list[str], TxtLayout]:
    nonempty = [line.strip() for line in lines if line.strip()]
    metadata_lines: list[str] = []
    if nonempty and nonempty[0].casefold() == "transcript":
        metadata_lines.append(nonempty.pop(0))
    if not nonempty:
        raise InputFormatError("Transcript contains no text")

    paragraph_count = len(re.split(r"\n\s*\n", "\n".join(nonempty)))
    single_line = len(nonempty) == 1 or (
        len(nonempty) == 2
        and paragraph_count == 1
        and any(not line.strip(" :\t") for line in nonempty)
    )
    if single_line:
        speaker, text = _split_speaker(" ".join(nonempty), speaker_names)
        if not text:
            raise InputFormatError("Transcript contains no text")
        return (
            [
                TxtSegment(
                    start_ms=None,
                    end_ms=None,
                    speaker=speaker,
                    text=text,
                    timing="unavailable",
                )
            ],
            metadata_lines,
            "plain_single_line",
        )

    segments: list[TxtSegment] = []
    for line in nonempty:
        speaker, text = _split_speaker(line, speaker_names)
        if text:
            segments.append(
                TxtSegment(
                    start_ms=None,
                    end_ms=None,
                    speaker=speaker,
                    text=text,
                    timing="unavailable",
                )
            )
    if not segments:
        raise InputFormatError("Transcript contains no text")
    return segments, metadata_lines, "plain_multiline"


@dataclass(slots=True)
class _TimestampedBuilder:
    start_ms: int
    end_ms: int | None
    speaker: str | None
    text: str


def _is_explicit_metadata_header(line: str) -> bool:
    return line.casefold() == "transcript" or YOUTUBE_HEADER_PATTERN.fullmatch(line) is not None


def _parse_timestamped_lines(
    lines: list[str],
    *,
    expected_duration_ms: int | None,
    speaker_names: list[str] | None,
) -> tuple[list[TxtSegment], list[str]]:
    builders: list[_TimestampedBuilder] = []
    metadata_lines: list[str] = []
    preamble_parts: list[str] = []
    current: _TimestampedBuilder | None = None

    def finish_current() -> None:
        nonlocal current
        if current is None:
            return
        if not current.text.strip():
            raise InputFormatError("Timed TXT segment contains no text")
        builders.append(current)
        current = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        match = NUMERIC_TXT_MARKER_PATTERN.fullmatch(line)
        if match is None:
            if current is None:
                if _is_explicit_metadata_header(line):
                    metadata_lines.append(line)
                else:
                    preamble_parts.append(line)
            else:
                continuation = _clean_text(line)
                if continuation:
                    current.text = f"{current.text} {continuation}".strip()
            continue

        start_ms = clock_milliseconds(match.group(1))
        if current is not None:
            if start_ms <= current.start_ms:
                raise InputFormatError("TXT timestamps must be strictly increasing and monotonic")
            current.end_ms = start_ms
            finish_current()
        speaker, text = _split_speaker(match.group(2), speaker_names)
        current = _TimestampedBuilder(
            start_ms=start_ms,
            end_ms=None,
            speaker=speaker,
            text=text,
        )

    finish_current()
    if not builders:
        raise InputFormatError("Timed TXT transcript contains no segments")
    if expected_duration_ms is not None:
        if isinstance(expected_duration_ms, bool) or expected_duration_ms <= 0:
            raise InputFormatError("expected_duration_ms must be positive")
        if expected_duration_ms < builders[-1].start_ms:
            raise InputFormatError("expected_duration_ms precedes the final TXT segment")
        builders[-1].end_ms = expected_duration_ms

    segments = [
        TxtSegment(
            start_ms=builder.start_ms,
            end_ms=builder.end_ms,
            speaker=builder.speaker,
            text=builder.text,
            timing="derived",
        )
        for builder in builders
    ]
    if preamble_parts:
        preamble_text = _normalize(" ".join(_clean_text(part) for part in preamble_parts))
        if not preamble_text:
            raise InputFormatError("Timed TXT preamble contains no text")
        segments.insert(
            0,
            TxtSegment(
                start_ms=None,
                end_ms=None,
                speaker=None,
                text=preamble_text,
                timing="unavailable",
            ),
        )
    return segments, metadata_lines


def _take_metadata_line(line: str, remaining: list[str]) -> bool:
    for index, candidate in enumerate(remaining):
        if line == candidate:
            remaining.pop(index)
            return True
    return False


def _source_content(
    text: str,
    layout: TxtLayout,
    metadata_lines: list[str],
    speaker_names: list[str] | None,
) -> str:
    remaining_metadata = metadata_lines.copy()
    if layout == "transistor_timed":
        parts: list[str] = []
        for paragraph in re.split(r"\n\s*\n", text.strip()):
            candidate = paragraph.strip()
            match = TIMED_TEXT_PATTERN.fullmatch(candidate)
            if match is not None:
                parts.append(timed_text_content(match.group(4)))
            else:
                parts.append(timed_text_content(candidate))
        return _normalize(" ".join(parts))

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if layout == "plain_single_line":
        content_lines = [
            line for line in lines if not _take_metadata_line(line, remaining_metadata)
        ]
        _, content = _split_speaker(" ".join(content_lines), speaker_names)
        return _normalize(content)

    parts = []
    for line in lines:
        if _take_metadata_line(line, remaining_metadata):
            continue
        if layout == "plain_multiline":
            _, content = _split_speaker(line, speaker_names)
        elif layout == "timestamped_lines":
            match = NUMERIC_TXT_MARKER_PATTERN.fullmatch(line)
            if match is not None:
                _, content = _split_speaker(match.group(2), speaker_names)
            else:
                content = _clean_text(line)
        else:
            content = _clean_text(TRANSCRIPT_RANGE_PREFIX_PATTERN.sub("", line))
        if content:
            parts.append(content)
    return _normalize(" ".join(parts))


def _result_content(segments: list[TxtSegment]) -> str:
    return _normalize(" ".join(segment.text for segment in segments))


def _timing_status(layout: TxtLayout, segments: list[TxtSegment]) -> TxtTimingStatus:
    if layout in {"plain_single_line", "plain_multiline"}:
        return "unavailable"
    if any(segment.start_ms is None or segment.end_ms is None for segment in segments):
        return "partial"
    if all(segment.timing == "source" for segment in segments):
        return "exact"
    return "derived"


def _monotonic(segments: list[TxtSegment]) -> bool:
    timed = [segment for segment in segments if segment.start_ms is not None]
    if len(timed) != len(segments) or not timed:
        return False
    for earlier, later in zip(timed, timed[1:], strict=False):
        if earlier.start_ms is None or later.start_ms is None:
            return False
        if later.start_ms < earlier.start_ms:
            return False
    return True


def _metadata_status(
    episode_metadata: EpisodeRef | None,
    source_url: str | None,
) -> TxtMetadataStatus:
    if episode_metadata is None or source_url is None or episode_metadata.transcript is None:
        return "incomplete"
    try:
        actual = str(HttpUrl(source_url))
        expected = str(episode_metadata.transcript.url)
    except ValueError:
        return "incomplete"
    return "complete" if actual == expected else "incomplete"


def _build_result(
    content: bytes,
    text: str,
    *,
    layout: TxtLayout,
    segments: list[TxtSegment],
    metadata_lines: list[str],
    speaker_names: list[str] | None,
    episode_metadata: EpisodeRef | None,
    source_url: str | None,
    completeness_status: TxtCompletenessStatus,
) -> TxtParseResult:
    if completeness_status not in {"verified", "unverified"}:
        raise ValueError("completeness_status must be verified or unverified")
    errors: list[str] = []
    truncated = "[content truncated]" in text.casefold()
    if truncated:
        errors.append("transcript contains a truncation marker")
    content_preserved = _source_content(
        text, layout, metadata_lines, speaker_names
    ) == _result_content(segments)
    if not content_preserved:
        errors.append("TXT content preservation check failed")
    if truncated:
        content_preserved = False
    metadata_status = _metadata_status(episode_metadata, source_url)
    effective_completeness = (
        "unverified" if truncated or not content_preserved else completeness_status
    )
    timing_status = _timing_status(layout, segments)
    monotonic = _monotonic(segments)
    timed_count = sum(segment.start_ms is not None for segment in segments)
    speaker_count = sum(bool(segment.speaker) for segment in segments)
    speaker_status: TxtSpeakerStatus = (
        "labelled" if speaker_count == len(segments) else "unlabelled"
    )
    generation_eligible = (
        not errors
        and content_preserved
        and monotonic
        and metadata_status == "complete"
        and effective_completeness == "verified"
        and timing_status == "exact"
        and speaker_status == "labelled"
        and timed_count == len(segments)
        and speaker_count == len(segments)
    )
    report = TxtParseReport(
        sha256=hashlib.sha256(content).hexdigest(),
        byte_count=len(content),
        layout=layout,
        segment_count=len(segments),
        timed_segment_count=timed_count,
        speaker_labelled_segment_count=speaker_count,
        timing_status=timing_status,
        speaker_status=speaker_status,
        monotonic=monotonic,
        content_preserved=content_preserved,
        metadata_status=metadata_status,
        completeness_status=effective_completeness,
        generation_eligible=generation_eligible,
        errors=errors,
    )
    return TxtParseResult(report=report, segments=segments, metadata_lines=metadata_lines)


def parse_txt_result(
    content: bytes,
    *,
    episode_metadata: EpisodeRef | None = None,
    source_url: str | None = None,
    expected_duration_ms: int | None = None,
    completeness_status: TxtCompletenessStatus = "unverified",
    speaker_names: list[str] | None = None,
) -> TxtParseResult:
    text = _decode_content(content)
    paragraphs = re.split(r"\n\s*\n", text.strip())
    if any(TIMED_TEXT_MARKER_PATTERN.match(paragraph.lstrip()) for paragraph in paragraphs):
        legacy_segments = parse_timed_text_segments(paragraphs)
        return _build_result(
            content,
            text,
            layout="transistor_timed",
            segments=_legacy_to_txt_segments(legacy_segments),
            metadata_lines=[],
            speaker_names=speaker_names,
            episode_metadata=episode_metadata,
            source_url=source_url,
            completeness_status=completeness_status,
        )

    lines = text.splitlines()
    layout: TxtLayout
    if any(NUMERIC_TXT_PREFIX_PATTERN.match(line.lstrip()) for line in lines):
        segments, metadata_lines = _parse_timestamped_lines(
            lines,
            expected_duration_ms=expected_duration_ms,
            speaker_names=speaker_names,
        )
        layout = "timestamped_lines"
    else:
        segments, metadata_lines, layout = _parse_plain_lines(lines, speaker_names)
    return _build_result(
        content,
        text,
        layout=layout,
        segments=segments,
        metadata_lines=metadata_lines,
        speaker_names=speaker_names,
        episode_metadata=episode_metadata,
        source_url=source_url,
        completeness_status=completeness_status,
    )


def txt_indexing_eligible(report: TxtParseReport) -> bool:
    return (
        not report.errors
        and report.content_preserved
        and report.monotonic
        and report.metadata_status == "complete"
        and report.timing_status in {"exact", "derived"}
        and report.timed_segment_count == report.segment_count
    )


def require_txt_indexing_eligible(document: TranscriptDocument) -> None:
    report = document.txt_report
    if report is not None and not txt_indexing_eligible(report):
        raise ValueError(
            "TXT transcript is not eligible for indexing: "
            f"timing={report.timing_status}, metadata={report.metadata_status}, "
            f"content_preserved={report.content_preserved}"
        )


def require_txt_generation_eligible(document: TranscriptDocument) -> None:
    report = document.txt_report
    if report is not None and not report.generation_eligible:
        raise GenerationError(
            "TXT transcript is not eligible for generation: "
            f"timing={report.timing_status}, speakers={report.speaker_status}, "
            f"metadata={report.metadata_status}, completeness={report.completeness_status}"
        )


def txt_document_from_result(
    result: TxtParseResult,
    *,
    episode_guid: str,
    source_url: str,
) -> TranscriptDocument:
    if result.report.metadata_status != "complete":
        raise InputFormatError("strict TXT document requires complete episode metadata")
    if not result.report.content_preserved:
        raise InputFormatError("strict TXT document requires preserved source content")
    segments = [
        TranscriptSegment(
            start_ms=segment.start_ms or 0,
            end_ms=(segment.end_ms if segment.end_ms is not None else segment.start_ms or 0),
            speaker=segment.speaker,
            text=segment.text,
        )
        for segment in result.segments
    ]
    return TranscriptDocument(
        episode_guid=episode_guid,
        source_url=HttpUrl(source_url),
        sha256=result.report.sha256,
        segments=segments,
        txt_report=result.report,
    )
