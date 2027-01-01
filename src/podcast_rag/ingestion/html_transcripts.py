import hashlib
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import urljoin, urlsplit

from pydantic import HttpUrl, ValidationError

from podcast_rag.contracts import (
    HtmlParseReport,
    HtmlTranscriptResult,
    HtmlTranscriptSegment,
    TxtSpeakerStatus,
    TxtTimingStatus,
)
from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.txt_layouts import clock_milliseconds

ROW_ID_PATTERN = re.compile(r"transcription-(\d+)")
RATIO_PATTERN = re.compile(r"^(\d+:\d{2}(?::\d{2})?)\s*/\s*(\d+:\d{2}(?::\d{2})?)$")
ISO_DURATION_PATTERN = re.compile(
    r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$",
    re.IGNORECASE,
)
ACTIVE_TAGS = {"script", "style", "iframe", "object", "embed", "template", "svg", "math"}
VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
JSON_SCRIPT_TYPES = {"application/ld+json", "application/json"}
ROW_NESTED_TAGS = {
    "a",
    "b",
    "br",
    "code",
    "div",
    "em",
    "i",
    "mark",
    "p",
    "small",
    "span",
    "strong",
    "sub",
    "sup",
    "u",
}
CaptureKind = Literal["timestamp", "text", "speaker"]


def _normalized(value: str) -> str:
    return " ".join(value.split())


def _attributes(attrs: list[tuple[str, str | None]]) -> dict[str, str | None]:
    return {key.casefold(): value for key, value in attrs}


def _classes(attrs: dict[str, str | None]) -> list[str]:
    return (attrs.get("class") or "").casefold().split()


def _validate_no_active_attributes(attrs: dict[str, str | None]) -> None:
    for key, value in attrs.items():
        if key.startswith("on"):
            raise InputFormatError(
                "Active event-handler attributes are not allowed in transcript HTML"
            )
        if value and "javascript:" in value.casefold():
            raise InputFormatError("Active javascript URLs are not allowed in transcript HTML")


def _http_url(raw_value: str, *, base_url: str | None = None) -> HttpUrl:
    candidate = urljoin(base_url, raw_value.strip()) if base_url else raw_value.strip()
    try:
        parsed = urlsplit(candidate)
        if parsed.scheme.casefold() not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must use HTTP or HTTPS")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URL must not contain credentials")
        return HttpUrl(candidate)
    except (ValueError, ValidationError) as exc:
        raise InputFormatError("Invalid or unsafe HTML metadata URL") from exc


def _duration_from_iso(raw_value: str) -> int:
    match = ISO_DURATION_PATTERN.fullmatch(raw_value.strip())
    if match is None or not any(match.groups()):
        raise InputFormatError("Invalid HTML duration")
    hours, minutes, seconds = match.groups()
    return int((int(hours or 0) * 3600 + int(minutes or 0)) * 1000 + float(seconds or 0) * 1000)


def _duration_value(raw_value: str, *, numeric_seconds: bool = False) -> int:
    value = raw_value.strip()
    if numeric_seconds and re.fullmatch(r"\d+(?:\.\d+)?", value):
        milliseconds = int(round(float(value) * 1000))
    elif value.casefold().startswith("pt"):
        milliseconds = _duration_from_iso(value)
    else:
        milliseconds = clock_milliseconds(value)
    if milliseconds <= 0:
        raise InputFormatError("HTML duration must be positive")
    return milliseconds


@dataclass(slots=True)
class _Capture:
    kind: CaptureKind
    tag: str
    depth: int
    parts: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _RowBuilder:
    chunk_index: int
    speaker: str | None = None
    timestamp: str | None = None
    text: str | None = None
    speaker_text: str | None = None
    start_ms: int | None = None
    unexpected_text: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _DurationCapture:
    tag: str
    explicit_duration: bool
    parts: list[str] = field(default_factory=list)


class _EvidenceHTMLParser(HTMLParser):
    def __init__(self, *, source_url: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self.source_url = source_url
        self.rows: list[_RowBuilder] = []
        self.title_values: list[str] = []
        self.document_title_values: list[str] = []
        self.canonical_values: list[str] = []
        self.guid_values: list[str] = []
        self.duration_values: list[int] = []
        self._row: _RowBuilder | None = None
        self._row_stack: list[str] = []
        self._capture: _Capture | None = None
        self._in_title = False
        self._title_parts: list[str] = []
        self._duration_capture: _DurationCapture | None = None
        self._in_script = False
        self._script_type = ""
        self._script_parts: list[str] = []
        self._suppressed_tag: str | None = None
        self._suppressed_depth = 0

    def _set_single(self, values: list[str], value: str, label: str) -> None:
        normalized = _normalized(value)
        if not normalized:
            raise InputFormatError(f"HTML {label} must not be empty")
        if normalized not in values:
            values.append(normalized)
        if len(values) > 1:
            raise InputFormatError(f"Conflicting HTML {label} values")

    def _add_duration(self, value: int) -> None:
        if value not in self.duration_values:
            self.duration_values.append(value)
        if len(self.duration_values) > 1:
            raise InputFormatError("Conflicting HTML duration values")

    def _set_speaker(self, value: str | None) -> None:
        if self._row is None:
            return
        if value is None or not _normalized(value):
            raise InputFormatError("HTML transcript speaker must not be empty")
        speaker = _normalized(value)
        if self._row.speaker is not None and self._row.speaker != speaker:
            raise InputFormatError("Conflicting HTML transcript speaker labels")
        self._row.speaker = speaker

    def _start_row(self, tag: str, attrs: dict[str, str | None], chunk_index: int) -> None:
        if tag in VOID_TAGS:
            raise InputFormatError("HTML transcript row must be a container element")
        if chunk_index != len(self.rows):
            raise InputFormatError("HTML transcript row indices must be sequential from zero")
        _validate_no_active_attributes(attrs)
        self._row = _RowBuilder(chunk_index=chunk_index)
        self._row_stack = [tag]
        speaker = attrs.get("data-speaker") or attrs.get("data-speaker-name")
        if speaker is not None:
            self._set_speaker(speaker)
        if attrs.get("data-episode-guid") is not None:
            self._set_single(
                self.guid_values,
                attrs.get("data-episode-guid") or "",
                "episode GUID",
            )
        if "data-chunk-index" in attrs:
            raise InputFormatError("HTML transcript row cannot also be a text chunk")

    def _start_capture(self, kind: CaptureKind, tag: str) -> None:
        if self._capture is not None:
            raise InputFormatError("Nested HTML transcript captures are not supported")
        self._capture = _Capture(kind=kind, tag=tag, depth=len(self._row_stack))

    def _start_row_tag(self, tag: str, attrs: dict[str, str | None]) -> None:
        _validate_no_active_attributes(attrs)
        if tag in ACTIVE_TAGS:
            raise InputFormatError("Active content is not allowed inside HTML transcript rows")
        if tag not in ROW_NESTED_TAGS:
            raise InputFormatError("Unrecognized element inside HTML transcript row")
        if attrs.get("data-episode-guid") is not None:
            self._set_single(
                self.guid_values,
                attrs.get("data-episode-guid") or "",
                "episode GUID",
            )
        if self._row is None:
            return
        if tag not in VOID_TAGS:
            self._row_stack.append(tag)
        if self._capture is not None:
            if "data-chunk-index" in attrs or any(
                class_name.startswith(("timestamp-", "speaker-")) for class_name in _classes(attrs)
            ):
                raise InputFormatError("Nested HTML transcript captures are not supported")
            return
        speaker = attrs.get("data-speaker") or attrs.get("data-speaker-name")
        if speaker is not None:
            self._set_speaker(speaker)
        classes = _classes(attrs)
        is_timestamp = any(
            class_name == "timestamp" or class_name.startswith("timestamp-")
            for class_name in classes
        )
        is_speaker = any(
            class_name == "speaker" or class_name.startswith("speaker-") for class_name in classes
        )
        is_text = "data-chunk-index" in attrs
        if sum((is_timestamp, is_speaker, is_text)) > 1:
            raise InputFormatError("HTML transcript row roles must be separate elements")
        if is_timestamp:
            if self._row.timestamp is not None:
                raise InputFormatError("HTML transcript row has multiple timestamps")
            self._start_capture("timestamp", tag)
        elif is_speaker:
            self._start_capture("speaker", tag)
        elif is_text:
            if self._row.text is not None:
                raise InputFormatError("HTML transcript row has multiple text chunks")
            raw_index = attrs.get("data-chunk-index")
            try:
                chunk_index = int(raw_index or "")
            except ValueError as exc:
                raise InputFormatError("Invalid HTML transcript chunk index") from exc
            if chunk_index != self._row.chunk_index:
                raise InputFormatError("HTML transcript chunk index does not match its row")
            self._start_capture("text", tag)

    def _finish_capture(self) -> None:
        capture = self._capture
        row = self._row
        if capture is None or row is None:
            return
        value = _normalized("".join(capture.parts))
        if capture.kind == "timestamp":
            if not value:
                raise InputFormatError("HTML transcript timestamp must not be empty")
            row.timestamp = value
            row.start_ms = clock_milliseconds(value)
        elif capture.kind == "text":
            if not value:
                raise InputFormatError("HTML transcript text must not be empty")
            row.text = value
        else:
            self._set_speaker(value)
            row.speaker_text = value
        self._capture = None

    def _finish_row(self) -> None:
        row = self._row
        if row is None:
            return
        if self._capture is not None:
            raise InputFormatError("HTML transcript capture is not closed")
        if row.unexpected_text:
            raise InputFormatError("Unrecognized visible content inside HTML transcript row")
        if row.text is None:
            raise InputFormatError("HTML transcript row is missing its text chunk")
        if row.speaker_text is not None:
            self._set_speaker(row.speaker_text)
        self.rows.append(row)
        self._row = None
        self._row_stack = []

    def _start_metadata(self, tag: str, attrs: dict[str, str | None]) -> None:
        if tag == "title":
            self._in_title = True
            self._title_parts = []
            return
        if tag == "meta":
            _validate_no_active_attributes(attrs)
            key = (attrs.get("property") or attrs.get("name") or "").casefold()
            content = attrs.get("content")
            if key in {"og:title", "twitter:title"}:
                self._set_single(self.title_values, content or "", "title")
            elif key in {"podcast:episode:guid", "episode-guid", "episode_guid"}:
                self._set_single(self.guid_values, content or "", "episode GUID")
            elif key in {"duration", "og:video:duration", "video:duration"}:
                self._add_duration(_duration_value(content or "", numeric_seconds=True))
            elif key in {"og:url"}:
                canonical = str(_http_url(content or "", base_url=self.source_url))
                self._set_single(self.canonical_values, canonical, "canonical URL")
            return
        if tag == "link" and "canonical" in (attrs.get("rel") or "").casefold().split():
            _validate_no_active_attributes(attrs)
            canonical = str(_http_url(attrs.get("href") or "", base_url=self.source_url))
            self._set_single(self.canonical_values, canonical, "canonical URL")
            return
        if attrs.get("data-episode-guid") is not None:
            _validate_no_active_attributes(attrs)
            self._set_single(
                self.guid_values,
                attrs.get("data-episode-guid") or "",
                "episode GUID",
            )
        for key in ("data-duration-ms", "data-duration"):
            raw_value = attrs.get(key)
            if raw_value is None:
                continue
            _validate_no_active_attributes(attrs)
            if key == "data-duration-ms":
                try:
                    value = int(raw_value)
                except ValueError as exc:
                    raise InputFormatError("Invalid HTML duration milliseconds") from exc
                if value <= 0:
                    raise InputFormatError("HTML duration must be positive")
                self._add_duration(value)
            else:
                self._add_duration(_duration_value(raw_value, numeric_seconds=True))
        datetime_value = attrs.get("datetime") or ""
        if tag == "time" and (
            datetime_value.casefold().startswith("pt")
            or re.fullmatch(r"\d+:\d{2}(?::\d{2})?", datetime_value.strip())
        ):
            _validate_no_active_attributes(attrs)
            self._add_duration(_duration_value(datetime_value, numeric_seconds=True))
        classes = _classes(attrs)
        explicit_duration = any(
            class_name == "duration" or class_name.startswith("duration-") for class_name in classes
        )
        time_player = any(
            class_name == "time" or class_name.startswith("time-") for class_name in classes
        )
        if (explicit_duration or time_player) and self._duration_capture is None:
            self._duration_capture = _DurationCapture(tag=tag, explicit_duration=explicit_duration)

    def _finish_duration_capture(self, tag: str) -> None:
        capture = self._duration_capture
        if capture is None or capture.tag != tag:
            return
        value = _normalized("".join(capture.parts))
        self._duration_capture = None
        if not value:
            return
        ratio = RATIO_PATTERN.fullmatch(value)
        if ratio is not None:
            self._add_duration(clock_milliseconds(ratio.group(2)))
        elif capture.explicit_duration:
            self._add_duration(_duration_value(value, numeric_seconds=True))

    def _finish_script(self) -> None:
        script_type = self._script_type.casefold()
        raw = "".join(self._script_parts).strip()
        self._in_script = False
        self._script_type = ""
        self._script_parts = []
        if script_type not in JSON_SCRIPT_TYPES:
            return
        if not raw:
            raise InputFormatError("HTML JSON metadata must not be empty")
        try:
            json.loads(raw)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise InputFormatError("Invalid HTML JSON metadata") from exc

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        attributes = _attributes(attrs)
        if self._row is not None:
            self._start_row_tag(tag, attributes)
            return
        if self._in_script:
            return
        if self._suppressed_tag is not None:
            if tag == self._suppressed_tag and tag not in VOID_TAGS:
                self._suppressed_depth += 1
            return
        row_match = ROW_ID_PATTERN.fullmatch(attributes.get("id") or "")
        if row_match is not None:
            if tag in ACTIVE_TAGS:
                raise InputFormatError("Active content cannot be an HTML transcript row")
            self._start_row(tag, attributes, int(row_match.group(1)))
            return
        if tag == "script":
            script_type = (attributes.get("type") or "").split(";", 1)[0].strip().casefold()
            if script_type in JSON_SCRIPT_TYPES:
                self._in_script = True
                self._script_type = script_type
                self._script_parts = []
            else:
                self._suppressed_tag = tag
                self._suppressed_depth = 1
            return
        if tag in ACTIVE_TAGS:
            self._suppressed_tag = tag
            self._suppressed_depth = 1
            return
        self._start_metadata(tag, attributes)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if self._row is not None:
            if tag in VOID_TAGS:
                return
            if not self._row_stack or self._row_stack[-1] != tag:
                raise InputFormatError("Malformed HTML transcript row closing tags")
            if self._capture is not None and self._capture.depth >= len(self._row_stack):
                if self._capture.depth != len(self._row_stack) or self._capture.tag != tag:
                    raise InputFormatError("HTML transcript capture is not closed")
                self._finish_capture()
            self._row_stack.pop()
            if not self._row_stack:
                self._finish_row()
            return
        if self._in_script:
            if tag == "script":
                self._finish_script()
            return
        if self._suppressed_tag is not None:
            if tag == self._suppressed_tag:
                self._suppressed_depth -= 1
                if self._suppressed_depth == 0:
                    self._suppressed_tag = None
            return
        if tag == "title" and self._in_title:
            self._set_single(self.document_title_values, "".join(self._title_parts), "title")
            self._in_title = False
            self._title_parts = []
            return
        self._finish_duration_capture(tag)

    def handle_data(self, data: str) -> None:
        if self._row is not None:
            if self._capture is not None:
                self._capture.parts.append(data)
            elif data.strip():
                self._row.unexpected_text.append(data)
            return
        if self._in_script:
            self._script_parts.append(data)
            return
        if self._suppressed_tag is not None:
            return
        if self._in_title:
            self._title_parts.append(data)
        if self._duration_capture is not None:
            self._duration_capture.parts.append(data)

    def handle_comment(self, data: str) -> None:
        if self._row is not None and data.strip():
            return

    def handle_decl(self, decl: str) -> None:
        if self._row is not None:
            raise InputFormatError("Declarations are not allowed inside HTML transcript rows")

    def unknown_decl(self, data: str) -> None:
        if self._row is not None:
            raise InputFormatError("Unknown declarations are not allowed inside transcript rows")

    def close(self) -> None:
        super().close()
        if self._row is not None or self._row_stack:
            raise InputFormatError("Malformed HTML transcript row is not closed")
        if self._in_script:
            raise InputFormatError("HTML JSON metadata script is not closed")


def _single_value(values: list[str]) -> str | None:
    if not values:
        return None
    if len(values) != 1:
        raise InputFormatError("Conflicting HTML metadata values")
    return values[0]


def _timing_status(segments: list[HtmlTranscriptSegment]) -> TxtTimingStatus:
    timed = [segment for segment in segments if segment.start_ms is not None]
    if not timed:
        return "unavailable"
    if len(timed) != len(segments) or any(segment.end_ms is None for segment in segments):
        return "partial"
    if all(segment.timing == "source" for segment in segments):
        return "exact"
    return "derived"


def _monotonic(segments: list[HtmlTranscriptSegment]) -> bool:
    previous: int | None = None
    for segment in segments:
        if segment.start_ms is None:
            return False
        if previous is not None and segment.start_ms < previous:
            return False
        previous = segment.start_ms
    return True


def parse_html_transcript(
    content: bytes,
    *,
    source_url: str | None = None,
    max_bytes: int = 5_000_000,
) -> HtmlTranscriptResult:
    if not content:
        raise InputFormatError("HTML evidence is empty")
    if isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if len(content) > max_bytes:
        raise InputFormatError(f"HTML evidence exceeds the {max_bytes}-byte limit")
    if b"[content truncated]" in content.lower():
        raise InputFormatError("HTML evidence contains a truncation marker")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputFormatError("HTML evidence must be UTF-8 encoded") from exc
    if not text.strip():
        raise InputFormatError("HTML evidence contains no text")
    validated_source = str(_http_url(source_url)) if source_url is not None else None
    parser = _EvidenceHTMLParser(source_url=validated_source)
    try:
        parser.feed(text)
        parser.close()
    except InputFormatError:
        raise
    except (ValueError, AssertionError, RecursionError) as exc:
        raise InputFormatError("Malformed HTML evidence") from exc
    if not parser.rows:
        raise InputFormatError("HTML evidence contains no explicit transcript rows")

    title = _single_value(parser.title_values) or _single_value(parser.document_title_values)
    canonical_raw = _single_value(parser.canonical_values)
    canonical_url = _http_url(canonical_raw, base_url=validated_source) if canonical_raw else None
    episode_guid = _single_value(parser.guid_values)
    duration_ms = parser.duration_values[0] if parser.duration_values else None
    segments: list[HtmlTranscriptSegment] = []
    duplicate_timestamps: list[int] = []
    for index, row in enumerate(parser.rows):
        start_ms = row.start_ms
        end_ms: int | None = None
        timing: Literal["source", "derived", "unavailable"] = "unavailable"
        if start_ms is not None:
            timing = "derived"
            next_start = parser.rows[index + 1].start_ms if index + 1 < len(parser.rows) else None
            if next_start is not None:
                if next_start < start_ms:
                    raise InputFormatError("HTML transcript timestamps must be monotonic")
                if next_start == start_ms:
                    duplicate_timestamps.append(index)
                end_ms = next_start
            elif duration_ms is not None:
                if duration_ms < start_ms:
                    raise InputFormatError("HTML duration precedes the final transcript row")
                end_ms = duration_ms
        if row.text is None:
            raise InputFormatError("HTML transcript row is missing its text chunk")
        segments.append(
            HtmlTranscriptSegment(
                chunk_index=row.chunk_index,
                start_ms=start_ms,
                end_ms=end_ms,
                speaker=row.speaker,
                text=row.text,
                source_timestamp=row.timestamp,
                timing=timing,
            )
        )
    for earlier, later in zip(segments, segments[1:], strict=False):
        if earlier.start_ms is not None and later.start_ms is not None:
            if later.start_ms < earlier.start_ms:
                raise InputFormatError("HTML transcript timestamps must be monotonic")
    timed_count = sum(segment.start_ms is not None for segment in segments)
    speaker_count = sum(bool(segment.speaker) for segment in segments)
    speaker_status: TxtSpeakerStatus = (
        "labelled" if speaker_count == len(segments) else "unlabelled"
    )
    report = HtmlParseReport(
        sha256=hashlib.sha256(content).hexdigest(),
        byte_count=len(content),
        segment_count=len(segments),
        timed_segment_count=timed_count,
        speaker_labelled_segment_count=speaker_count,
        timing_status=_timing_status(segments),
        speaker_status=speaker_status,
        monotonic=_monotonic(segments),
        content_preserved=True,
        errors=[
            f"Duplicate source timestamp at row {index} has a zero-length derived end"
            for index in duplicate_timestamps
        ],
    )
    return HtmlTranscriptResult(
        report=report,
        segments=segments,
        title=title,
        canonical_url=canonical_url,
        episode_guid=episode_guid,
        duration_ms=duration_ms,
    )
