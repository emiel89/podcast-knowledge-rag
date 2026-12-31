import hashlib
import html
import json
import re
from typing import Any

from pydantic import ValidationError

from podcast_rag.contracts import TranscriptDocument, TranscriptRef, TranscriptSegment
from podcast_rag.errors import InputFormatError

TIMESTAMP_PATTERN = re.compile(r"^(?:(\d{2,}):)?(\d{2}):(\d{2})[.,](\d{3})$")
CUE_TIMING_PATTERN = re.compile(r"^\s*(\S+)\s+-->\s+(\S+)(?:\s+.*)?$")
VOICE_PATTERN = re.compile(r"<v(?:\.[^\s>]+)?\s+([^>]+)>", re.IGNORECASE)
TAG_PATTERN = re.compile(r"<[^>]+>")
SPEAKER_PATTERN = re.compile(r"^([^:]{1,100}):\s+(.+)$", re.DOTALL)
CLOCK_PATTERN = re.compile(r"^(?:(\d+):)?(\d+):(\d{2})$")
TIMED_TEXT_MARKER_PATTERN = re.compile(r"^\[[^\]\r\n]{1,100}\](?:\s*\(|\s+\d+:\d{2})")
TIMED_TEXT_PATTERN = re.compile(
    r"^\[([^\]\r\n]{1,100})\]\s*"
    r"\((\d+:\d{2}(?::\d{2})?)\s*-\s*(\d+:\d{2}(?::\d{2})?)\)"
    r"[ \t]*(?:\r?\n)?(.*)$",
    re.DOTALL,
)


def timestamp_milliseconds(raw_value: str) -> int:
    match = TIMESTAMP_PATTERN.fullmatch(raw_value.strip())
    if match is None:
        raise InputFormatError(f"Invalid transcript timestamp: {raw_value}")
    hours_raw, minutes_raw, seconds_raw, milliseconds_raw = match.groups()
    hours = int(hours_raw or 0)
    minutes = int(minutes_raw)
    seconds = int(seconds_raw)
    if minutes >= 60 or seconds >= 60:
        raise InputFormatError(f"Invalid transcript timestamp: {raw_value}")
    return ((hours * 3600 + minutes * 60 + seconds) * 1000) + int(milliseconds_raw)


def speaker_and_text(raw_text: str) -> tuple[str | None, str]:
    text = " ".join(line.strip() for line in raw_text.splitlines()).strip()
    voice_match = VOICE_PATTERN.search(text)
    voice_speaker = voice_match.group(1).strip() if voice_match else None
    text = html.unescape(TAG_PATTERN.sub("", text)).strip()
    speaker_match = SPEAKER_PATTERN.fullmatch(text)
    if speaker_match:
        prefix_speaker, text = speaker_match.groups()
        return voice_speaker or prefix_speaker.strip(), text.strip()
    return voice_speaker, text


def cue_blocks(text: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def parse_cues(text: str, *, vtt: bool) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    for block in cue_blocks(text):
        timing_index = next(
            (index for index, line in enumerate(block) if "-->" in line),
            None,
        )
        if timing_index is None:
            header = block[0].upper()
            if vtt and header.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
                continue
            raise InputFormatError("Transcript cue is missing a timestamp line")
        timing_match = CUE_TIMING_PATTERN.fullmatch(block[timing_index])
        if timing_match is None:
            raise InputFormatError("Invalid transcript cue timing line")
        raw_text = "\n".join(block[timing_index + 1 :])
        speaker, cue_text = speaker_and_text(raw_text)
        if not cue_text:
            raise InputFormatError("Transcript cue is missing text")
        try:
            segments.append(
                TranscriptSegment(
                    start_ms=timestamp_milliseconds(timing_match.group(1)),
                    end_ms=timestamp_milliseconds(timing_match.group(2)),
                    speaker=speaker,
                    text=cue_text,
                )
            )
        except ValidationError as exc:
            raise InputFormatError("Invalid transcript cue") from exc
    if not segments:
        raise InputFormatError("Transcript contains no cues")
    return segments


def json_milliseconds(item: dict[str, Any], kind: str) -> int:
    millisecond_key = f"{kind}_ms"
    if millisecond_key in item:
        value = item[millisecond_key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InputFormatError(f"JSON {millisecond_key} must be numeric")
        return int(value)
    for key in (f"{kind}Time", f"{kind}_time", kind):
        if key in item:
            value = item[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InputFormatError(f"JSON {key} must be numeric")
            return int(round(float(value) * 1000))
    raise InputFormatError(f"JSON segment is missing {kind} time")


def parse_json_segments(text: str) -> list[TranscriptSegment]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputFormatError(f"Invalid JSON transcript: {exc}") from exc
    raw_segments = payload.get("segments") if isinstance(payload, dict) else payload
    if not isinstance(raw_segments, list) or not raw_segments:
        raise InputFormatError("JSON transcript must contain a nonempty segments list")

    segments: list[TranscriptSegment] = []
    for item in raw_segments:
        if not isinstance(item, dict):
            raise InputFormatError("JSON transcript segments must be objects")
        speaker = item.get("speaker")
        cue_text = item.get("text")
        if speaker is not None and not isinstance(speaker, str):
            raise InputFormatError("JSON segment speaker must be a string")
        if not isinstance(cue_text, str) or not cue_text.strip():
            raise InputFormatError("JSON segment text must be a nonempty string")
        try:
            segments.append(
                TranscriptSegment(
                    start_ms=json_milliseconds(item, "start"),
                    end_ms=json_milliseconds(item, "end"),
                    speaker=speaker,
                    text=cue_text.strip(),
                )
            )
        except ValidationError as exc:
            raise InputFormatError("Invalid JSON transcript segment") from exc
    return segments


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


def parse_text_segments(text: str) -> list[TranscriptSegment]:
    paragraphs = re.split(r"\n\s*\n", text.strip())
    if any(TIMED_TEXT_MARKER_PATTERN.match(paragraph.lstrip()) for paragraph in paragraphs):
        return parse_timed_text_segments(paragraphs)
    segments: list[TranscriptSegment] = []
    for paragraph in paragraphs:
        speaker, paragraph_text = speaker_and_text(paragraph)
        if paragraph_text:
            segments.append(
                TranscriptSegment(
                    start_ms=0,
                    end_ms=0,
                    speaker=speaker,
                    text=paragraph_text,
                )
            )
    if not segments:
        raise InputFormatError("Transcript contains no text")
    return segments


def parse_transcript(
    content: bytes,
    *,
    episode_guid: str,
    ref: TranscriptRef,
) -> TranscriptDocument:
    if not content:
        raise InputFormatError("Transcript response is empty")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputFormatError("Transcript must be UTF-8 encoded") from exc

    if ref.format in {"srt", "vtt"}:
        segments = parse_cues(text, vtt=ref.format == "vtt")
    elif ref.format == "json":
        segments = parse_json_segments(text)
    else:
        segments = parse_text_segments(text)
    return TranscriptDocument(
        episode_guid=episode_guid,
        source_url=ref.url,
        sha256=hashlib.sha256(content).hexdigest(),
        segments=segments,
    )
