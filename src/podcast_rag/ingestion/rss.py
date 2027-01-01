import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import urljoin

from pydantic import ValidationError

from podcast_rag.contracts import EpisodeRef, TranscriptRef
from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.xml import child_text, local_name, parse_xml

MIME_FORMATS = {
    "text/srt": "srt",
    "application/srt": "srt",
    "application/x-subrip": "srt",
    "text/vtt": "vtt",
    "text/webvtt": "vtt",
    "application/json": "json",
    "text/json": "json",
    "text/plain": "txt",
    "text/txt": "txt",
    "application/txt": "txt",
}
EXTENSION_FORMATS = {".srt": "srt", ".vtt": "vtt", ".json": "json", ".txt": "txt"}


class TranscriptHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((self._href, "".join(self._text).strip()))
            self._href = None
            self._text = []


def transcript_format(url: str, mime_type: str | None) -> str | None:
    path = url.split("?", 1)[0].split("#", 1)[0].lower()
    extension = next(
        (suffix for suffix in EXTENSION_FORMATS if path.endswith(suffix)),
        None,
    )
    extension_format = EXTENSION_FORMATS.get(extension) if extension else None
    if mime_type is None:
        return extension_format
    normalized_mime = mime_type.split(";", 1)[0].strip().lower()
    if normalized_mime in {"text/plain", "application/octet-stream"} and extension_format:
        return extension_format
    return MIME_FORMATS.get(normalized_mime) or extension_format


def show_note_transcript(html: str, base_url: str) -> TranscriptRef | None:
    parser = TranscriptHTMLParser()
    parser.feed(html)
    for href, text in parser.links:
        if "transcript" not in text.lower():
            continue
        format_name = transcript_format(href, None)
        if format_name is None:
            continue
        try:
            return TranscriptRef.model_validate(
                {
                    "url": urljoin(base_url, href),
                    "format": format_name,
                    "source": "show_notes",
                }
            )
        except ValidationError:
            continue
    return None


def published_datetime(raw_value: str | None) -> datetime | None:
    if raw_value is None:
        return None
    try:
        parsed = parsedate_to_datetime(raw_value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def podcast_transcript(item: ET.Element, base_url: str) -> TranscriptRef | None:
    for element in item.iter():
        if not isinstance(element.tag, str) or local_name(element.tag) != "transcript":
            continue
        raw_url = element.get("url")
        if raw_url is None:
            continue
        format_name = transcript_format(raw_url, element.get("type"))
        if format_name is None:
            continue
        try:
            return TranscriptRef.model_validate(
                {
                    "url": urljoin(base_url, raw_url),
                    "format": format_name,
                    "source": "podcast_ns",
                }
            )
        except ValidationError as exc:
            raise InputFormatError(f"Invalid podcast transcript URL: {raw_url}") from exc
    return None


def podcast_host_names(data: bytes) -> list[str]:
    root = parse_xml(data)
    if local_name(root.tag) != "rss":
        raise InputFormatError("RSS root element must be <rss>")
    hosts: dict[str, str] = {}
    for element in root.iter():
        if not isinstance(element.tag, str) or local_name(element.tag) != "person":
            continue
        if element.get("role", "").strip().casefold() != "host":
            continue
        name = " ".join("".join(element.itertext()).split())
        if not name:
            continue
        if len(name) > 200:
            raise InputFormatError("RSS host name exceeds 200 characters")
        hosts.setdefault(name.casefold(), name)
    return list(hosts.values())


def parse_rss(data: bytes, *, feed_url: str) -> list[EpisodeRef]:
    root = parse_xml(data)
    if local_name(root.tag) != "rss":
        raise InputFormatError("RSS root element must be <rss>")
    channel = next(
        (element for element in root if local_name(element.tag) == "channel"),
        None,
    )
    if channel is None:
        raise InputFormatError("RSS feed is missing its channel")

    episodes: list[EpisodeRef] = []
    for item in channel:
        if local_name(item.tag) != "item":
            continue
        raw_link = child_text(item, "link")
        episode_link = urljoin(feed_url, raw_link) if raw_link else None
        raw_guid = child_text(item, "guid")
        guid = raw_guid or episode_link
        if guid is None:
            continue
        title = child_text(item, "title") or guid
        base_url = episode_link or feed_url
        transcript = podcast_transcript(item, base_url)
        if transcript is None:
            for element in item:
                if local_name(element.tag) in {"description", "encoded"}:
                    transcript = show_note_transcript(element.text or "", base_url)
                    if transcript is not None:
                        break
        try:
            episodes.append(
                EpisodeRef.model_validate(
                    {
                        "guid": guid,
                        "feed_url": feed_url,
                        "title": title,
                        "link": episode_link,
                        "guid_source": "guid" if raw_guid else "link",
                        "published_at": published_datetime(child_text(item, "pubDate")),
                        "transcript": transcript,
                    }
                )
            )
        except ValidationError as exc:
            raise InputFormatError(f"Invalid RSS episode: {guid}") from exc
    return episodes
