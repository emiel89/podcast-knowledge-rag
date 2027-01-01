from pydantic import ValidationError

from podcast_rag.contracts import FeedRef
from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.xml import local_name, parse_xml


def parse_opml(data: bytes) -> list[FeedRef]:
    root = parse_xml(data)
    if local_name(root.tag) != "opml":
        raise InputFormatError("OPML root element must be <opml>")

    feeds: list[FeedRef] = []
    seen_urls: set[str] = set()
    for element in root.iter():
        if not isinstance(element.tag, str) or local_name(element.tag) != "outline":
            continue
        raw_url = element.get("xmlUrl")
        if raw_url is None:
            continue
        try:
            feed = FeedRef.model_validate(
                {
                    "feed_url": raw_url.strip(),
                    "title": element.get("title") or element.get("text"),
                }
            )
        except ValidationError as exc:
            raise InputFormatError(f"Invalid OPML feed URL: {raw_url}") from exc
        normalized_url = str(feed.feed_url)
        if normalized_url not in seen_urls:
            seen_urls.add(normalized_url)
            feeds.append(feed)
    return feeds
