from pathlib import Path

import pytest

from podcast_rag.errors import InputFormatError
from podcast_rag.ingestion.opml import parse_opml

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_opml_extracts_nested_feeds_and_deduplicates() -> None:
    feeds = parse_opml((FIXTURES / "feeds.opml").read_bytes())

    assert [str(feed.feed_url) for feed in feeds] == [
        "https://example.com/feed.xml",
        "https://example.com/second.xml",
    ]
    assert feeds[0].title == "Example Feed"


def test_parse_opml_rejects_malformed_or_active_xml() -> None:
    with pytest.raises(InputFormatError):
        parse_opml(b"<opml>")

    with pytest.raises(InputFormatError, match="DOCTYPE"):
        parse_opml(b"<!DOCTYPE opml><opml></opml>")


def test_parse_opml_rejects_non_http_feeds() -> None:
    data = b'<opml><body><outline xmlUrl="ftp://example.com/feed" /></body></opml>'

    with pytest.raises(InputFormatError):
        parse_opml(data)
