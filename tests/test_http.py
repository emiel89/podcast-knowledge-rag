import pytest

from podcast_rag.errors import NetworkError
from podcast_rag.ingestion.http import HttpClient, UrllibTransport


class FakeTransport:
    def __init__(self, outcomes: list[bytes | Exception]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str, float, int]] = []

    def get(self, url: str, *, timeout: float, max_bytes: int) -> bytes:
        self.calls.append((url, timeout, max_bytes))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_http_client_retries_retryable_failures_with_backoff() -> None:
    transport = FakeTransport([NetworkError("timeout"), NetworkError("temporary"), b"feed"])
    sleeps: list[float] = []
    client = HttpClient(
        transport=transport,
        max_attempts=3,
        timeout_seconds=2.5,
        max_bytes=1_000,
        sleep=sleeps.append,
    )

    assert client.get("https://example.com/feed.xml") == b"feed"
    assert sleeps == [0.25, 0.5]
    assert transport.calls == [
        ("https://example.com/feed.xml", 2.5, 1_000),
        ("https://example.com/feed.xml", 2.5, 1_000),
        ("https://example.com/feed.xml", 2.5, 1_000),
    ]


def test_http_client_does_not_retry_permanent_failures() -> None:
    transport = FakeTransport([NetworkError("missing", retryable=False)])
    client = HttpClient(transport=transport, max_attempts=3, sleep=lambda _: None)

    with pytest.raises(NetworkError, match="missing"):
        client.get("https://example.com/missing.xml")

    assert len(transport.calls) == 1


def test_http_client_fails_after_attempt_limit() -> None:
    transport = FakeTransport([NetworkError("one"), NetworkError("two")])
    client = HttpClient(transport=transport, max_attempts=2, sleep=lambda _: None)

    with pytest.raises(NetworkError, match="two"):
        client.get("https://example.com/feed.xml")

    assert len(transport.calls) == 2


def test_http_client_rejects_unsafe_urls_before_fetching() -> None:
    transport = FakeTransport([])
    client = HttpClient(transport=transport)

    for url in (
        "file:///etc/passwd",
        "ftp://example.com/feed.xml",
        "https://user:password@example.com/feed.xml",
    ):
        with pytest.raises(NetworkError, match="URL"):
            client.get(url)

    assert transport.calls == []


def test_concrete_transport_validates_url_before_opening_connection() -> None:
    class ExplodingOpener:
        def open(self, request: object, *, timeout: float) -> None:
            raise AssertionError("Connection should not be opened")

    transport = UrllibTransport()
    transport._opener = ExplodingOpener()

    with pytest.raises(NetworkError, match="URL"):
        transport.get("file:///etc/passwd", timeout=1.0, max_bytes=100)
