import time
from collections.abc import Callable
from http.client import HTTPMessage
from typing import IO, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    OpenerDirector,
    Request,
    build_opener,
)

from podcast_rag.errors import NetworkError


def validate_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise NetworkError("URL must use HTTP or HTTPS", retryable=False)
    if parsed.username is not None or parsed.password is not None:
        raise NetworkError("URL must not contain credentials", retryable=False)


class SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpTransport(Protocol):
    def get(self, url: str, *, timeout: float, max_bytes: int) -> bytes: ...


class UrllibTransport:
    def __init__(self) -> None:
        self._opener: OpenerDirector = build_opener(SafeRedirectHandler())

    def get(self, url: str, *, timeout: float, max_bytes: int) -> bytes:
        request = Request(
            url,
            headers={
                "Accept": "application/xml, text/xml, text/plain, application/json, */*",
                "User-Agent": "podcast-knowledge-rag/0.1",
            },
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                content = cast(bytes, response.read(max_bytes + 1))
                if len(content) > max_bytes:
                    raise NetworkError(
                        f"Response exceeds the {max_bytes}-byte limit",
                        retryable=False,
                    )
                return content
        except NetworkError:
            raise
        except HTTPError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            raise NetworkError(
                f"HTTP {exc.code} while fetching {url}",
                retryable=retryable,
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise NetworkError(f"Network error while fetching {url}: {exc}") from exc


class HttpClient:
    def __init__(
        self,
        *,
        transport: HttpTransport | None = None,
        max_attempts: int = 3,
        timeout_seconds: float = 30.0,
        max_bytes: int = 20 * 1024 * 1024,
        backoff_seconds: float = 0.25,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least one")
        if timeout_seconds <= 0 or max_bytes <= 0 or backoff_seconds < 0:
            raise ValueError("HTTP limits must be positive")
        self._transport = transport or UrllibTransport()
        self._max_attempts = max_attempts
        self._timeout_seconds = timeout_seconds
        self._max_bytes = max_bytes
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep

    def get(self, url: str) -> bytes:
        validate_url(url)
        for attempt in range(self._max_attempts):
            try:
                return self._transport.get(
                    url,
                    timeout=self._timeout_seconds,
                    max_bytes=self._max_bytes,
                )
            except NetworkError as exc:
                if not exc.retryable or attempt == self._max_attempts - 1:
                    raise
                self._sleep(self._backoff_seconds * (2**attempt))
        raise NetworkError("HTTP attempt loop ended unexpectedly", retryable=False)
