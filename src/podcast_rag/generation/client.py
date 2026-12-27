import json
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from typing import Any, Protocol, cast
from urllib.parse import urljoin, urlsplit, urlunsplit

from podcast_rag.config import Settings
from podcast_rag.errors import GenerationError, NetworkError
from podcast_rag.ingestion.http import validate_url

REDIRECT_STATUSES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 5


class ChatTransport(Protocol):
    def post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        timeout: float,
        max_bytes: int,
        api_key: str | None,
    ) -> dict[str, Any]: ...


def origin(url: str) -> tuple[str, str | None, int]:
    parsed = urlsplit(url)
    default_port = 443 if parsed.scheme == "https" else 80
    return parsed.scheme, parsed.hostname, parsed.port or default_port


def post_with_redirects(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    max_bytes: int,
    api_key: str | None,
) -> bytes:
    current_url = url
    method = "POST"
    body: bytes | None = json.dumps(payload).encode()
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "podcast-knowledge-rag/0.1",
    }
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"

    for _ in range(MAX_REDIRECTS + 1):
        validate_url(current_url)
        parsed = urlsplit(current_url)
        hostname = parsed.hostname
        if hostname is None:
            raise NetworkError("URL must include a hostname", retryable=False)
        connection: HTTPConnection
        if parsed.scheme == "https":
            connection = HTTPSConnection(
                hostname,
                parsed.port or 443,
                timeout=timeout,
            )
        else:
            connection = HTTPConnection(
                hostname,
                parsed.port or 80,
                timeout=timeout,
            )
        path = urlunsplit(("", "", parsed.path or "/", parsed.query, ""))
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            if response.status in REDIRECT_STATUSES:
                location = response.getheader("Location")
                if location is None:
                    raise NetworkError(
                        "Redirect response is missing Location",
                        retryable=False,
                    )
                next_url = urljoin(current_url, location)
                validate_url(next_url)
                if response.status == 303 or (response.status in {301, 302} and method == "POST"):
                    method = "GET"
                    body = None
                    headers.pop("Content-Type", None)
                if origin(next_url) != origin(current_url):
                    headers.pop("Authorization", None)
                current_url = next_url
                continue

            content = response.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise NetworkError(
                    f"Model response exceeds the {max_bytes}-byte limit",
                    retryable=False,
                )
            if response.status >= 400:
                raise NetworkError(
                    f"Model endpoint returned HTTP {response.status}",
                    retryable=response.status == 429 or response.status >= 500,
                )
            return content
        except NetworkError:
            raise
        except (HTTPException, TimeoutError, OSError) as exc:
            raise NetworkError(f"Model endpoint network error: {exc}") from exc
        finally:
            connection.close()
    raise NetworkError("Model endpoint exceeded the redirect limit", retryable=False)


class HttpChatTransport:
    def post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        timeout: float,
        max_bytes: int,
        api_key: str | None,
    ) -> dict[str, Any]:
        content = post_with_redirects(
            url,
            payload,
            timeout=timeout,
            max_bytes=max_bytes,
            api_key=api_key,
        )
        try:
            decoded = json.loads(content)
        except json.JSONDecodeError as exc:
            raise GenerationError("Model endpoint returned invalid JSON") from exc
        if not isinstance(decoded, dict):
            raise GenerationError("Model endpoint returned a non-object JSON response")
        return cast(dict[str, Any], decoded)


class OpenAICompatibleClient:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: ChatTransport | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport or HttpChatTransport()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = self.transport.post(
            f"{self.settings.api_base_url.rstrip('/')}/chat/completions",
            payload,
            timeout=self.settings.request_timeout_seconds,
            max_bytes=self.settings.max_response_bytes,
            api_key=self.settings.api_key,
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError("Model response is missing choices[0].message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise GenerationError("Model response content must be a nonempty string")
        return content
