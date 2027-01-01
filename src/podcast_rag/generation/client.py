import json
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from typing import Any, Protocol, cast
from urllib.parse import urljoin, urlsplit, urlunsplit

from podcast_rag.config import Settings
from podcast_rag.errors import GenerationError, NetworkError
from podcast_rag.ingestion.http import validate_url

REDIRECT_STATUSES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 5
MISTRAL_API_BASE_URL = "https://api.mistral.ai/v1"
MISTRAL_API_HOST = "api.mistral.ai"
REASONING_CONTROLLED_TEMPERATURE_MODELS = {
    "mistral-5-flash",
    "mistral-5-0-flash",
    "mistral-5-nano",
    "mistral-5-0-nano",
}
ERROR_DETAIL_FIELDS = ("message", "type", "param", "code")
MAX_ERROR_FIELD_CHARS = 500
MAX_ERROR_DETAILS_CHARS = 2_000


def _error_details(content: bytes) -> str:
    try:
        decoded: Any = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
        return ""
    if not isinstance(decoded, dict):
        return ""
    parts: list[str] = []
    for field in ERROR_DETAIL_FIELDS:
        value = decoded.get(field)
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            continue
        normalized = " ".join(
            "".join(
                character if character.isprintable() else " " for character in str(value)
            ).split()
        )
        if normalized:
            parts.append(f"{field}={normalized[:MAX_ERROR_FIELD_CHARS]}")
    return "; ".join(parts)[:MAX_ERROR_DETAILS_CHARS]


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


def validate_endpoint_url(
    url: str,
    *,
    allowed_host: str | None,
    require_https: bool,
) -> None:
    validate_url(url)
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise NetworkError("Mistral API URL has an invalid port", retryable=False) from exc
    if require_https and parsed.scheme != "https":
        raise NetworkError("Mistral API requires HTTPS", retryable=False)
    if allowed_host is not None and (parsed.hostname != allowed_host or port not in {None, 443}):
        raise NetworkError(
            f"Mistral API requests must use {allowed_host} on port 443",
            retryable=False,
        )


def post_with_redirects(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    max_bytes: int,
    api_key: str | None,
    allowed_host: str | None = None,
    require_https: bool = False,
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
        validate_endpoint_url(
            current_url,
            allowed_host=allowed_host,
            require_https=require_https,
        )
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
                validate_endpoint_url(
                    next_url,
                    allowed_host=allowed_host,
                    require_https=require_https,
                )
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
                details = _error_details(content)
                if api_key:
                    details = details.replace(api_key, "[REDACTED]")
                message = f"Model endpoint returned HTTP {response.status}"
                if details:
                    message = f"{message}: {details}"
                raise NetworkError(
                    message,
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
    def __init__(
        self,
        *,
        allowed_host: str | None = None,
        require_https: bool = False,
    ) -> None:
        self.allowed_host = allowed_host
        self.require_https = require_https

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
            allowed_host=self.allowed_host,
            require_https=self.require_https,
        )
        try:
            decoded = json.loads(content)
        except json.JSONDecodeError as exc:
            raise GenerationError("Model endpoint returned invalid JSON") from exc
        if not isinstance(decoded, dict):
            raise GenerationError("Model endpoint returned a non-object JSON response")
        return cast(dict[str, Any], decoded)


def _diagnostic_value(value: Any) -> str:
    if not isinstance(value, str):
        return "missing"
    normalized = " ".join(
        "".join(character if character.isprintable() else " " for character in value).split()
    )
    return normalized[:80] or "empty"


def _content_description(content: Any) -> str:
    if content is None:
        return "null"
    if isinstance(content, list):
        chunk_types: list[str] = []
        for chunk in content[:20]:
            chunk_type = chunk.get("type") if isinstance(chunk, dict) else None
            if isinstance(chunk_type, str) and chunk_type in {"text", "thinking"}:
                chunk_types.append(chunk_type)
            else:
                chunk_types.append("unknown")
        suffix = ",..." if len(content) > 20 else ""
        return f"list[{','.join(chunk_types)}{suffix}]"
    if isinstance(content, str):
        return "string"
    if isinstance(content, dict):
        return "object"
    if isinstance(content, bool):
        return "boolean"
    if isinstance(content, (int, float)):
        return "number"
    return type(content).__name__


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for chunk in content:
        if not isinstance(chunk, dict):
            raise GenerationError("Model response content chunks must be objects")
        chunk_type = chunk.get("type")
        if chunk_type == "thinking":
            continue
        if chunk_type != "text":
            continue
        text = chunk.get("text")
        if not isinstance(text, str):
            raise GenerationError("Model response text chunk must contain a string text field")
        parts.append(text)
    return "".join(parts)


class MistralApiClient:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: ChatTransport | None = None,
    ) -> None:
        model = settings.model.strip()
        if not model:
            raise GenerationError("PODCAST_RAG_MODEL is required for Mistral API")
        api_key = settings.api_key
        if api_key is None or not api_key.strip():
            raise GenerationError("PODCAST_RAG_API_KEY is required for Mistral API")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = settings.request_timeout_seconds
        self.max_response_bytes = settings.max_response_bytes
        self.max_output_tokens = settings.max_output_tokens
        self.transport: ChatTransport = transport or HttpChatTransport(
            allowed_host=MISTRAL_API_HOST,
            require_https=True,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": (1.0 if self.model in REASONING_CONTROLLED_TEMPERATURE_MODELS else 0),
            "top_p": 1,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = self.transport.post(
            f"{MISTRAL_API_BASE_URL}/chat/completions",
            payload,
            timeout=self.timeout_seconds,
            max_bytes=self.max_response_bytes,
            api_key=self.api_key,
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise GenerationError("Model response is missing choices[0].message.content")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise GenerationError("Model response is missing choices[0].message.content")
        content = message["content"]
        finish_reason = choice.get("finish_reason")
        text = _extract_text(content)
        details = (
            f"finish_reason={_diagnostic_value(finish_reason)}, "
            f"content={_content_description(content)}"
        )
        if finish_reason == "length":
            raise GenerationError(f"Model response reached the token limit ({details})")
        if not text.strip():
            raise GenerationError(
                f"Model response content must be a nonempty string or text chunks ({details})"
            )
        return text
