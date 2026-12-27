import json
from typing import Any, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.request import OpenerDirector, Request, build_opener

from podcast_rag.config import Settings
from podcast_rag.errors import GenerationError, NetworkError
from podcast_rag.ingestion.http import SafeRedirectHandler, validate_url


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


class UrllibChatTransport:
    def __init__(self) -> None:
        self._opener: OpenerDirector = build_opener(SafeRedirectHandler())

    def post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        timeout: float,
        max_bytes: int,
        api_key: str | None,
    ) -> dict[str, Any]:
        validate_url(url)
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "podcast-knowledge-rag/0.1",
        }
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(
            url,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                content = cast(bytes, response.read(max_bytes + 1))
                if len(content) > max_bytes:
                    raise NetworkError(
                        f"Model response exceeds the {max_bytes}-byte limit",
                        retryable=False,
                    )
        except NetworkError:
            raise
        except HTTPError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            raise NetworkError(
                f"Model endpoint returned HTTP {exc.code}",
                retryable=retryable,
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise NetworkError(f"Model endpoint network error: {exc}") from exc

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
        self.transport = transport or UrllibChatTransport()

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
