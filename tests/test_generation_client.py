from typing import Any

import pytest

from podcast_rag.config import Settings
from podcast_rag.errors import GenerationError, NetworkError
from podcast_rag.generation.client import OpenAICompatibleClient


class FakeChatTransport:
    def __init__(self, outcome: dict[str, Any] | Exception) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        timeout: float,
        max_bytes: int,
        api_key: str | None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "url": url,
                "payload": payload,
                "timeout": timeout,
                "max_bytes": max_bytes,
                "api_key": api_key,
            }
        )
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_openai_compatible_client_builds_deterministic_json_request() -> None:
    transport = FakeChatTransport({"choices": [{"message": {"content": '{"ok": true}'}}]})
    settings = Settings(
        api_base_url="https://models.example.com/v1",
        model="test-model",
        api_key="secret-value",
        request_timeout_seconds=12.0,
        max_response_bytes=4_096,
    )
    client = OpenAICompatibleClient(settings, transport=transport)

    assert client.generate("system prompt", "user prompt") == '{"ok": true}'
    call = transport.calls[0]
    assert call["url"] == "https://models.example.com/v1/chat/completions"
    assert call["timeout"] == 12.0
    assert call["max_bytes"] == 4_096
    assert call["api_key"] == "secret-value"
    payload = call["payload"]
    assert payload["model"] == "test-model"
    assert payload["temperature"] == 0
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]


def test_openai_compatible_client_rejects_malformed_responses() -> None:
    settings = Settings()
    for response in ({}, {"choices": [{"message": {"content": 42}}]}):
        client = OpenAICompatibleClient(
            settings,
            transport=FakeChatTransport(response),
        )
        with pytest.raises(GenerationError):
            client.generate("system", "user")


def test_openai_compatible_client_propagates_network_failures() -> None:
    client = OpenAICompatibleClient(
        Settings(),
        transport=FakeChatTransport(NetworkError("timeout")),
    )

    with pytest.raises(NetworkError, match="timeout"):
        client.generate("system", "user")
