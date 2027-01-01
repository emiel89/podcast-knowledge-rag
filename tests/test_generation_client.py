from typing import Any

import pytest

from podcast_rag.config import Settings
from podcast_rag.errors import GenerationError, NetworkError
from podcast_rag.generation.client import HttpChatTransport, MistralApiClient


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


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "model": "test-model",
        "api_key": "secret-value",
        "request_timeout_seconds": 12.0,
        "max_response_bytes": 4_096,
    }
    values.update(overrides)
    return Settings(**values)


def successful_transport() -> FakeChatTransport:
    return FakeChatTransport({"choices": [{"message": {"content": '{"ok": true}'}}]})


def test_mistral_client_builds_deterministic_json_request() -> None:
    transport = successful_transport()
    client = MistralApiClient(make_settings(), transport=transport)

    assert client.generate("system prompt", "user prompt") == '{"ok": true}'
    call = transport.calls[0]
    assert call["url"] == "https://api.mistral.ai/v1/chat/completions"
    assert call["timeout"] == 12.0
    assert call["max_bytes"] == 4_096
    assert call["api_key"] == "secret-value"
    payload = call["payload"]
    assert payload["model"] == "test-model"
    assert payload["temperature"] == 0
    assert payload["top_p"] == 1
    assert payload["max_tokens"] == 16_000
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]


@pytest.mark.parametrize(
    "model",
    ["mistral-5-flash", "mistral-5-0-flash", "mistral-5-nano", "mistral-5-0-nano"],
)
def test_mistral_5_models_use_reasoning_compatible_temperature(model: str) -> None:
    transport = successful_transport()
    client = MistralApiClient(make_settings(model=model), transport=transport)

    client.generate("system", "user")

    payload = transport.calls[0]["payload"]
    assert payload["temperature"] == 1.0
    assert payload["top_p"] == 1


def test_mistral_client_requires_model_and_api_key() -> None:
    with pytest.raises(GenerationError, match="PODCAST_RAG_MODEL"):
        MistralApiClient(Settings(), transport=successful_transport())

    with pytest.raises(GenerationError, match="PODCAST_RAG_API_KEY"):
        MistralApiClient(Settings(model="test-model"), transport=successful_transport())

    with pytest.raises(GenerationError, match="PODCAST_RAG_API_KEY"):
        MistralApiClient(
            Settings(model="test-model", api_key=" "),
            transport=successful_transport(),
        )


def test_mistral_endpoint_cannot_be_overridden() -> None:
    settings = Settings.from_env(
        {
            "PODCAST_RAG_API_BASE": "http://localhost:8000/v1",
            "PODCAST_RAG_MODEL": "test-model",
            "PODCAST_RAG_API_KEY": "secret-value",
        }
    )
    transport = successful_transport()
    client = MistralApiClient(settings, transport=transport)

    client.generate("system", "user")

    assert transport.calls[0]["url"] == "https://api.mistral.ai/v1/chat/completions"


def test_mistral_default_transport_enforces_host_and_https() -> None:
    client = MistralApiClient(make_settings())

    assert isinstance(client.transport, HttpChatTransport)
    assert client.transport.allowed_host == "api.mistral.ai"
    assert client.transport.require_https is True


def test_mistral_client_extracts_text_from_reasoning_chunks() -> None:
    transport = FakeChatTransport(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": [{"type": "text", "text": "private reasoning"}],
                            },
                            {"type": "text", "text": '{"ok":'},
                            {"type": "text", "text": " true}"},
                        ]
                    },
                }
            ]
        }
    )
    client = MistralApiClient(make_settings(), transport=transport)

    assert client.generate("system", "user") == '{"ok": true}'


def test_mistral_client_reports_thinking_only_content_without_leaking_it() -> None:
    transport = FakeChatTransport(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": [{"type": "thinking", "thinking": "private reasoning"}]},
                }
            ]
        }
    )
    client = MistralApiClient(make_settings(), transport=transport)

    with pytest.raises(GenerationError) as caught:
        client.generate("system", "user")

    message = str(caught.value)
    assert "content=list[thinking]" in message
    assert "private reasoning" not in message


def test_mistral_client_reports_token_limit_with_content_type() -> None:
    transport = FakeChatTransport(
        {
            "choices": [
                {"finish_reason": "length", "message": {"content": None}},
            ]
        }
    )
    client = MistralApiClient(make_settings(), transport=transport)

    with pytest.raises(GenerationError) as caught:
        client.generate("system", "user")

    message = str(caught.value)
    assert "token limit" in message
    assert "finish_reason=length" in message
    assert "content=null" in message


def test_mistral_client_rejects_malformed_text_chunks() -> None:
    transport = FakeChatTransport(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": [{"type": "text", "text": 42}]},
                }
            ]
        }
    )
    client = MistralApiClient(make_settings(), transport=transport)

    with pytest.raises(GenerationError, match="text chunk"):
        client.generate("system", "user")


def test_mistral_client_rejects_malformed_responses() -> None:
    for response in ({}, {"choices": [{"message": {"content": 42}}]}):
        client = MistralApiClient(
            make_settings(),
            transport=FakeChatTransport(response),
        )
        with pytest.raises(GenerationError):
            client.generate("system", "user")


def test_mistral_client_propagates_network_failures() -> None:
    client = MistralApiClient(
        make_settings(),
        transport=FakeChatTransport(NetworkError("timeout")),
    )

    with pytest.raises(NetworkError, match="timeout"):
        client.generate("system", "user")
