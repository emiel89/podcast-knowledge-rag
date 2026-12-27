import json
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from podcast_rag.errors import NetworkError
from podcast_rag.generation.client import HttpChatTransport
from podcast_rag.ingestion.http import UrllibTransport


@contextmanager
def serve(handler: type[BaseHTTPRequestHandler]) -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


class QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return None


def test_mistral_transport_rejects_other_hosts_and_insecure_schemes() -> None:
    transport = HttpChatTransport(
        allowed_host="api.mistral.ai",
        require_https=True,
    )

    for url in (
        "http://api.mistral.ai/v1/chat/completions",
        "https://example.com/v1/chat/completions",
        "https://api.mistral.ai:444/v1/chat/completions",
    ):
        with pytest.raises(NetworkError, match="Mistral API"):
            transport.post(
                url,
                {},
                timeout=1.0,
                max_bytes=100,
                api_key="secret-value",
            )


def test_post_transport_sends_json_and_enforces_response_limit() -> None:
    captured: dict[str, object] = {}

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            captured["payload"] = json.loads(body)
            captured.setdefault("authorization", self.headers.get("Authorization"))
            content = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with serve(Handler) as base_url:
        transport = HttpChatTransport()
        result = transport.post(
            f"{base_url}/chat",
            {"question": "grounded"},
            timeout=2.0,
            max_bytes=1_024,
            api_key="secret-value",
        )
        assert result == {"ok": True}
        with pytest.raises(NetworkError, match="limit"):
            transport.post(
                f"{base_url}/chat",
                {"question": "grounded"},
                timeout=2.0,
                max_bytes=2,
                api_key=None,
            )

    assert captured["payload"] == {"question": "grounded"}
    assert captured["authorization"] == "Bearer secret-value"


def test_post_transport_reports_only_sanitized_error_fields() -> None:
    class Handler(QuietHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            content = json.dumps(
                {
                    "message": "top_p must be 1 secret-value " + "x" * 5_000,
                    "type": "invalid_request_greedy_sampling",
                    "param": "top_p",
                    "code": "3054",
                    "debug": "secret-value",
                }
            ).encode()
            self.send_response(400)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with serve(Handler) as base_url:
        with pytest.raises(NetworkError) as caught:
            HttpChatTransport().post(
                f"{base_url}/chat",
                {"question": "grounded"},
                timeout=2.0,
                max_bytes=8_192,
                api_key="secret-value",
            )

    message = str(caught.value)
    assert message.startswith("Model endpoint returned HTTP 400:")
    assert "message=top_p must be 1" in message
    assert "type=invalid_request_greedy_sampling" in message
    assert "param=top_p" in message
    assert "code=3054" in message
    assert "debug" not in message
    assert "secret-value" not in message
    assert len(message) < 2_100
    assert caught.value.retryable is False


def test_post_transport_does_not_expose_malformed_error_body() -> None:
    class Handler(QuietHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            content = b"raw secret-value\ndebug details"
            self.send_response(400)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with serve(Handler) as base_url:
        with pytest.raises(NetworkError) as caught:
            HttpChatTransport().post(
                f"{base_url}/chat",
                {"question": "grounded"},
                timeout=2.0,
                max_bytes=1_024,
                api_key="secret-value",
            )

    assert str(caught.value) == "Model endpoint returned HTTP 400"
    assert caught.value.retryable is False


def test_post_redirect_strips_credentials_on_cross_origin_redirect() -> None:
    captured: dict[str, object] = {}

    class TargetHandler(QuietHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            captured["authorization"] = self.headers.get("Authorization")
            content = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    class RedirectHandler(QuietHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(307)
            self.send_header("Location", f"{target_base_url}/final")
            self.send_header("Content-Length", "0")
            self.end_headers()

    with serve(TargetHandler) as target_base_url:
        with serve(RedirectHandler) as redirect_base_url:
            result = HttpChatTransport().post(
                f"{redirect_base_url}/chat",
                {"question": "grounded"},
                timeout=2.0,
                max_bytes=1_024,
                api_key="secret-value",
            )

    assert result == {"ok": True}
    assert captured["authorization"] is None


def test_post_redirect_rejects_non_http_scheme() -> None:
    class RedirectHandler(QuietHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", "file:///etc/passwd")
            self.send_header("Content-Length", "0")
            self.end_headers()

    with serve(RedirectHandler) as base_url:
        with pytest.raises(NetworkError, match="URL"):
            HttpChatTransport().post(
                f"{base_url}/chat",
                {"question": "grounded"},
                timeout=2.0,
                max_bytes=1_024,
                api_key=None,
            )


def test_get_transport_enforces_response_limit() -> None:
    class Handler(QuietHandler):
        def do_GET(self) -> None:
            content = b"too large"
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with serve(Handler) as base_url:
        with pytest.raises(NetworkError, match="limit"):
            UrllibTransport().get(base_url, timeout=2.0, max_bytes=3)
