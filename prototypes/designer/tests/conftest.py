"""A local server that imitates a provider."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


@pytest.fixture
def server(monkeypatch):
    """Speaks the protocols of OpenAI and Anthropic, gives ``server.answer`` and keeps (path, headers, body) in ``server.received``."""
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("LOCAL_MODEL_URL", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_KEY", raising=False)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            text = self.rfile.read(int(self.headers["Content-Length"])).decode()
            self.server.received.append(
                (self.path, {name.lower(): value for name, value in self.headers.items()}, text)
            )
            if self.path.endswith("/messages"):
                body = {"id": "1", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn"}
                body["content"] = [{"type": "text", "text": self.server.answer}]
                body["usage"] = {"input_tokens": 1000, "output_tokens": 200}
            else:
                message = {"role": "assistant", "content": self.server.answer}
                body = {"id": "1", "object": "chat.completion", "created": 0, "model": "m"}
                body["choices"] = [{"index": 0, "finish_reason": "stop", "message": message}]
                body["usage"] = self.server.usage
            body = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *arguments):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.received, server.answer, server.usage = [], "ready", None
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
