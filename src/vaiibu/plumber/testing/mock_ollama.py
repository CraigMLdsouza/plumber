"""Deterministic local Ollama-compatible HTTP server for provider tests.

The server records requests and can return scripted status codes, JSON envelopes,
malformed bodies, delays, disconnects, or NDJSON pull responses. It binds only
to 127.0.0.1 and has no external dependencies.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class MockOllamaServer:
    """Context-managed local Ollama stub with request capture and scripted replies.

    Example:
        with MockOllamaServer([...]) as server:
            # Configure Plumber with base_url=server.base_url.
            ...
            assert server.requests[0]["path"] == "/api/chat"

    Response dictionaries support status, body, raw_body, delay_seconds,
    ndjson_lines, and disconnect.
    """

    def __init__(self, responses: list[dict[str, Any]] | None = None):
        self.responses = list(responses or [])
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str | None = None

    def push_response(self, response: dict[str, Any]) -> None:
        """Queue the next scripted response."""
        with self._lock:
            self.responses.append(dict(response))

    def __enter__(self) -> "MockOllamaServer":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, status: int, body: Any) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                try:
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:
                if self.path == "/api/tags":
                    self._send_json(200, {"models": [{"name": "mock-model"}]})
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"error": "invalid request JSON"})
                    return

                with owner._lock:
                    owner.requests.append({"path": self.path, "payload": payload})
                    scripted = owner.responses.pop(0) if owner.responses else None

                if scripted is None:
                    scripted = {
                        "status": 200,
                        "body": {
                            "message": {
                                "role": "assistant",
                                "content": '{"answer":"mock-ok"}',
                            },
                            "done": True,
                            "done_reason": "stop",
                        },
                    }

                delay = scripted.get("delay_seconds", 0)
                if delay:
                    time.sleep(float(delay))
                if scripted.get("disconnect"):
                    self.close_connection = True
                    try:
                        self.connection.shutdown(2)
                    except OSError:
                        pass
                    self.connection.close()
                    return

                status = int(scripted.get("status", 200))
                if "ndjson_lines" in scripted:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    lines = [
                        json.dumps(item).encode("utf-8")
                        for item in scripted["ndjson_lines"]
                    ]
                    try:
                        self.wfile.write(b"\\n".join(lines) + b"\\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                if "raw_body" in scripted:
                    raw = scripted["raw_body"]
                    encoded = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", scripted.get("content_type", "application/json"))
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    try:
                        self.wfile.write(encoded)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                self._send_json(status, scripted.get("body", {}))

            def log_message(self, *_args) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        return self

    def __exit__(self, *_args) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
