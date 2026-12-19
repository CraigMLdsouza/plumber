"""Integration tests against a deterministic local mock Ollama HTTP server.

The server records exact request payloads and can script success, failures and delay.
No Ollama installation, network access or model download is required.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vaiibu.plumber.runtime import (
    BehaviorDefinitionError,
    ModelExecutionError,
    call_ollama,
    run_behavior,
)


class MockOllamaServer:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.requests = []
        self._httpd = None
        self._thread = None

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, status, body):
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send(200, {"models": [{"name": "mock-model"}]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                owner.requests.append({"path": self.path, "payload": payload})
                if owner.responses:
                    scripted = owner.responses.pop(0)
                else:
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
                    time.sleep(delay)
                if self.path == "/api/pull" and scripted.get("stream", False):
                    self.send_response(scripted.get("status", 200))
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    self.wfile.write(b'{"status":"success"}\\n')
                    return
                self._send(scripted.get("status", 200), scripted.get("body", {}))

            def log_message(self, *_args):
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        return self

    def __exit__(self, *_args):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)


def _valid_body(answer="mock-ok"):
    return {
        "message": {"role": "assistant", "content": json.dumps({"answer": answer})},
        "done": True,
        "done_reason": "stop",
        "eval_count": 12,
        "prompt_eval_count": 8,
    }


def test_mock_ollama_records_real_chat_payload_and_returns_output():
    with MockOllamaServer([{"status": 200, "body": _valid_body("mock-response")}]) as server:
        output = call_ollama(
            {
                "name": "mock-model",
                "base_url": server.base_url,
                "options": {"num_ctx": 1024, "num_predict": 128},
            },
            "SYSTEM_CANARY_91827",
            "USER_CANARY_91827",
        )

    assert output == '{"answer": "mock-response"}'
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request["path"] == "/api/chat"
    assert request["payload"]["messages"] == [
        {"role": "system", "content": "SYSTEM_CANARY_91827"},
        {"role": "user", "content": "USER_CANARY_91827"},
    ]
    assert request["payload"]["options"]["num_ctx"] == 1024


def test_mock_ollama_http_error_body_is_not_echoed_into_exception():
    with MockOllamaServer([{
        "status": 500,
        "body": {"error": "CANARY_PRIVATE_PROVIDER_RESPONSE_991"},
    }]) as server:
        with pytest.raises(ModelExecutionError) as exc:
            call_ollama(
                {"name": "mock-model", "base_url": server.base_url},
                "system",
                "user",
            )

    assert "HTTP 500" in str(exc.value)
    assert "CANARY_PRIVATE_PROVIDER_RESPONSE_991" not in str(exc.value)


def test_mock_ollama_only_receives_contract_allowlisted_fields(tmp_path, monkeypatch):
    with MockOllamaServer([{"status": 200, "body": _valid_body("scoped")}]) as server:
        behavior = f"""
        name: mock_prompt_scope
        model:
          provider: ollama
          name: mock-model
          base_url: "{server.base_url}"
        input:
          prompt_fields: [safe_summary]
          schema:
            safe_summary: string
            excluded_marker: string
        output:
          schema:
            answer: string
        """
        behavior_dir = tmp_path / "behaviors"
        behavior_dir.mkdir()
        (behavior_dir / "mock_prompt_scope.yaml").write_text(behavior, encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        result, trace = run_behavior(
            "mock_prompt_scope",
            {
                "safe_summary": "SAFE_FIELD_VALUE_123",
                "excluded_marker": "CANARY_EXCLUDED_VALUE_91827",
            },
        )

    assert result == {"answer": "scoped"}
    payload = server.requests[0]["payload"]
    serialized = json.dumps(payload)
    assert "SAFE_FIELD_VALUE_123" in serialized
    assert "excluded_marker" not in serialized
    assert "CANARY_EXCLUDED_VALUE_91827" not in serialized
    assert trace["schema_valid"] is True
    assert trace["policy_valid"] is True
    assert "output_schema" in trace["validation_checks"]


def test_mock_ollama_server_never_contacts_remote_host_without_opt_in():
    with pytest.raises(BehaviorDefinitionError, match="Remote Ollama endpoints are disabled"):
        call_ollama(
            {"name": "mock-model", "base_url": "https://example.invalid"},
            "system",
            "user",
        )
