"""Integration tests against a deterministic local mock Ollama HTTP server.

The server records exact request payloads and can script success, failures and delay.
No Ollama installation, network access or model download is required.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from vaiibu.plumber.runtime import (
    BehaviorDefinitionError,
    ModelExecutionError,
    call_ollama,
    run_behavior,
)


from vaiibu.plumber.testing import MockOllamaServer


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


def test_PRV_02_mock_ollama_only_receives_contract_allowlisted_fields(tmp_path, monkeypatch):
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



def test_mock_ollama_scripts_newline_delimited_pull_responses():
    from urllib.request import Request, urlopen

    with MockOllamaServer([{
        "status": 200,
        "ndjson_lines": [{"status": "pulling"}, {"status": "success"}],
    }]) as server:
        request = Request(
            server.base_url + "/api/pull",
            data=b'{"name":"mock-model","stream":true}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=3) as response:
            body = response.read()
    assert body.splitlines() == [
        b'{"status": "pulling"}',
        b'{"status": "success"}',
    ]
