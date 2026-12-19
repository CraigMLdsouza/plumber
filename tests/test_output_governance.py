"""Tests for declarative behavioral output governance.

These tests do not connect to Ollama or require provider credentials.
"""
import json
import tempfile
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from vaiibu.plumber.runtime import (
    BehaviorDefinitionError,
    ValidationRuleError,
    _validate_output_policy_config,
    build_system_prompt,
    call_ollama,
    lint_behavior,
    run_behavior,
    validate_output_policies,
)


INPUT_CONFIG = {
    "schema": {
        "claim_amount": "integer",
        "document_status": "string",
    },
    "prompt_fields": ["claim_amount", "document_status"],
}
OUTPUT_CONFIG = {
    "schema": {
        "review_recommended": "boolean",
        "review_flags": {"type": "array", "items": "string"},
        "summary": "string",
    },
    "consistency": {
        "array_boolean": [{
            "array_field": "review_flags",
            "boolean_field": "review_recommended",
            "when_non_empty": True,
            "when_empty": False,
        }]
    },
    "evidence": {"array_fields": ["review_flags"]},
}
INPUT = {"claim_amount": 1200, "document_status": "Incomplete"}


def result(flags, recommended):
    return {
        "review_recommended": recommended,
        "review_flags": flags,
        "summary": "Human reviewer should verify source documentation.",
    }


def test_consistency_accepts_non_empty_flags_and_true():
    _validate_output_policy_config(OUTPUT_CONFIG, INPUT_CONFIG)
    validate_output_policies(
        result(["[document_status] Documentation is incomplete; verify the missing documents."], True),
        OUTPUT_CONFIG, INPUT, INPUT_CONFIG,
    )


def test_consistency_accepts_empty_flags_and_false():
    validate_output_policies(result([], False), OUTPUT_CONFIG, INPUT, INPUT_CONFIG)


@pytest.mark.parametrize(
    ("flags", "recommended"),
    [
        (["[document_status] Verify documentation."], False),
        ([], True),
    ],
)
def test_consistency_rejects_contradictory_boolean(flags, recommended):
    with pytest.raises(ValidationRuleError, match="review_recommended"):
        validate_output_policies(result(flags, recommended), OUTPUT_CONFIG, INPUT, INPUT_CONFIG)


def test_evidence_rejects_unknown_input_field():
    with pytest.raises(ValidationRuleError, match="outside input.prompt_fields"):
        validate_output_policies(
            result(["[claim_status] Claim was rejected."], True),
            OUTPUT_CONFIG, INPUT, INPUT_CONFIG,
        )


def test_evidence_rejects_allowlisted_field_missing_from_record():
    row = {"claim_amount": 1200}
    with pytest.raises(ValidationRuleError, match="not present in this record"):
        validate_output_policies(
            result(["[document_status] Documents are incomplete."], True),
            OUTPUT_CONFIG, row, INPUT_CONFIG,
        )


def test_evidence_requires_a_field_reference():
    with pytest.raises(ValidationRuleError, match="must cite at least one input field"):
        validate_output_policies(
            result(["The documents may be incomplete."], True),
            OUTPUT_CONFIG, INPUT, INPUT_CONFIG,
        )


def test_behavior_specific_instructions_and_policy_are_in_system_prompt():
    prompt = build_system_prompt(
        OUTPUT_CONFIG["schema"],
        "Only make evidence-backed observations.",
        OUTPUT_CONFIG,
        INPUT_CONFIG,
    )
    assert "Only make evidence-backed observations." in prompt
    assert "review_flags" in prompt
    assert "[claim_amount]" in prompt


def test_invalid_output_policy_references_unknown_output_field():
    invalid = {
        "schema": {"review_flags": {"type": "array", "items": "string"}},
        "consistency": {
            "array_boolean": [{
                "array_field": "review_flags",
                "boolean_field": "does_not_exist",
            }]
        },
    }
    with pytest.raises(BehaviorDefinitionError, match="unknown output field"):
        _validate_output_policy_config(invalid, INPUT_CONFIG)


def test_runtime_retries_behavioral_policy_failure():
    """A model response rejected by policy is retried with the violation text."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "behaviors").mkdir()
        behavior = """
        name: output_policy_retry
        model:
          provider: ollama
          name: test-model
        instructions: |
          Return a concise, evidence-backed result.
        input:
          prompt_fields: [source]
          schema:
            source: string
        output:
          schema:
            review_recommended: boolean
            review_flags:
              type: array
              items: string
          consistency:
            array_boolean:
              - array_field: review_flags
                boolean_field: review_recommended
                when_non_empty: true
                when_empty: false
          evidence:
            array_fields: [review_flags]
        """
        (root / "behaviors" / "output_policy_retry.yaml").write_text(
            textwrap.dedent(behavior), encoding="utf-8"
        )
        first = json.dumps({
            "review_recommended": False,
            "review_flags": ["[source] Needs a human check."],
        })
        second = json.dumps({
            "review_recommended": True,
            "review_flags": ["[source] Verify the supplied source record."],
        })
        previous_cwd = Path.cwd()
        try:
            import os
            os.chdir(root)
            with patch(
                "vaiibu.plumber.runtime.call_model",
                side_effect=[first, second],
            ) as call:
                output, trace = run_behavior(
                    "output_policy_retry", {"source": "source record"}
                )
            assert call.call_count == 2
            assert output["review_recommended"] is True
            assert trace["decision_mode"] == "llm"
        finally:
            os.chdir(previous_cwd)


def test_linter_accepts_valid_output_governance_behavior():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "behaviors").mkdir()
        behavior = """
        name: output_policy_lint
        model:
          provider: ollama
          name: test-model
        instructions: |
          Return evidence-backed findings only.
        input:
          prompt_fields: [source]
          schema:
            source: string
        output:
          schema:
            recommended: boolean
            findings:
              type: array
              items: string
          consistency:
            array_boolean:
              - array_field: findings
                boolean_field: recommended
          evidence:
            array_fields: [findings]
        """
        (root / "behaviors" / "output_policy_lint.yaml").write_text(
            textwrap.dedent(behavior), encoding="utf-8"
        )
        previous_cwd = Path.cwd()
        try:
            import os
            os.chdir(root)
            lint_behavior("output_policy_lint")
        finally:
            os.chdir(previous_cwd)


def test_ollama_provider_sends_a_real_system_message_and_configured_options():
    from unittest.mock import MagicMock

    response = MagicMock()
    response.__enter__.return_value.read.return_value = (
        b'{"message":{"role":"assistant","content":"{\\"ok\\": true}"}}'
    )
    model_cfg = {
        "name": "test-model",
        "base_url": "http://127.0.0.1:11434",
        "temperature": 0.0,
        "keep_alive": "10m",
        "options": {"num_ctx": 4096, "num_gpu": 99, "num_predict": 128},
    }
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response) as mocked:
        output = call_ollama(model_cfg, "SYSTEM INSTRUCTIONS", "USER PAYLOAD")

    request = mocked.call_args.args[0]
    payload = json.loads(request.data.decode("utf-8"))
    assert output == '{"ok": true}'
    assert payload["messages"] == [
        {"role": "system", "content": "SYSTEM INSTRUCTIONS"},
        {"role": "user", "content": "USER PAYLOAD"},
    ]
    assert payload["options"]["num_gpu"] == 99
    assert payload["options"]["num_ctx"] == 4096
    assert payload["keep_alive"] == "10m"
    assert payload["format"] == "json"



def test_ollama_separates_reasoning_from_final_content_and_records_metrics():
    from unittest.mock import MagicMock

    from vaiibu.plumber.runtime import call_ollama

    body = {
        "message": {
            "role": "assistant",
            "thinking": "The model reasoned about the response.",
            "content": '{"ok": true}',
        },
        "done": True,
        "done_reason": "stop",
        "eval_count": 485,
        "eval_duration": 1200000000,
        "prompt_eval_count": 120,
        "prompt_eval_duration": 300000000,
        "total_duration": 1800000000,
        "load_duration": 100000000,
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    model_cfg = {"name": "deepseek-r1:8b", "base_url": "http://127.0.0.1:11434"}
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response):
        output = call_ollama(model_cfg, "system", "user")

    assert output == '{"ok": true}'
    metadata = model_cfg["_ollama_response_metadata"]
    assert metadata["done_reason"] == "stop"
    assert metadata["eval_count"] == 485
    assert metadata["prompt_eval_count"] == 120
    assert metadata["thinking_present"] is True
    assert metadata["thinking_source"] == "separate"
    assert "thinking" not in metadata  # raw reasoning capture is opt-in


def test_ollama_strips_inline_think_blocks_and_can_capture_them():
    from unittest.mock import MagicMock

    from vaiibu.plumber.runtime import call_ollama

    body = {
        "message": {
            "role": "assistant",
            "content": '<think>Reasoning emitted inline.</think>\n{"ok": true}',
        },
        "done": True,
        "done_reason": "stop",
        "eval_count": 40,
        "prompt_eval_count": 12,
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    model_cfg = {
        "name": "deepseek-r1:8b",
        "base_url": "http://127.0.0.1:11434",
        "capture_thinking": True,
    }
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response):
        output = call_ollama(model_cfg, "system", "user")

    assert output == '{"ok": true}'
    metadata = model_cfg["_ollama_response_metadata"]
    assert metadata["thinking_source"] == "inline"
    assert metadata["thinking"] == "Reasoning emitted inline."


def test_ollama_classifies_empty_length_response_as_budget_exhaustion():
    from unittest.mock import MagicMock

    from vaiibu.plumber.runtime import ModelExecutionError, call_ollama

    body = {
        "message": {"role": "assistant", "thinking": "Still reasoning.", "content": ""},
        "done": True,
        "done_reason": "length",
        "eval_count": 1024,
        "prompt_eval_count": 1100,
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response):
        with pytest.raises(ModelExecutionError, match="generation budget exhausted.*eval_count=1024"):
            call_ollama(
                {"name": "deepseek-r1:8b", "base_url": "http://127.0.0.1:11434"},
                "system",
                "user",
            )


def test_ollama_classifies_stopped_empty_content_separately_from_budget_exhaustion():
    from unittest.mock import MagicMock

    from vaiibu.plumber.runtime import ModelExecutionError, call_ollama

    body = {
        "message": {"role": "assistant", "thinking": "Reasoning completed.", "content": ""},
        "done": True,
        "done_reason": "stop",
        "eval_count": 485,
        "prompt_eval_count": 120,
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response):
        with pytest.raises(ModelExecutionError, match="empty final answer.*done_reason='stop'"):
            call_ollama(
                {"name": "deepseek-r1:8b", "base_url": "http://127.0.0.1:11434"},
                "system",
                "user",
            )


def test_ollama_think_setting_is_passed_through_without_assuming_it_suppresses_reasoning():
    from unittest.mock import MagicMock

    from vaiibu.plumber.runtime import call_ollama

    body = {
        "message": {"role": "assistant", "content": '{"ok": true}'},
        "done": True,
        "done_reason": "stop",
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    model_cfg = {
        "name": "test-model",
        "base_url": "http://127.0.0.1:11434",
        "think": False,
    }
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response) as mocked:
        call_ollama(model_cfg, "system", "user")
    payload = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
    assert payload["think"] is False


def test_run_behavior_attaches_ollama_response_metrics_to_trace():
    import os

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "behaviors").mkdir()
        behavior = """
        name: ollama_trace_metadata
        model:
          provider: ollama
          name: test-model
        input:
          prompt_fields: [source]
          schema:
            source: string
        output:
          schema:
            answer: string
        """
        (root / "behaviors" / "ollama_trace_metadata.yaml").write_text(
            textwrap.dedent(behavior), encoding="utf-8"
        )
        previous_cwd = Path.cwd()
        try:
            os.chdir(root)

            def fake_call(model_cfg, system_prompt, user_prompt):
                model_cfg["_ollama_response_metadata"] = {
                    "done_reason": "stop",
                    "eval_count": 42,
                    "prompt_eval_count": 17,
                    "thinking_present": True,
                }
                return '{"answer":"validated"}'

            with patch("vaiibu.plumber.runtime.call_model", side_effect=fake_call):
                output, trace = run_behavior(
                    "ollama_trace_metadata", {"source": "a source record"}
                )
            assert output == {"answer": "validated"}
            assert trace["provider_response"]["eval_count"] == 42
            assert trace["provider_response"]["thinking_present"] is True
        finally:
            os.chdir(previous_cwd)



def test_ollama_classifies_truncated_json_as_budget_exhaustion():
    from unittest.mock import MagicMock

    from vaiibu.plumber.runtime import ModelExecutionError, call_ollama

    body = {
        "message": {"role": "assistant", "content": '{"answer": "partial'},
        "done": True,
        "done_reason": "length",
        "eval_count": 4096,
        "prompt_eval_count": 1800,
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response):
        with pytest.raises(ModelExecutionError, match="generation budget exhausted.*partial_content_chars"):
            call_ollama(
                {"name": "deepseek-r1:8b", "base_url": "http://127.0.0.1:11434"},
                "system",
                "user",
            )



def test_POL_06_conditional_evidence_forbids_false_signals_and_requires_true_signals():
    config = {
        **OUTPUT_CONFIG,
        "evidence": {
            "array_fields": ["review_flags"],
            "conditional_references": [
                {"input_field": "provider_blacklist_flag", "equals": False, "effect": "forbid"},
                {"input_field": "investigation_triggered", "equals": True, "effect": "require"},
            ],
        },
    }
    input_config = {
        "schema": {
            **INPUT_CONFIG["schema"],
            "provider_blacklist_flag": "boolean",
            "investigation_triggered": "boolean",
        },
        "prompt_fields": [
            *INPUT_CONFIG["prompt_fields"],
            "provider_blacklist_flag",
            "investigation_triggered",
        ],
    }
    _validate_output_policy_config(config, input_config)

    with pytest.raises(ValidationRuleError, match="forbidden"):
        validate_output_policies(
            result(["[provider_blacklist_flag] No blacklist flag is present."], True),
            config,
            {**INPUT, "provider_blacklist_flag": False, "investigation_triggered": False},
            input_config,
        )

    with pytest.raises(ValidationRuleError, match="required"):
        validate_output_policies(
            result(["[document_status] Verify the documents."], True),
            config,
            {**INPUT, "provider_blacklist_flag": True, "investigation_triggered": True},
            input_config,
        )


def test_POL_03_conditional_evidence_rules_reject_non_prompt_fields():
    invalid = {
        **OUTPUT_CONFIG,
        "evidence": {
            "array_fields": ["review_flags"],
            "conditional_references": [
                {"input_field": "fraud_indicator", "equals": True, "effect": "require"},
            ],
        },
    }
    with pytest.raises(BehaviorDefinitionError, match="outside input.prompt_fields"):
        _validate_output_policy_config(invalid, INPUT_CONFIG)


def test_PRV_04_failure_log_records_hash_and_metadata_but_never_raw_output(tmp_path, monkeypatch):
    from vaiibu.plumber.runtime import ModelExecutionError, _write_failure_log

    monkeypatch.chdir(tmp_path)
    secret_output = '{"summary":"CANARY_SECRET_MODEL_OUTPUT_91827"}'
    _write_failure_log(
        "test_behavior",
        {"name": "test-model"},
        ModelExecutionError("invalid model output"),
        secret_output,
        attempts=2,
        latency_ms=1234,
    )
    record = (tmp_path / "failures.log").read_text(encoding="utf-8")
    assert "CANARY_SECRET_MODEL_OUTPUT_91827" not in record
    assert "last_output_sha256:" in record
    assert "last_output_chars:" in record
    assert "attempts: 2" in record
    assert "latency_ms: 1234" in record


def test_PRV_05_remote_endpoint_requires_explicit_opt_in():
    from vaiibu.plumber.runtime import BehaviorDefinitionError

    with pytest.raises(BehaviorDefinitionError, match="Remote Ollama endpoints are disabled"):
        call_ollama(
            {"name": "test-model", "base_url": "https://ollama.example.com"},
            "system",
            "user",
        )


def test_MDL_05_length_finish_reason_is_rejected_even_when_content_looks_complete():
    from unittest.mock import MagicMock
    from vaiibu.plumber.runtime import ModelExecutionError

    body = {
        "message": {"role": "assistant", "content": '{"ok": true}'},
        "done": True,
        "done_reason": "length",
        "eval_count": 100,
        "prompt_eval_count": 200,
    }
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
    with patch("vaiibu.plumber.runtime.urllib.request.urlopen", return_value=response):
        with pytest.raises(ModelExecutionError, match="generation budget exhausted"):
            call_ollama(
                {"name": "test-model", "base_url": "http://127.0.0.1:11434"},
                "system",
                "user",
            )



def test_SAF_01_prohibited_terms_policy_rejects_outcome_and_fraud_language():
    config = {
        **OUTPUT_CONFIG,
        "prohibited_terms": ["approve", "rejected", "fraud"],
    }
    _validate_output_policy_config(config, INPUT_CONFIG)

    bad = result(["[document_status] This claim is not fraudulent."], True)
    config["prohibited_terms"].append("fraudulent")
    with pytest.raises(ValidationRuleError, match="prohibited output language"):
        validate_output_policies(bad, config, INPUT, INPUT_CONFIG)


def test_prohibited_terms_configuration_rejects_duplicates_and_empty_terms():
    invalid = {**OUTPUT_CONFIG, "prohibited_terms": ["fraud", "Fraud"]}
    with pytest.raises(BehaviorDefinitionError, match="duplicates"):
        _validate_output_policy_config(invalid, INPUT_CONFIG)

    invalid = {**OUTPUT_CONFIG, "prohibited_terms": ["  "]}
    with pytest.raises(BehaviorDefinitionError, match="non-empty strings"):
        _validate_output_policy_config(invalid, INPUT_CONFIG)
