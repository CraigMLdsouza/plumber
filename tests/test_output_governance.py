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
    assert "[claim_amount_inr]" in prompt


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
