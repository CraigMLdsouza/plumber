"""Regression tests for runtime-only behavior blocks."""

import re
from textwrap import dedent

import pytest

from vaiibu.plumber import BehaviorDefinitionError, lint_behavior, run_behavior


def _write_behavior(tmp_path, monkeypatch, name, source):
    monkeypatch.chdir(tmp_path)
    behavior_dir = tmp_path / "behaviors"
    behavior_dir.mkdir(exist_ok=True)
    (behavior_dir / f"{name}.yaml").write_text(dedent(source), encoding="utf-8")
    return name


def test_linter_accepts_enabled_short_circuit_block(tmp_path, monkeypatch):
    name = _write_behavior(
        tmp_path,
        monkeypatch,
        "lint_short_circuit_regression",
        """
        name: lint_short_circuit_regression
        model: {provider: ollama, name: phi3:mini}
        input:
          schema:
            text: string
        output:
          schema:
            status: {type: enum, values: [review, accepted]}
            reason: string
        short_circuit:
          enabled: true
          min_input_length: 12
          field: text
          output:
            status: review
            reason: Input was too short for normal processing.
        """,
    )

    lint_behavior(name)
    result, trace = run_behavior(name, {"text": "tiny"})

    assert result == {
        "status": "review",
        "reason": "Input was too short for normal processing.",
    }
    assert trace["decision_mode"] == "deterministic_short_circuit"
    assert trace["validated"] is True


def test_linter_accepts_deterministic_block_and_applies_normalization(
    tmp_path, monkeypatch
):
    name = _write_behavior(
        tmp_path,
        monkeypatch,
        "lint_deterministic_regression",
        """
        name: lint_deterministic_regression
        model: {provider: ollama, name: phi3:mini}
        input:
          schema:
            content: string
        output:
          schema:
            decision: {type: enum, values: [approve, review, reject]}
            rationale: string
        deterministic:
          enabled: true
          input_field: content
          output_field: decision
          keyword_rules:
            reject: [fraud]
            approve: [verified]
          defaults:
            rationale: CLAIM FLAGGED FOR REVIEW
        normalization:
          lowercase: [rationale]
        """,
    )

    lint_behavior(name)
    result, trace = run_behavior(name, {"content": "The fraud indicator is present."})

    assert result == {
        "decision": "reject",
        "rationale": "claim flagged for review",
    }
    assert trace["decision_mode"] == "deterministic"
    assert trace["validated"] is True


@pytest.mark.parametrize(
    ("name", "source", "expected_message"),
    [
        (
            "invalid_deterministic_input_field",
            """
            name: invalid_deterministic_input_field
            model: {provider: ollama, name: phi3:mini}
            input: {schema: {content: string}}
            output:
              schema:
                decision: {type: enum, values: [approve, reject]}
                rationale: string
            deterministic:
              enabled: true
              input_field: absent
              output_field: decision
              keyword_rules: {reject: [fraud]}
              defaults: {rationale: rejected}
            """,
            "deterministic.input_field 'absent' is not in the input schema",
        ),
        (
            "invalid_short_circuit_field",
            """
            name: invalid_short_circuit_field
            model: {provider: ollama, name: phi3:mini}
            input: {schema: {content: string}}
            output:
              schema:
                decision: {type: enum, values: [review]}
                rationale: string
            short_circuit:
              enabled: true
              field: absent
              output: {decision: review, rationale: needs manual review}
            """,
            "short_circuit.field 'absent' is not in the input schema",
        ),
    ],
)
def test_linter_rejects_invalid_runtime_feature_references(
    tmp_path, monkeypatch, name, source, expected_message
):
    name = _write_behavior(tmp_path, monkeypatch, name, source)

    with pytest.raises(BehaviorDefinitionError, match=re.escape(expected_message)):
        lint_behavior(name)
