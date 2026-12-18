"""Tests for configurable input-boundary contracts."""

import re
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from textwrap import dedent

import pytest

from vaiibu.plumber import (
    BehaviorDefinitionError,
    InputContractError,
    lint_behavior,
    run_behavior,
)
import vaiibu.plumber.runtime as runtime_module


def _write_behavior(tmp_path, monkeypatch, name, source):
    monkeypatch.chdir(tmp_path)
    behavior_dir = tmp_path / "behaviors"
    behavior_dir.mkdir(exist_ok=True)
    (behavior_dir / f"{name}.yaml").write_text(dedent(source), encoding="utf-8")
    return name


def _contract_source():
    return """
    name: input_boundary_contract_test
    model: {provider: ollama, name: unused-in-deterministic-tests}
    input:
      ignore_fields: [historical_label, empty_export_column]
      schema:
        severity:
          type: enum
          values: [Major Damage, Minor Damage]
        vehicle_count: {type: integer, coerce: true, minimum: 1, maximum: 10}
        collision_type:
          type: enum
          optional: true
          missing_values: ["?"]
          values: [Front Collision, Rear Collision]
        policy_bind_date: {type: datetime}
        incident_date: {type: datetime}
        total: {type: integer, coerce: true, minimum: 0}
        injury: {type: integer, coerce: true, minimum: 0}
        property: {type: integer, coerce: true, minimum: 0}
        vehicle: {type: integer, coerce: true, minimum: 0}
        premium: {type: float, coerce: true, minimum: 0}
        approved: {type: boolean, coerce: true}
        incident_location: string
      validation:
        sum_equals:
          - total: total
            components: [injury, property, vehicle]
        date_order:
          - earlier: policy_bind_date
            later: incident_date
    output:
      schema:
        severity_band:
          type: enum
          values: [major_damage, minor_damage]
        scope_note: string
    deterministic:
      enabled: true
      input_field: severity
      output_field: severity_band
      keyword_rules:
        major_damage: ["Major Damage"]
        minor_damage: ["Minor Damage"]
      defaults:
        scope_note: "Source category only; not an adjudication."
    """


def _sample_input():
    return {
        "severity": "Major Damage",
        "vehicle_count": "2",
        "collision_type": "?",
        "policy_bind_date": "2014-10-17",
        "incident_date": "2015-01-25",
        "total": "60",
        "injury": "10",
        "property": "20",
        "vehicle": "30",
        "premium": "123.45",
        "approved": "yes",
        "incident_location": "private claimant address",
        "historical_label": "Y",
        "empty_export_column": "",
    }


def test_input_boundary_supports_csv_coercion_missing_values_and_explicit_ignores(
    tmp_path, monkeypatch, capsys
):
    name = _write_behavior(tmp_path, monkeypatch, "input_boundary_contract_test", _contract_source())

    lint_behavior(name)
    result, trace = run_behavior(name, _sample_input())

    assert result["severity_band"] == "major_damage"
    assert trace["decision_mode"] == "deterministic"
    assert trace["input_handling"] == {
        "ignored_fields": ["empty_export_column", "historical_label"],
        "missing_fields": ["collision_type"],
        "coerced_fields": ["approved", "injury", "premium", "property", "total", "vehicle", "vehicle_count"],
        "prompt_fields": None,
    }
    # Contract validation must not echo claim addresses or other raw input values.
    assert "private claimant address" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("total", "61", "sum_equals rule failed"),
        ("incident_date", "2014-10-16", "date_order rule failed"),
        ("vehicle_count", "11", "above maximum 10"),
    ],
)
def test_input_contract_rejects_semantic_and_range_violations(
    tmp_path, monkeypatch, field, value, message
):
    name = _write_behavior(tmp_path, monkeypatch, "input_boundary_contract_test", _contract_source())
    payload = _sample_input()
    payload[field] = value

    with pytest.raises(InputContractError, match=re.escape(message)):
        run_behavior(name, payload)


def test_unlisted_extra_columns_remain_rejected_by_default(tmp_path, monkeypatch):
    name = _write_behavior(tmp_path, monkeypatch, "input_boundary_contract_test", _contract_source())
    payload = _sample_input()
    payload["unexpected_column"] = "not silently accepted"

    with pytest.raises(InputContractError, match="unexpected fields"):
        run_behavior(name, payload)


def test_linter_rejects_missing_markers_on_required_fields(tmp_path, monkeypatch):
    name = _write_behavior(
        tmp_path,
        monkeypatch,
        "invalid_required_missing_marker",
        """
        name: invalid_required_missing_marker
        model: {provider: ollama, name: unused}
        input:
          schema:
            category:
              type: enum
              values: [a, b]
              missing_values: ["?"]
        output: {schema: {result: string}}
        """,
    )

    with pytest.raises(BehaviorDefinitionError, match="missing_values requires optional"):
        lint_behavior(name)


def test_bundled_insurance_contract_lints():
    lint_behavior("insurance_claim_triage.v1")



def test_prompt_fields_limit_model_context_without_skipping_input_validation(
    tmp_path, monkeypatch
):
    name = _write_behavior(
        tmp_path,
        monkeypatch,
        "prompt_allowlist_contract",
        """
        name: prompt_allowlist_contract
        model: {provider: ollama, name: unused-in-mocked-test}
        input:
          prompt_fields: [claim_summary]
          schema:
            claim_summary: string
            claimant_identifier: string
        output:
          schema:
            result: string
        """,
    )
    captured = {}

    def fake_call_model(model_cfg, system_prompt, user_prompt):
        captured["prompt"] = user_prompt
        return '{"result": "validated"}'

    monkeypatch.setattr(runtime_module, "call_model", fake_call_model)
    result, trace = run_behavior(
        name,
        {
            "claim_summary": "Windshield damage reported.",
            "claimant_identifier": "PRIVATE-CLAIMANT-ID",
        },
    )

    assert result == {"result": "validated"}
    assert "Windshield damage reported." in captured["prompt"]
    assert "claimant_identifier" not in captured["prompt"]
    assert "PRIVATE-CLAIMANT-ID" not in captured["prompt"]
    assert trace["input_handling"]["prompt_fields"] == ["claim_summary"]



def test_input_contract_errors_do_not_echo_raw_field_values(tmp_path, monkeypatch):
    name = _write_behavior(
        tmp_path, monkeypatch, "input_boundary_contract_test", _contract_source()
    )
    payload = _sample_input()
    payload["severity"] = "PRIVATE-CLAIMANT-DETAIL"

    with pytest.raises(InputContractError) as exc:
        run_behavior(name, payload)

    assert "PRIVATE-CLAIMANT-DETAIL" not in str(exc.value)



def test_insurance_csv_runner_is_syntax_valid():
    runner = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "insurance_claims"
        / "validate_dataset.py"
    )
    compile(runner.read_text(encoding="utf-8"), str(runner), "exec")



def test_insurance_contract_preserves_string_enums_after_yaml_loading():
    behavior = runtime_module.load_behavior("insurance_claim_triage.v1")
    schema = behavior["input"]["schema"]

    assert schema["property_damage"]["values"] == ["NO", "YES"]
    assert schema["police_report_available"]["values"] == ["NO", "YES"]
    assert "93" in schema["auto_model"]["values"]
    assert "95" in schema["auto_model"]["values"]
    assert 93 not in schema["auto_model"]["values"]
    assert 95 not in schema["auto_model"]["values"]



@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("premium", "NaN", "not a finite number"),
        ("approved", "sometimes", "not a recognized boolean literal"),
    ],
)
def test_unsafe_float_and_boolean_coercions_are_rejected(
    tmp_path, monkeypatch, field, value, message
):
    name = _write_behavior(tmp_path, monkeypatch, "input_boundary_contract_test", _contract_source())
    payload = _sample_input()
    payload[field] = value

    with pytest.raises(InputContractError, match=re.escape(message)):
        run_behavior(name, payload)
