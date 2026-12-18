"""Tests for configurable input-boundary contracts."""

import re
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from textwrap import dedent

import pytest

from vaiibu.plumber import (
    BehaviorDefinitionError,
    ContractValidator,
    InputContractError,
    lint_behavior,
    lint_contract,
    load_contract,
    validate_contract,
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


def _write_contract(tmp_path, monkeypatch, name, source):
    monkeypatch.chdir(tmp_path)
    contract_dir = tmp_path / "contracts"
    contract_dir.mkdir(exist_ok=True)
    (contract_dir / f"{name}.yaml").write_text(dedent(source), encoding="utf-8")
    return name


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
        "aliased_fields": [],
        "normalized_fields": [],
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



def test_reusable_contract_supports_aliases_normalization_and_conditional_rules(
    tmp_path, monkeypatch
):
    name = _write_contract(
        tmp_path,
        monkeypatch,
        "orders.v1",
        """
        name: orders.v1
        version: "1.0.0"
        description: Small test contract for order records.
        input:
          schema:
            order_id:
              type: string
              aliases: [legacy_order_no]
              strip: true
              pattern: "[A-Z]{2}-[0-9]{4}"
            status:
              type: enum
              values: [open, fulfilled, cancelled]
              strip: true
              lowercase: true
            amount: {type: float, coerce: true, minimum: 0}
            limit: {type: float, coerce: true, minimum: 0.01}
            active: {type: boolean, coerce: true}
            reference:
              type: string
              optional: true
              missing_values: ["", "N/A", null]
          validation:
            compare:
              - left: amount
                operator: lte
                right: limit
            required_if:
              - field: reference
                when_field: status
                equals: fulfilled
            forbidden_if:
              - field: reference
                when_field: status
                equals: cancelled
        """,
    )

    lint_contract(name)
    prepared, handling = validate_contract(
        name,
        {
            "legacy_order_no": " AB-1234 ",
            "status": "OPEN",
            "amount": "12.50",
            "limit": "20.00",
            "active": "yes",
            "reference": "N/A",
        },
    )

    assert prepared == {
        "order_id": "AB-1234",
        "status": "open",
        "amount": 12.5,
        "limit": 20.0,
        "active": True,
    }
    assert handling["aliased_fields"] == ["legacy_order_no->order_id"]
    assert handling["normalized_fields"] == ["order_id", "status"]
    assert handling["missing_fields"] == ["reference"]
    assert handling["coerced_fields"] == ["active", "amount", "limit"]


def test_reusable_contract_required_if_and_forbidden_if_are_enforced(
    tmp_path, monkeypatch
):
    name = _write_contract(
        tmp_path,
        monkeypatch,
        "conditional.v1",
        """
        name: conditional.v1
        version: "1.0.0"
        input:
          schema:
            status: {type: enum, values: [approved, rejected]}
            reason: {type: string, optional: true, missing_values: [""]}
          validation:
            required_if:
              - field: reason
                when_field: status
                equals: rejected
            forbidden_if:
              - field: reason
                when_field: status
                equals: approved
        """,
    )

    with pytest.raises(InputContractError, match="required_if"):
        validate_contract(name, {"status": "rejected", "reason": ""})
    with pytest.raises(InputContractError, match="forbidden_if"):
        validate_contract(name, {"status": "approved", "reason": "not allowed"})


def test_reusable_contract_rejects_ambiguous_aliases(tmp_path, monkeypatch):
    name = _write_contract(
        tmp_path,
        monkeypatch,
        "aliases.v1",
        """
        name: aliases.v1
        version: "1.0.0"
        input:
          schema:
            canonical: {type: string, aliases: [old_name]}
        """,
    )

    with pytest.raises(InputContractError, match="supplied together with alias"):
        validate_contract(name, {"canonical": "A", "old_name": "A"})


def test_behavior_can_reference_reusable_contract_without_embedding_schema(
    tmp_path, monkeypatch
):
    _write_contract(
        tmp_path,
        monkeypatch,
        "status_contract.v1",
        """
        name: status_contract.v1
        version: "1.0.0"
        input:
          schema:
            status: {type: enum, values: [approved, rejected]}
        """,
    )
    behavior_name = _write_behavior(
        tmp_path,
        monkeypatch,
        "reuse_contract_behavior",
        """
        name: reuse_contract_behavior
        contract: status_contract.v1
        model: {provider: ollama, name: not-called-by-deterministic-path}
        output:
          schema:
            recorded_status:
              type: enum
              values: [approved, rejected]
        deterministic:
          enabled: true
          input_field: status
          output_field: recorded_status
          keyword_rules:
            approved: ["approved"]
            rejected: ["rejected"]
        """,
    )

    lint_behavior(behavior_name)
    result, trace = run_behavior(behavior_name, {"status": "approved"})
    assert result == {"recorded_status": "approved"}
    assert trace["contract"]["name"] == "status_contract.v1"
    assert trace["contract"]["version"] == "1.0.0"
    assert len(trace["contract"]["hash"]) == 64


def test_bundled_health_claim_contract_and_referencing_behavior_lint():
    lint_contract("health_insurance_claims.v1")
    lint_behavior("health_claim_status_echo.v1")
    contract = load_contract("health_insurance_claims.v1")
    assert len(contract["input"]["schema"]) == 58


def test_health_claim_contract_validates_financial_integrity_without_model():
    contract = load_contract("health_insurance_claims.v1")
    record = {}
    for field, spec in contract["input"]["schema"].items():
        field_type = spec.get("type", "string") if isinstance(spec, dict) else spec
        if field_type == "enum":
            if not spec.get("optional", False):
                record[field] = spec["values"][0]
        elif field_type == "boolean":
            record[field] = False
        elif field_type == "integer":
            record[field] = max(1, int(spec.get("minimum", 0)))
        elif field_type == "float":
            record[field] = max(1.0, float(spec.get("minimum", 0)))
        elif field_type == "string":
            if not spec.get("optional", False):
                record[field] = "sample"
        elif field_type == "datetime":
            record[field] = "2026-01-01"

    record.update({
        "sum_insured_inr": 200.0,
        "claim_amount_inr": 100,
        "standard_rate_inr": 100,
        "settled_amount_inr": 50,
        "settlement_ratio_pct": 50.0,
        "claim_coverage_ratio": 50.0,
        "standard_rate_deviation_pct": 0.0,
        "claim_status": "Approved",
        "claim_settlement_type": "Partial",
    })
    validator = ContractValidator("health_insurance_claims.v1")
    prepared, handling = validator.validate(record)
    prepared_again, _ = validator.validate(record)
    assert prepared["settled_amount_inr"] == 50
    assert prepared_again == prepared
    assert handling["prompt_fields"] == []


def test_contract_cli_commands_are_registered():
    from vaiibu.plumber.cli import build_parser

    args = build_parser().parse_args(["contract", "validate", "health_insurance_claims.v1", "--input", "{}"])
    assert args.command == "contract"
    assert args.contract_action == "validate"



def test_starter_contract_template_can_be_copied_and_linted(tmp_path, monkeypatch):
    template = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "contracts"
        / "starter.v1.yaml"
    )
    name = _write_contract(
        tmp_path,
        monkeypatch,
        "order_record.v1",
        template.read_text(encoding="utf-8"),
    )
    lint_contract(name)
    prepared, _ = validate_contract(
        name,
        {
            "legacy_order_no": "AB-123456",
            "status": "FULFILLED",
            "quantity": "3",
            "minimum_order_quantity": "2",
            "unit_price": "5.00",
            "amount_limit": "20.00",
            "list_amount": "100.00",
            "discount_amount": "10.00",
            "discount_pct": "10.0",
            "active": "yes",
            "optional_reference": "REF-22",
        },
    )
    assert prepared["order_id"] == "AB-123456"
    assert prepared["status"] == "fulfilled"
    assert prepared["quantity"] == 3



def test_health_claim_contract_handles_raw_na_sentinel_and_reason_enum():
    validator = ContractValidator("health_insurance_claims.v1")
    base = {}
    schema = validator.contract["input"]["schema"]
    for field, spec in schema.items():
        field_type = spec.get("type", "string") if isinstance(spec, dict) else spec
        if field_type == "enum":
            base[field] = spec["values"][0]
        elif field_type == "boolean":
            base[field] = "false"
        elif field_type == "integer":
            base[field] = str(max(1, int(spec.get("minimum", 0))))
        elif field_type == "float":
            base[field] = str(max(1.0, float(spec.get("minimum", 0))))
        elif field_type == "string" and not spec.get("optional", False):
            base[field] = "sample"

    base.update({
        "sum_insured_inr": "200.00",
        "claim_amount_inr": "100",
        "standard_rate_inr": "100",
        "settled_amount_inr": "50",
        "settlement_ratio_pct": "50.00",
        "claim_coverage_ratio": "50.00",
        "standard_rate_deviation_pct": "0.00",
        "claim_status": "Approved",
        "claim_settlement_type": "Partial",
        "rejection_reason": "N/A",
    })
    prepared, handling = validator.validate(base)
    assert "rejection_reason" not in prepared
    assert "rejection_reason" in handling["missing_fields"]

    rejected = dict(base)
    rejected["claim_status"] = "Rejected"
    rejected["claim_settlement_type"] = "Rejected"
    rejected["rejection_reason"] = "Fraud_Detected"
    prepared_rejected, _ = validator.validate(rejected)
    assert prepared_rejected["rejection_reason"] == "Fraud_Detected"

    missing_reason = dict(rejected)
    missing_reason["rejection_reason"] = "N/A"
    with pytest.raises(InputContractError, match="required_if"):
        validator.validate(missing_reason)

    invalid_reason = dict(rejected)
    invalid_reason["rejection_reason"] = "Unlisted_Reason"
    with pytest.raises(InputContractError, match="declared enum"):
        validator.validate(invalid_reason)



def test_both_vehicle_and_health_insurance_contracts_lint_as_reusable_resources():
    lint_contract("insurance_claims.v1")
    lint_behavior("insurance_claim_triage.v1")
    vehicle_contract = load_contract("insurance_claims.v1")
    schema = vehicle_contract["input"]["schema"]
    assert "None" in schema["authorities_contacted"]["values"]
    assert schema["collision_type"]["missing_values"] == ["?"]
    assert schema["property_damage"]["missing_values"] == ["?"]
    assert schema["police_report_available"]["missing_values"] == ["?"]
