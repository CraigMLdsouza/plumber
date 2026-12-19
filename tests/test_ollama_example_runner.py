"""Smoke tests for the checked-in Ollama claims example runner."""
import importlib.util
import json
import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "examples" / "health_insurance_claims" / "ollama_claims_agent.py"
SPEC = importlib.util.spec_from_file_location("plumber_ollama_claims_example", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


def test_runner_module_compiles_and_imports():
    assert RUNNER.BEHAVIOR == "health_claim_review.v1"
    assert RUNNER.CONTRACT == "health_insurance_claims.v1"


def test_runner_resume_is_scoped_to_model_and_behavior_fingerprint(tmp_path):
    output = tmp_path / "results.jsonl"
    rows = [
        {
            "row_number": 2,
            "model": "qwen2.5:7b",
            "behavior_fingerprint": "behavior-a",
            "input_sha256": "row-a",
            "status": "completed",
        },
        {
            "row_number": 3,
            "model": "qwen2.5-coder:7b",
            "behavior_fingerprint": "behavior-a",
            "input_sha256": "row-b",
            "status": "completed",
        },
    ]
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    done = RUNNER.load_done(output, "qwen2.5:7b", "behavior-a")
    assert done == {2: "row-a"}
    with pytest.raises(RUNNER.AgentError, match="different model or behavior version"):
        RUNNER.ensure_output_compatible(output, "qwen2.5:7b", "behavior-a")


def test_runner_accepts_matching_existing_output(tmp_path):
    output = tmp_path / "results.jsonl"
    output.write_text(json.dumps({
        "row_number": 2,
        "model": "qwen2.5:7b",
        "behavior_fingerprint": "behavior-a",
        "status": "completed",
    }) + "\n", encoding="utf-8")
    RUNNER.ensure_output_compatible(output, "qwen2.5:7b", "behavior-a")


def test_example_behavior_lints_against_its_project_contract(tmp_path):
    behavior_fingerprint = RUNNER.prepare_workspace(
        tmp_path, "qwen2.5:7b", "http://127.0.0.1:11434", 4096, 450, "10m", 0.0, None
    )
    assert isinstance(behavior_fingerprint, str) and len(behavior_fingerprint) == 64
    previous_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        RUNNER.lint_behavior(RUNNER.BEHAVIOR)
    finally:
        os.chdir(previous_cwd)


def test_working_directory_is_restored_even_when_work_fails(tmp_path):
    original = Path.cwd()
    with pytest.raises(RuntimeError, match="simulate failure"):
        with RUNNER.working_directory(tmp_path):
            assert Path.cwd() == tmp_path
            raise RuntimeError("simulate failure")
    assert Path.cwd() == original


def test_runtime_diagnostics_warns_on_cpu_only_ollama(monkeypatch, capsys):
    from types import SimpleNamespace
    from unittest.mock import patch

    responses = [
        SimpleNamespace(
            stdout="NAME ID SIZE PROCESSOR CONTEXT RUNNER UNTIL\nqwen2.5:7b id 5.1 GB 100% CPU 4096 llama.cpp 10m",
            stderr="", returncode=0,
        ),
        SimpleNamespace(
            stdout="NVIDIA GeForce RTX 4060 Laptop GPU, 551.61, 8188, 0, 0",
            stderr="", returncode=0,
        ),
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with patch.object(RUNNER.subprocess, "run", side_effect=responses):
        diagnostics = RUNNER.runtime_diagnostics()
    assert "gpu_warning" in diagnostics
    assert diagnostics["cuda_visible_devices"] == "0"
    assert "CPU only" in capsys.readouterr().out


def test_report_aggregation_includes_resumed_results(tmp_path):
    output = tmp_path / "results.jsonl"
    rows = [
        {
            "status": "completed",
            "behavior_fingerprint": "behavior-a",
            "model": "qwen2.5:7b",
            "result": {"review_priority": "medium"},
            "trace": {"latency_ms": 1200},
        },
        {
            "status": "completed",
            "behavior_fingerprint": "behavior-a",
            "model": "qwen2.5:7b",
            "result": {"review_priority": "high"},
            "trace": {"latency_ms": 2400},
        },
        {
            "status": "completed",
            "behavior_fingerprint": "other-behavior",
            "model": "qwen2.5:7b",
            "result": {"review_priority": "low"},
            "trace": {"latency_ms": 999},
        },
    ]
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = RUNNER.summarize_results(output, "behavior-a")
    assert summary["completed"] == 2
    assert summary["priority_counts"] == {"medium": 1, "high": 1}
    assert summary["latencies_ms"] == [1200.0, 2400.0]



def test_BHV_04_config_precedence_is_cli_then_environment_then_yaml_then_default():
    from argparse import Namespace

    args = Namespace(
        model=None, ollama_url=None, num_ctx=None, num_predict=2048,
        temperature=None, keep_alive=None, num_gpu=None,
    )
    behavior = {
        "model": {
            "name": "yaml-model",
            "base_url": "http://127.0.0.1:11434",
            "temperature": 0.25,
            "keep_alive": "5m",
            "options": {"num_ctx": 6144, "num_predict": 700, "num_gpu": 12},
        }
    }
    values, sources = RUNNER.resolve_effective_options(
        args,
        behavior,
        {"PLUMBER_MODEL": "env-model", "PLUMBER_NUM_CTX": "8192"},
    )
    assert values == {
        "model": "env-model",
        "ollama_url": "http://127.0.0.1:11434",
        "num_ctx": 8192,
        "num_predict": 2048,
        "temperature": 0.25,
        "keep_alive": "5m",
        "num_gpu": 12,
    }
    assert sources["model"] == "environment"
    assert sources["num_ctx"] == "environment"
    assert sources["num_predict"] == "cli"
    assert sources["temperature"] == "behavior_yaml"
    values, sources = RUNNER.resolve_effective_options(
        Namespace(model=None, ollama_url=None, num_ctx=None, num_predict=None,
                  temperature=None, keep_alive=None, num_gpu=None),
        {"model": {}},
        {},
    )
    assert values["num_ctx"] == 4096
    assert sources["num_ctx"] == "default"


def test_RES_05_report_aggregation_uses_latest_record_per_row(tmp_path):
    output = tmp_path / "results.jsonl"
    rows = [
        {
            "row_number": 2,
            "behavior_fingerprint": "behavior-a",
            "status": "completed",
            "result": {"review_priority": "high"},
            "trace": {"latency_ms": 900},
        },
        {
            "row_number": 2,
            "behavior_fingerprint": "behavior-a",
            "status": "failed",
            "error_type": "ModelExecutionError",
            "error": "latest attempt failed",
        },
        {
            "row_number": 3,
            "behavior_fingerprint": "behavior-a",
            "status": "completed",
            "result": {"review_priority": "low"},
            "trace": {"latency_ms": 400},
        },
    ]
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = RUNNER.summarize_results(output, "behavior-a")
    assert summary["completed"] == 1
    assert summary["model_failed"] == 1
    assert summary["priority_counts"] == {"low": 1}
    assert summary["latencies_ms"] == [400.0]



def test_bare_environment_ollama_host_is_normalized_to_http():
    from argparse import Namespace

    args = Namespace(
        model=None, ollama_url=None, num_ctx=None, num_predict=None,
        temperature=None, keep_alive=None, num_gpu=None,
    )
    values, sources = RUNNER.resolve_effective_options(
        args, {"model": {}}, {"OLLAMA_HOST": "127.0.0.1:11434"}
    )
    assert values["ollama_url"] == "http://127.0.0.1:11434"
    assert sources["ollama_url"] == "environment"



def test_CON_01_csv_header_preflight_rejects_missing_required_columns_before_inference(tmp_path):
    contract = {
        "input": {
            "extra_fields": "reject",
            "schema": {
                "claim_id": {"type": "string"},
                "status": {"type": "string"},
                "optional_note": {"type": "string", "optional": True},
            },
        }
    }
    csv_path = tmp_path / "missing.csv"
    csv_path.write_text("claim_id,optional_note\nC-1,hello\n", encoding="utf-8")

    with pytest.raises(RUNNER.AgentError, match="status"):
        RUNNER.validate_csv_header(csv_path, contract)


def test_csv_header_preflight_accepts_alias_and_rejects_duplicate_columns(tmp_path):
    contract = {
        "input": {
            "extra_fields": "reject",
            "schema": {
                "claim_id": {"type": "string", "aliases": ["legacy_id"]},
                "status": {"type": "string"},
            },
        }
    }
    alias_csv = tmp_path / "alias.csv"
    alias_csv.write_text("legacy_id,status\nC-1,open\n", encoding="utf-8")
    assert RUNNER.validate_csv_header(alias_csv, contract) == ["claim_id", "status"]

    different_case_csv = tmp_path / "different-case.csv"
    different_case_csv.write_text("CLAIM_ID,Status\\nC-2,open\\n", encoding="utf-8")
    assert RUNNER.validate_csv_header(different_case_csv, contract) == ["claim_id", "status"]

    duplicate_csv = tmp_path / "duplicate.csv"
    duplicate_csv.write_text("claim_id,status,status\nC-1,open,closed\n", encoding="utf-8")
    with pytest.raises(RUNNER.AgentError, match="duplicate"):
        RUNNER.validate_csv_header(duplicate_csv, contract)


def test_csv_header_preflight_ignores_extra_columns_only_when_contract_allows_it(tmp_path):
    contract = {
        "input": {
            "extra_fields": "ignore",
            "schema": {"claim_id": {"type": "string"}},
        }
    }
    csv_path = tmp_path / "extra.csv"
    csv_path.write_text("claim_id,export_note\nC-1,ignored\n", encoding="utf-8")
    assert RUNNER.validate_csv_header(csv_path, contract) == ["claim_id", "export_note"]



def test_RES_01_append_jsonl_repairs_a_torn_final_record(tmp_path):
    output = tmp_path / "results.jsonl"
    output.write_bytes(b'{"row_number": 2, "status": "completed"')
    RUNNER.append_jsonl(output, {"row_number": 3, "status": "completed"})

    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1]) == {"row_number": 3, "status": "completed"}


def test_SEC_01_output_path_guard_rejects_parent_traversal_and_symlink_components(tmp_path):
    assert RUNNER.path_contains_symlink_or_traversal(tmp_path / ".." / "outside.jsonl")

    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "linked"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this platform")
    assert RUNNER.path_contains_symlink_or_traversal(link / "results.jsonl")
