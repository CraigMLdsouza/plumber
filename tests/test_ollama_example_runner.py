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
