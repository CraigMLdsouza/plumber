"""Installed package and SDK smoke tests."""
from pathlib import Path

import vaiibu
import vaiibu.plumber as plumber
from vaiibu.plumber import plumber as plumber_api


def test_vaiibu_is_a_native_namespace_package():
    # Product distributions must not ship a shared vaiibu/__init__.py.
    assert vaiibu.__file__ is None
    assert list(vaiibu.__path__)


def test_public_api_is_exported():
    assert callable(plumber.run_behavior)
    assert callable(plumber.lint_behavior)
    assert callable(plumber.load_contract)
    assert callable(plumber.lint_contract)
    assert callable(plumber.validate_contract)
    assert callable(plumber.ContractValidator)
    assert callable(plumber_api.run_behavior)
    assert callable(plumber.get_core_binary)
    assert callable(plumber.run_core)


def test_behavior_contracts_are_bundled():
    assert "summarize_ticket" in plumber.BEHAVIORS
    assert "triage_lead" in plumber.BEHAVIORS
    assert "insurance_claim_triage.v1" in plumber.BEHAVIORS
    assert "insurance_claims.v1" in plumber.CONTRACTS
    assert "health_claim_status_echo.v1" in plumber.BEHAVIORS


def test_bundled_behavior_can_be_linted():
    plumber.lint_behavior("summarize_ticket")


def test_reusable_contract_is_packaged_and_lints():
    assert "health_insurance_claims.v1" in plumber.CONTRACTS
    assert "insurance_claims.v1" in plumber.CONTRACTS
    plumber.lint_contract("health_insurance_claims.v1")
    plumber.lint_behavior("health_claim_status_echo.v1")


def test_invalid_behavior_name_is_rejected():
    from vaiibu.plumber import BehaviorDefinitionError
    try:
        plumber.lint_behavior("../secrets")
    except BehaviorDefinitionError:
        pass
    else:
        raise AssertionError("path traversal behavior name was accepted")


def test_package_version_matches_python_project_and_rust_core():
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (root / "plumber-rust" / "Cargo.toml").read_text(encoding="utf-8")
    py_version = next(line.split('"')[1] for line in pyproject.splitlines() if line.startswith('version = '))
    core_version = next(line.split('"')[1] for line in cargo.splitlines() if line.startswith('version = '))
    assert py_version == plumber.__version__ == core_version


def test_packaged_default_core_config_exists():
    config = Path(plumber.__file__).parent / "configs" / "default.yaml"
    assert config.is_file()
