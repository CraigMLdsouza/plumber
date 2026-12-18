"""Installed package and SDK smoke tests."""
import re
from pathlib import Path

import vaiibu
from vaiibu import plumber


def test_public_api_is_exported():
    assert callable(vaiibu.run_behavior)
    assert callable(vaiibu.lint_behavior)
    assert callable(plumber.run_behavior)
    assert callable(vaiibu.get_core_binary)
    assert callable(vaiibu.run_core)


def test_behavior_contracts_are_bundled():
    assert "summarize_ticket" in vaiibu.BEHAVIORS
    assert "triage_lead" in vaiibu.BEHAVIORS


def test_bundled_behavior_can_be_linted():
    vaiibu.lint_behavior("summarize_ticket")


def test_invalid_behavior_name_is_rejected():
    from vaiibu import BehaviorDefinitionError
    try:
        vaiibu.lint_behavior("../secrets")
    except BehaviorDefinitionError:
        pass
    else:
        raise AssertionError("path traversal behavior name was accepted")


def test_package_version_matches_python_project_and_rust_core():
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    cargo = (root / "plumber-rust" / "Cargo.toml").read_text(encoding="utf-8")
    py_version = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    core_version = re.search(r'^version\s*=\s*"([^"]+)"', cargo, re.MULTILINE)
    assert py_version and core_version
    assert py_version.group(1) == vaiibu.__version__ == core_version.group(1)


def test_packaged_default_core_config_exists():
    config = Path(vaiibu.__file__).parent / "configs" / "default.yaml"
    assert config.is_file()
