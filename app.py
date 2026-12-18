"""Compatibility entry point for Plumber by Vaiibu.

The supported runtime lives in the installable vaiibu package. This module
keeps the historical app import path available while delegating all behavior
to the maintained package implementation.
"""
from vaiibu import (
    run_behavior,
    lint_behavior,
    BehaviorDefinitionError,
    InputContractError,
    OutputContractError,
    ValidationRuleError,
    ModelExecutionError,
)
from vaiibu.cli import main

__all__ = [
    "run_behavior",
    "lint_behavior",
    "BehaviorDefinitionError",
    "InputContractError",
    "OutputContractError",
    "ValidationRuleError",
    "ModelExecutionError",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
