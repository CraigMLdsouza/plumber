from pathlib import Path

from .runtime import (
    run_behavior,
    lint_behavior,
    load_contract,
    lint_contract,
    validate_contract,
    ContractValidator,
    BehaviorDefinitionError,
    InputContractError,
    OutputContractError,
    ValidationRuleError,
    ModelExecutionError,
    _get_field_type,
    _is_optional,
    _validate_scalar_value,
)

def _discover_behaviors() -> list[str]:
    """Behavior stems bundled with the package (sorted, never stale)."""
    d = Path(__file__).parent / "behaviors"
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.yaml"))


def _discover_contracts() -> list[str]:
    """Reusable contract stems bundled with the package (sorted, never stale)."""
    d = Path(__file__).parent / "contracts"
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.yaml"))


BEHAVIORS = _discover_behaviors()
CONTRACTS = _discover_contracts()

__all__ = [
    "run_behavior","lint_behavior","load_contract","lint_contract","validate_contract","ContractValidator",
    "CONTRACTS","BehaviorDefinitionError","InputContractError",
    "OutputContractError","ValidationRuleError","ModelExecutionError",
    "_get_field_type","_is_optional","_validate_scalar_value","BEHAVIORS"
]
