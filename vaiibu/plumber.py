from pathlib import Path

from vaiibu.runtime import (
    run_behavior,
    lint_behavior,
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

BEHAVIORS = _discover_behaviors()

__all__ = [
    "run_behavior","lint_behavior","BehaviorDefinitionError","InputContractError",
    "OutputContractError","ValidationRuleError","ModelExecutionError",
    "_get_field_type","_is_optional","_validate_scalar_value","BEHAVIORS"
]
