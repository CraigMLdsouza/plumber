"""vaiibu - deterministic AI execution engine family.

Under this namespace we roll out many products:
- vaiibu.plumber - deterministic AI execution engine (CORE)
- vaiibu.licensing - token validation and quotas (PLANNED)
- vaiibu.tenancy - multi-tenant isolation (PLANNED)
- ...more to come
"""

# Re-export the plumber product so users can do:
#   from vaiibu.plumber import run_behavior, lint_behavior
# or:
#   from vaiibu import plumber
#   from vaiibu.plumber import run_behavior

from vaiibu.plumber import (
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

__all__ = [
    "run_behavior",
    "lint_behavior",
    "BehaviorDefinitionError",
    "InputContractError",
    "OutputContractError",
    "ValidationRuleError",
    "ModelExecutionError",
    "_get_field_type",
    "_is_optional",
    "_validate_scalar_value",
]
