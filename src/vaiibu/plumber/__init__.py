"""Public Python API for Plumber, a Vaiibu product."""
from ._version import __version__
from .plumber import (
    BEHAVIORS,
    CONTRACTS,
    run_behavior,
    lint_behavior,
    load_contract,
    lint_contract,
    validate_contract,
    BehaviorDefinitionError,
    InputContractError,
    OutputContractError,
    ValidationRuleError,
    ModelExecutionError,
)
from .core import (
    CORE_VERSION,
    CoreBinaryError,
    get_platform_target,
    get_core_binary,
    ensure_core_binary,
    run_core,
    start_core,
)

__all__ = [
    "__version__",
    "CORE_VERSION",
    "BEHAVIORS",
    "CONTRACTS",
    "run_behavior",
    "lint_behavior",
    "load_contract",
    "lint_contract",
    "validate_contract",
    "BehaviorDefinitionError",
    "InputContractError",
    "OutputContractError",
    "ValidationRuleError",
    "ModelExecutionError",
    "CoreBinaryError",
    "get_platform_target",
    "get_core_binary",
    "ensure_core_binary",
    "run_core",
    "start_core",
]
