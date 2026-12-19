"""Command line interface for the Plumber product by Vaiibu."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from . import BEHAVIORS, CONTRACTS, run_behavior, lint_behavior, lint_contract, validate_contract
from .core import CoreBinaryError, ensure_core_binary, run_core
from .runtime import (
    diff_behaviors,
    BehaviorDefinitionError,
    InputContractError,
    OutputContractError,
    ValidationRuleError,
    ModelExecutionError,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plumber",
        description="Plumber by Vaiibu — deterministic AI workflow contracts and Core governance.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Execute a named behavior using JSON input.")
    run.add_argument("behavior")
    run.add_argument("--input", "-i", required=True, help="JSON object or @path to a JSON file.")

    lint = sub.add_parser("lint", help="Validate a behavior definition without calling a model.")
    lint.add_argument("behavior")

    simulate = sub.add_parser("simulate", help="Render prompts without calling a model.")
    simulate.add_argument("behavior")

    diff = sub.add_parser("diff", help="Compare two behavior definitions.")
    diff.add_argument("left")
    diff.add_argument("right")

    sub.add_parser("list", help="List bundled behavior names.")

    contract = sub.add_parser("contract", help="Inspect and validate reusable input contracts.")
    contract_actions = contract.add_subparsers(dest="contract_action", required=True)
    contract_actions.add_parser("list", help="List bundled reusable contracts.")
    contract_lint = contract_actions.add_parser("lint", help="Lint one reusable contract without running a model.")
    contract_lint.add_argument("name")
    contract_validate = contract_actions.add_parser(
        "validate", help="Validate one JSON record against a reusable contract without running a model."
    )
    contract_validate.add_argument("name")
    contract_validate.add_argument("--input", "-i", required=True, help="JSON object or @path to a JSON file.")

    sub.add_parser("install-core", help="Download and verify the matching Plumber Core binary.")

    core = sub.add_parser(
        "core",
        help="Run the Rust governance proxy (downloads the matching binary on first use).",
    )
    return parser


def _read_json_argument(value: str) -> dict:
    if value.startswith("@"):
        with open(value[1:], "r", encoding="utf-8") as handle:
            raw = handle.read()
    else:
        raw = value
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON input: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Input JSON must be an object.")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # argparse normally treats options after a subcommand as options belonging
    # to the Python CLI. Intercept "core" before parsing so Rust flags can be
    # forwarded unchanged without requiring a separator ("--").
    if raw_args and raw_args[0] == "core":
        forwarded = raw_args[1:]
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        try:
            if forwarded and forwarded[0] == "install":
                print(ensure_core_binary())
                return 0
            if forwarded and forwarded[0] == "version":
                forwarded = ["--version"]
            return run_core(forwarded).returncode
        except (CoreBinaryError, OSError, subprocess.SubprocessError) as exc:
            print(f"plumber: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    args = parser.parse_args(raw_args)
    try:
        if args.command == "list":
            for behavior in BEHAVIORS:
                print(behavior)
            return 0
        if args.command == "contract":
            if args.contract_action == "list":
                for contract_name in CONTRACTS:
                    print(contract_name)
                return 0
            if args.contract_action == "lint":
                lint_contract(args.name)
                return 0
            if args.contract_action == "validate":
                _, handling = validate_contract(args.name, _read_json_argument(args.input))
                print(json.dumps({
                    "valid": True,
                    "contract": args.name,
                    "handling": handling,
                    "model_called": False,
                }, indent=2, ensure_ascii=False))
                return 0
        if args.command == "lint":
            lint_behavior(args.behavior)
            return 0
        if args.command == "simulate":
            from .runtime import load_behavior, build_system_prompt, build_user_prompt
            lint_behavior(args.behavior)
            behavior = load_behavior(args.behavior)
            print("SYSTEM PROMPT")
            print(build_system_prompt(
                behavior["output"]["schema"],
                behavior.get("instructions"),
                behavior.get("output", {}),
                behavior.get("input", {}),
            ))
            prompt_fields = behavior["input"].get("prompt_fields")
            input_schema = behavior["input"]["schema"]
            preview_fields = prompt_fields if prompt_fields is not None else list(input_schema)
            preview_input = {field: "<value>" for field in preview_fields if field in input_schema}
            print("\nUSER PROMPT TEMPLATE")
            print(build_user_prompt(preview_input))
            print(f"\nBehavior SHA-256: {behavior['__hash__']}")
            print("Prompt preview uses placeholders. No provider call was made.")
            return 0
        if args.command == "diff":
            diff_behaviors(args.left, args.right)
            return 0
        if args.command == "run":
            result, trace = run_behavior(args.behavior, _read_json_argument(args.input))
            print(json.dumps({"result": result, "trace": trace}, indent=2, ensure_ascii=False))
            return 0
        if args.command == "install-core":
            print(ensure_core_binary())
            return 0
    except (
        CoreBinaryError,
        BehaviorDefinitionError,
        InputContractError,
        OutputContractError,
        ValidationRuleError,
        ModelExecutionError,
        ValueError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"plumber: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
