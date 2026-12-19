#!/usr/bin/env python3
"""Run the health-claims example through Plumber's Ollama behavior runtime.

From the repository root:
  python -m pip install -e ".[ollama]"
  ollama serve
  ollama pull qwen2.5:7b
  python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --limit 25

The runner validates the complete CSV row with Plumber, but the example contract
allows only explicitly listed pre-decision fields into the model prompt. Results
are resumable JSONL and do not contain raw source rows.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import os
import sys
import shutil
import subprocess
import tempfile
import statistics
import urllib.error
import urllib.parse
import urllib.request
import time
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import yaml

from vaiibu.plumber import (
    __version__,
    BehaviorDefinitionError,
    InputContractError,
    ModelExecutionError,
    OutputContractError,
    ValidationRuleError,
    lint_behavior,
    run_behavior,
)

EXAMPLE_DIR = Path(__file__).resolve().parent
BEHAVIOR = "health_claim_review.v1"
CONTRACT = "health_insurance_claims.v1"
DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


class AgentError(RuntimeError):
    """A local runner setup or orchestration error."""


@contextmanager
def working_directory(path: Path):
    """Temporarily change directory and restore it before surrounding cleanup runs."""
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


def request_json(url: str, method: str = "GET", payload: dict | None = None,
                 timeout: float = 60) -> Any:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", "replace")
        raise AgentError(f"Ollama HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise AgentError(
            f"Cannot reach Ollama at {url}. Start it with ollama serve. "
            f"Details: {exc.reason}"
        ) from exc


def ensure_model(base_url: str, model: str, pull: bool) -> None:
    tags = request_json(base_url.rstrip("/") + "/api/tags")
    names = {item.get("name", "") for item in tags.get("models", [])}
    if model in names:
        print(f"[ollama] Model ready: {model}")
        return
    if not pull:
        raise AgentError(
            f"Model {model!r} is not installed. Run ollama pull {model} "
            "or pass --pull-model."
        )

    print(f"[ollama] Pulling {model}...")
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/pull",
        data=json.dumps({"name": model, "stream": True}).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            for line in response:
                if not line.strip():
                    continue
                item = json.loads(line.decode("utf-8"))
                status = item.get("status")
                total, completed = item.get("total"), item.get("completed")
                if status and isinstance(total, int) and total > 0 and isinstance(completed, int):
                    print(f"\r[ollama] {status}: {completed * 100 // total}%", end="", flush=True)
                elif status:
                    print(f"[ollama] {status}")
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        raise AgentError(f"Could not pull Ollama model {model!r}: {exc}") from exc
    print("\n[ollama] Pull complete.")


def runtime_diagnostics() -> dict[str, str]:
    """Report real Ollama placement; Ollama itself manages GPU offload."""
    diagnostics: dict[str, str] = {}
    commands = {
        "ollama_ps": ["ollama", "ps"],
        "nvidia_smi": [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
    }
    for key, command in commands.items():
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=10, check=False
            )
            output = (result.stdout or result.stderr).strip()
            diagnostics[key] = output or f"command exited {result.returncode} without output"
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            diagnostics[key] = f"unavailable: {exc}"

    print("[runtime] Ollama model placement (PROCESSOR is the authoritative offload view):")
    print(diagnostics["ollama_ps"])
    print("[gpu] NVIDIA device telemetry:")
    print(diagnostics["nvidia_smi"])
    diagnostics["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    if "100% CPU" in diagnostics["ollama_ps"].upper():
        diagnostics["gpu_warning"] = (
            "Ollama loaded the model entirely in system RAM. Check the NVIDIA driver "
            "(Windows requirement: 551.61 or newer), make sure CUDA_VISIBLE_DEVICES "
            "does not hide the GPU, fully quit/restart Ollama after driver changes, "
            "and inspect %LOCALAPPDATA%\\Ollama\\server.log."
        )
        print("[gpu] WARNING: Ollama is using CPU only; this run is not GPU-accelerated.")
        print("[gpu] Check driver version, CUDA_VISIBLE_DEVICES, restart Ollama, then inspect its server log.")
    elif "PROCESSOR" not in diagnostics["ollama_ps"].upper() and "NAME" not in diagnostics["ollama_ps"].upper():
        diagnostics["gpu_warning"] = "No model is currently shown by ollama ps; placement will be visible after the first inference."
    print("[gpu] GPU offload is managed by Ollama; this report verifies placement, not a forced mode.")
    return diagnostics


def fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_done(path: Path, model: str, behavior_fingerprint: str) -> dict[int, str]:
    """Resume only the latest completed record for each row when fingerprints match."""
    latest: dict[int, dict] = {}
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                item = json.loads(line)
                if (
                    item.get("model") == model
                    and item.get("behavior_fingerprint") == behavior_fingerprint
                ):
                    latest[int(item["row_number"])] = item
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
    return {
        row_number: item["input_sha256"]
        for row_number, item in latest.items()
        if item.get("status") == "completed" and isinstance(item.get("input_sha256"), str)
    }


def ensure_output_compatible(path: Path, model: str, behavior_fingerprint: str) -> None:
    """Prevent old runs from another model/behavior being mixed into one JSONL file."""
    if not path.exists():
        return
    conflicts = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("status") != "completed":
                continue
            if (
                item.get("model") != model
                or item.get("behavior_fingerprint") != behavior_fingerprint
            ):
                conflicts.append(line_number)
                if len(conflicts) >= 5:
                    break
    if conflicts:
        raise AgentError(
            "The output file already contains completed rows from a different model "
            "or behavior version (or from the older standalone runner). Choose a new "
            "--output/--report path for this experiment, or use --no-resume with a "
            "dedicated output file."
        )


def summarize_results(path: Path, behavior_fingerprint: str) -> dict[str, Any]:
    """Aggregate the latest durable record per source row (latest-record-wins)."""
    counts = Counter()
    priorities = Counter()
    latencies: list[float] = []
    errors: list[dict] = []
    latest: dict[tuple[str, int], dict] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    item = json.loads(line)
                    if item.get("behavior_fingerprint") != behavior_fingerprint:
                        continue
                    if item.get("row_number") is None:
                        # Older result fixtures predate row_number; count each
                        # legacy line independently rather than dropping it.
                        key = ("legacy_line", line_number)
                    else:
                        key = ("row", int(item["row_number"]))
                    latest[key] = item
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue

    for row_key, item in latest.items():
        row_number = item.get("row_number", row_key[1])
        status = item.get("status")
        if status == "completed":
            counts["completed"] += 1
            result = item.get("result") or {}
            priority = result.get("review_priority")
            if isinstance(priority, str):
                priorities[priority] += 1
            trace = item.get("trace") or {}
            latency = trace.get("latency_ms")
            if isinstance(latency, (int, float)) and not isinstance(latency, bool):
                latencies.append(float(latency))
        elif status == "contract_rejected":
            counts["contract_rejected"] += 1
            if len(errors) < 100:
                errors.append({
                    "row_number": row_number,
                    "type": "InputContractError",
                    "error": item.get("error", "Contract rejected"),
                })
        elif status == "failed":
            counts["model_failed"] += 1
            if len(errors) < 100:
                errors.append({
                    "row_number": row_number,
                    "type": item.get("error_type", "ModelExecutionError"),
                    "error": item.get("error", "Model execution failed"),
                })
    return {
        "completed": counts["completed"],
        "contract_rejected": counts["contract_rejected"],
        "model_failed": counts["model_failed"],
        "priority_counts": dict(priorities),
        "latencies_ms": latencies,
        "errors": errors,
    }

def append_jsonl(path: Path, item: dict) -> None:
    # A process can die after writing part of the final JSONL record. Add a
    # separator before the next append so the next durable record is recoverable.
    if path.exists() and path.stat().st_size:
        with path.open("rb") as existing:
            existing.seek(-1, os.SEEK_END)
            if existing.read(1) != b"\n":
                with path.open("ab") as repair:
                    repair.write(b"\n")
                    repair.flush()
                    os.fsync(repair.fileno())
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    if os.name != "nt":
        try:
            path.chmod(0o600)
        except OSError:
            pass


def prepare_workspace(
    workspace: Path,
    model: str,
    ollama_url: str,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
    temperature: float,
    num_gpu: int | None,
    allow_remote: bool = False,
) -> str:
    """Copy this example's YAML into an isolated project directory and apply CLI overrides."""
    contract_source = EXAMPLE_DIR / "contracts" / f"{CONTRACT}.yaml"
    behavior_source = EXAMPLE_DIR / "behaviors" / f"{BEHAVIOR}.yaml"
    if not contract_source.is_file() or not behavior_source.is_file():
        raise AgentError("Example contract/behavior files are missing from the repository.")

    (workspace / "contracts").mkdir(parents=True, exist_ok=True)
    (workspace / "behaviors").mkdir(parents=True, exist_ok=True)
    contract_target = workspace / "contracts" / contract_source.name
    behavior_target = workspace / "behaviors" / behavior_source.name
    shutil.copy2(contract_source, contract_target)

    behavior_data = yaml.safe_load(behavior_source.read_text(encoding="utf-8"))
    model_config = behavior_data["model"]
    model_config["name"] = model
    model_config["base_url"] = ollama_url.rstrip("/")
    model_config["allow_remote"] = allow_remote
    model_config["temperature"] = temperature
    model_config["keep_alive"] = keep_alive
    options = dict(model_config.get("options", {}))
    options.update({"num_ctx": num_ctx, "num_predict": num_predict})
    if num_gpu is not None:
        options["num_gpu"] = num_gpu
    model_config["options"] = options
    behavior_target.write_text(
        yaml.safe_dump(behavior_data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    # Changing prompt text, rules, allow-listed fields, model, or options
    # invalidates resume so comparisons cannot silently reuse stale results.
    return fingerprint({
        "behavior": behavior_target.read_text(encoding="utf-8"),
        "contract": contract_target.read_text(encoding="utf-8"),
    })


def resolve_effective_options(args: argparse.Namespace, behavior_data: dict, environ=None):
    """Resolve CLI > environment > behavior YAML > hard-coded fallback."""
    environ = os.environ if environ is None else environ
    model_config = behavior_data.get("model", {})
    model_options = model_config.get("options", {}) or {}
    values = {}
    sources = {}

    specs = {
        "model": ("PLUMBER_MODEL", model_config.get("name"), DEFAULT_MODEL, str),
        "ollama_url": ("OLLAMA_HOST", model_config.get("base_url"), DEFAULT_OLLAMA_URL, str),
        "num_ctx": ("PLUMBER_NUM_CTX", model_options.get("num_ctx"), 4096, int),
        "num_predict": ("PLUMBER_NUM_PREDICT", model_options.get("num_predict"), 450, int),
        "temperature": ("PLUMBER_TEMPERATURE", model_config.get("temperature"), 0.0, float),
        "keep_alive": ("PLUMBER_KEEP_ALIVE", model_config.get("keep_alive"), "10m", str),
        "num_gpu": ("PLUMBER_NUM_GPU", model_options.get("num_gpu"), None, int),
    }
    for name, (env_name, yaml_value, fallback, converter) in specs.items():
        cli_value = getattr(args, name, None)
        if cli_value is not None:
            values[name], sources[name] = converter(cli_value), "cli"
        elif environ.get(env_name) not in (None, ""):
            try:
                values[name], sources[name] = converter(environ[env_name]), "environment"
            except (TypeError, ValueError) as exc:
                raise AgentError(f"Invalid {env_name} value: expected {converter.__name__}.") from exc
        elif yaml_value is not None:
            values[name], sources[name] = converter(yaml_value), "behavior_yaml"
        else:
            values[name], sources[name] = fallback, "default"
    if isinstance(values.get("ollama_url"), str) and "://" not in values["ollama_url"]:
        values["ollama_url"] = "http://" + values["ollama_url"]
    return values, sources


def path_contains_symlink_or_traversal(path: Path) -> bool:
    """Reject parent traversal and any symlink component in an output path."""
    if ".." in path.parts:
        return True
    current = Path(path.anchor) if path.is_absolute() else Path.cwd()
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def validate_csv_header(csv_path: Path, contract_data: dict) -> list[str]:
    """Preflight CSV headers before any Ollama chat request is made."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            headers = next(reader)
        except StopIteration as exc:
            raise AgentError("CSV is empty and has no header.") from exc

    if not headers or all(not str(value).strip() for value in headers):
        raise AgentError("CSV has no usable header.")
    trimmed = [str(value).strip() for value in headers]
    input_config = contract_data.get("input", {})
    schema = input_config.get("schema", {})
    canonical = set(schema)
    canonical_by_casefold = {field.casefold(): field for field in canonical}
    alias_by_casefold = {
        alias.casefold(): field
        for field, spec in schema.items()
        if isinstance(spec, dict)
        for alias in spec.get("aliases", [])
    }
    ignored_by_casefold = {
        field.casefold(): field for field in input_config.get("ignore_fields", [])
    }
    # Canonicalize case variants and aliases before duplicate detection. This
    # prevents case-only or alias/canonical duplicate columns from overwriting
    # each other in csv.DictReader.
    normalized = [
        canonical_by_casefold.get(
            name.casefold(),
            alias_by_casefold.get(
                name.casefold(),
                ignored_by_casefold.get(name.casefold(), name),
            ),
        )
        for name in trimmed
    ]
    duplicates = sorted({name for name in normalized if normalized.count(name) > 1})
    if duplicates:
        raise AgentError(f"CSV contains duplicate header(s) after normalization: {duplicates}")

    ignored = set(input_config.get("ignore_fields", []))
    allowed_headers = canonical | ignored
    provided = set(normalized)

    missing = []
    for field, spec in schema.items():
        if isinstance(spec, dict) and spec.get("optional", False):
            continue
        aliases = spec.get("aliases", []) if isinstance(spec, dict) else []
        if field not in provided and not any(alias in provided for alias in aliases):
            missing.append(field)
    if missing:
        raise AgentError(
            "CSV is missing required contract column(s): " + ", ".join(sorted(missing))
        )

    extras = sorted(provided - allowed_headers)
    if extras and input_config.get("extra_fields", "reject") != "ignore":
        raise AgentError(
            "CSV contains unknown column(s) not declared by the input contract: "
            + ", ".join(extras)
        )
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="CSV containing the full claims schema.")
    parser.add_argument("--model", default=None, help="Override the behavior YAML model.")
    parser.add_argument("--ollama-url", default=None, help="Override the behavior YAML Ollama endpoint.")
    parser.add_argument("--allow-remote", action="store_true",
                        help="Explicitly permit sending allowlisted prompt fields to a remote Ollama endpoint.")
    parser.add_argument("--pull-model", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Maximum NEW attempts, including failed attempts; 0 means all.")
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--num-predict", type=int, default=None)
    parser.add_argument("--num-gpu", type=int, default=None,
                        help="Optional GPU-layer override (for example 99); default lets Ollama decide.")
    parser.add_argument("--keep-alive", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("ollama-claims-results.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("ollama-claims-report.json"))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="Rebuild the aggregate report from existing results without calling Ollama.")
    args = parser.parse_args()
    behavior_source = EXAMPLE_DIR / "behaviors" / f"{BEHAVIOR}.yaml"
    behavior_defaults = yaml.safe_load(behavior_source.read_text(encoding="utf-8"))
    effective_options, option_sources = resolve_effective_options(args, behavior_defaults)
    for key, value in effective_options.items():
        setattr(args, key, value)
    args.option_sources = option_sources

    source_csv = args.csv_path.expanduser().resolve()
    original_cwd = Path.cwd()
    output_path = (original_cwd / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    report_path = (original_cwd / args.report).resolve() if not args.report.is_absolute() else args.report.resolve()
    if not source_csv.is_file():
        parser.error(f"CSV not found: {source_csv}")
    contract_source = EXAMPLE_DIR / "contracts" / f"{CONTRACT}.yaml"
    contract_data_preflight = yaml.safe_load(contract_source.read_text(encoding="utf-8"))
    try:
        preflight_headers = validate_csv_header(source_csv, contract_data_preflight)
    except AgentError as exc:
        parser.error(str(exc))
    if source_csv in {output_path, report_path}:
        parser.error("Output files cannot overwrite the input CSV.")
    if output_path == report_path:
        parser.error("--output and --report must be different files.")
    raw_output = args.output if args.output.is_absolute() else original_cwd / args.output
    raw_report = args.report if args.report.is_absolute() else original_cwd / args.report
    if (
        path_contains_symlink_or_traversal(raw_output)
        or path_contains_symlink_or_traversal(raw_report)
    ):
        parser.error("Output and report paths must not traverse parent directories or symlinks.")
    if args.limit < 0 or args.pause < 0 or args.num_ctx < 512 or args.num_predict < 32:
        parser.error("--limit/--pause must be >= 0; --num-ctx >= 512; --num-predict >= 32.")
    if args.num_gpu is not None and args.num_gpu < 0:
        parser.error("--num-gpu must be >= 0.")
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2.")
    if args.report_only and args.no_resume:
        parser.error("--report-only cannot be combined with --no-resume.")

    endpoint = urllib.parse.urlparse(args.ollama_url)
    endpoint_host = (endpoint.hostname or "").rstrip(".").lower()
    try:
        is_local = endpoint_host == "localhost" or ipaddress.ip_address(endpoint_host).is_loopback
    except ValueError:
        is_local = endpoint_host == "localhost"
    if not is_local and not args.allow_remote:
        parser.error(
            "Remote Ollama endpoints are disabled by default. Review the destination and pass --allow-remote explicitly."
        )
    if not is_local:
        print("[privacy] WARNING: --allow-remote enabled; allowlisted prompt fields will be transmitted to the configured remote Ollama endpoint.")
    else:
        print("[privacy] Ollama endpoint is local; source rows are not written to results.")

    if args.report_only:
        if not output_path.is_file():
            parser.error(f"--report-only requires an existing JSONL results file: {output_path}")
        startup_diagnostics = {"mode": "report_only; inference skipped"}
    else:
        ensure_model(args.ollama_url, args.model, args.pull_model)
        startup_diagnostics = runtime_diagnostics()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if args.no_resume and output_path.exists():
        output_path.unlink()

    counts = Counter()
    priorities = Counter()
    latencies_ms: list[float] = []
    errors: list[dict] = []
    started = time.perf_counter()
    ending_diagnostics: dict[str, str] = {}

    try:
        with tempfile.TemporaryDirectory(prefix="plumber-claims-agent-") as temp:
            workspace = Path(temp)
            behavior_fingerprint = prepare_workspace(
                workspace, args.model, args.ollama_url, args.num_ctx,
                args.num_predict, args.keep_alive, args.temperature, args.num_gpu,
                args.allow_remote,
            )
            with working_directory(workspace):
                with redirect_stdout(StringIO()):
                    lint_behavior(BEHAVIOR)

                ensure_output_compatible(output_path, args.model, behavior_fingerprint)
                completed_rows = {} if args.no_resume else load_done(
                    output_path, args.model, behavior_fingerprint
                )
                print(f"[plumber] v{__version__} | behavior {BEHAVIOR} | contract {CONTRACT}")
                print(f"[ollama] {args.model} at {args.ollama_url}")
                contract_data = yaml.safe_load(
                    (EXAMPLE_DIR / "contracts" / f"{CONTRACT}.yaml").read_text(encoding="utf-8")
                )
                input_definition = contract_data.get("input", {})
                prompt_allowlist = input_definition.get("prompt_fields", [])
                all_input_fields = set(input_definition.get("schema", {}))
                excluded_prompt_fields = sorted(all_input_fields - set(prompt_allowlist))
                print(
                    f"[privacy] {len(prompt_allowlist)} prompt fields allowed; "
                    f"{len(excluded_prompt_fields)} input fields excluded."
                )
                print("[agent] Plumber validates the complete record; only contract.prompt_fields reach Ollama.")
                print("[agent] Retry covers JSON, schema, consistency, and evidence-policy failures.")
                print("[agent] Ctrl+C is safe; completed rows are resumed only for this model and behavior.")
                if args.report_only:
                    print("[report] Report-only mode: no new model calls will be made.")
                    ending_diagnostics = {"mode": "report_only; inference skipped"}
                else:
                    attempts = 0

                    with source_csv.open("r", encoding="utf-8-sig", newline="") as stream:
                        reader = csv.DictReader(stream)
                        _ = reader.fieldnames  # consume the source header row
                        reader.fieldnames = preflight_headers
                        for row_number, row in enumerate(reader, start=2):
                            if args.limit and attempts >= args.limit:
                                break
                            counts["rows_seen"] += 1
                            row_fingerprint = fingerprint(row)
                            if completed_rows.get(row_number) == row_fingerprint:
                                counts["skipped"] += 1
                                continue
                            attempts += 1
                            try:
                                with redirect_stdout(StringIO()):
                                    result, trace = run_behavior(BEHAVIOR, row)
                                counts["contract_valid"] += 1
                                counts["reviewed"] += 1
                                priorities[result["review_priority"]] += 1
                                if isinstance(trace.get("latency_ms"), (int, float)):
                                    latencies_ms.append(float(trace["latency_ms"]))
                                append_jsonl(output_path, {
                                    "row_number": row_number,
                                    "input_sha256": row_fingerprint,
                                    "behavior_fingerprint": behavior_fingerprint,
                                    "status": "completed",
                                    "agent": "plumber+ollama",
                                    "model": args.model,
                                    "behavior": BEHAVIOR,
                                    "contract": CONTRACT,
                                    "result": result,
                                    "trace": trace,
                                })
                            except InputContractError as exc:
                                counts["contract_rejected"] += 1
                                append_jsonl(output_path, {
                                    "row_number": row_number,
                                    "input_sha256": row_fingerprint,
                                    "behavior_fingerprint": behavior_fingerprint,
                                    "status": "contract_rejected",
                                    "error": str(exc),
                                })
                            except (ModelExecutionError, OutputContractError, ValidationRuleError) as exc:
                                counts["contract_valid"] += 1
                                counts["model_failed"] += 1
                                append_jsonl(output_path, {
                                    "row_number": row_number,
                                    "input_sha256": row_fingerprint,
                                    "behavior_fingerprint": behavior_fingerprint,
                                    "status": "failed",
                                    "model": args.model,
                                    "behavior": BEHAVIOR,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                })
                                if len(errors) < 100:
                                    errors.append({"row_number": row_number, "type": type(exc).__name__, "error": str(exc)})
                                print(f"[agent] Row {row_number} failed after Plumber validation: {exc}", file=sys.stderr)

                            if counts["reviewed"] and counts["reviewed"] % 5 == 0:
                                elapsed = time.perf_counter() - started
                                rate = counts["reviewed"] / elapsed if elapsed else 0.0
                                print(
                                    f"[progress] reviewed={counts['reviewed']} "
                                    f"skipped={counts['skipped']} "
                                    f"contract_rejected={counts['contract_rejected']} "
                                    f"failed={counts['model_failed']} rate={rate:.3f}/sec"
                                )
                            if args.pause:
                                time.sleep(args.pause)

                    ending_diagnostics = runtime_diagnostics()
    finally:
        os.chdir(original_cwd)

    elapsed = time.perf_counter() - started
    cumulative = summarize_results(output_path, behavior_fingerprint)
    cumulative_latencies = cumulative["latencies_ms"]
    report = {
        "tool": "plumber_ollama_claims_example",
        "plumber_version": __version__,
        "behavior": BEHAVIOR,
        "contract": CONTRACT,
        "model": args.model,
        "ollama_url": args.ollama_url,
        "model_options": {
            "temperature": args.temperature,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "num_gpu": args.num_gpu if args.num_gpu is not None else "ollama_auto",
            "keep_alive": args.keep_alive,
            "allow_remote": args.allow_remote,
        },
        "option_sources": args.option_sources,
        "rows_seen_this_run": counts["rows_seen"],
        "contract_valid": counts["contract_valid"],
        "contract_rejected": counts["contract_rejected"],
        "new_reviews_this_run": counts["reviewed"],
        "skipped_completed_this_run": counts["skipped"],
        "model_failures_this_run": counts["model_failed"],
        "completed_results_in_file": cumulative["completed"],
        "contract_rejections_in_file": cumulative["contract_rejected"],
        "model_failures_in_file": cumulative["model_failed"],
        "priority_counts": cumulative["priority_counts"],
        "priority_counts_this_run": dict(priorities),
        "latency_ms": {
            "median": round(statistics.median(cumulative_latencies), 2) if cumulative_latencies else None,
            "p95": round(sorted(cumulative_latencies)[min(len(cumulative_latencies) - 1, int(len(cumulative_latencies) * 0.95))], 2) if cumulative_latencies else None,
            "samples": len(cumulative_latencies),
        },
        "elapsed_seconds": round(elapsed, 2),
        "reviews_per_second": round(counts["reviewed"] / elapsed, 5) if elapsed else None,
        "results_file": str(output_path),
        "prompt_scope": {
            "allowed_fields": prompt_allowlist,
            "allowed_field_count": len(prompt_allowlist),
            "excluded_fields": excluded_prompt_fields,
            "excluded_field_count": len(excluded_prompt_fields),
        },
        "privacy": (
            "Only contract.prompt_fields are sent to the configured remote Ollama endpoint."
            if not is_local else
            "Only contract.prompt_fields are sent to localhost Ollama; raw CSV rows are not written to results."
        ),
        "gpu_diagnostics_start": startup_diagnostics,
        "gpu_diagnostics_end": ending_diagnostics,
        "errors": cumulative["errors"],
        "limitations": [
            "Human-review triage only; not an approval, rejection, coverage, medical, legal, settlement, or fraud decision.",
            "Evidence references confirm that named fields were supplied; they do not prove the model's interpretation is correct.",
            "Reviewers must verify every observation against source documents and policy wording.",
            "The example contract is tailored to this dataset and must be adapted before use with another schema.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if os.name != "nt":
        try:
            report_path.chmod(0o600)
        except OSError:
            pass
    print("\n===== SUMMARY =====")
    for key in ("rows_seen", "contract_valid", "contract_rejected", "reviewed", "skipped", "model_failed"):
        print(f"{key}: {counts[key]}")
    print(f"completed_results_in_file: {cumulative['completed']}")
    print(f"priority_counts_in_file: {cumulative['priority_counts']}")
    print(f"elapsed: {elapsed:.1f}s")
    print(f"results: {output_path}")
    print(f"report: {report_path}")
    return 1 if counts["contract_rejected"] or counts["model_failed"] else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped. Completed rows are saved; rerun to resume.", file=sys.stderr)
        raise SystemExit(130)
    except (AgentError, BehaviorDefinitionError, OSError, ValueError) as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        raise SystemExit(2)
