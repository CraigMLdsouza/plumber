#!/usr/bin/env python3
"""Reproducible CSV throughput benchmark for Plumber reusable input contracts.

The runner uses the public ContractValidator API, loads/lints the contract once,
then validates every CSV row without invoking a model. It never prints or stores
row payloads. Only aggregate counts and safe validation error classes are emitted.

Example:
  python benchmarks/contract_benchmark.py ./dataset.csv \
    --contract health_insurance_claims.v1 --json-out benchmark.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from vaiibu.plumber import ContractValidator, InputContractError, __version__


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return round(ordered[index], 4)


def run(csv_path: Path, contract_name: str, warmup_rows: int = 100) -> dict:
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if warmup_rows < 0:
        raise ValueError("warmup_rows must be zero or greater")

    # Construction loads and lints the YAML once for the full batch.
    validator = ContractValidator(contract_name)

    # Warm up the validator without saving payloads or including warm-up time.
    if warmup_rows:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            warm_reader = csv.DictReader(handle)
            for index, row in enumerate(warm_reader):
                if index >= warmup_rows:
                    break
                try:
                    with redirect_stdout(StringIO()):
                        validator.validate(row)
                except InputContractError:
                    # Warm-up is not a measured result; malformed rows are
                    # counted in the measured pass below.
                    pass

    total = accepted = 0
    field_count = 0
    missing_counts: Counter[str] = Counter()
    coercion_counts: Counter[str] = Counter()
    rejection_classes: Counter[str] = Counter()
    latencies_ms: list[float] = []

    started = time.perf_counter()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV is missing a header row")
        field_count = len(reader.fieldnames)
        for row in reader:
            total += 1
            row_started = time.perf_counter_ns()
            try:
                # Plumber's interactive runtime logs field names/types. Capture
                # that output during batch work; no raw field values are logged.
                with redirect_stdout(StringIO()):
                    _, handling = validator.validate(row)
                accepted += 1
                missing_counts.update(handling["missing_fields"])
                coercion_counts.update(handling["coerced_fields"])
            except InputContractError as exc:
                # Contract errors do not echo raw values; aggregate their stable
                # first clause rather than recording any input row or payload.
                rejection_classes[str(exc).split(":", 1)[0]] += 1
            latencies_ms.append((time.perf_counter_ns() - row_started) / 1_000_000)

    elapsed = time.perf_counter() - started
    rejected = total - accepted
    return {
        "benchmark": "plumber_contract_csv_validation",
        "plumber_version": __version__,
        "contract": validator.name,
        "contract_version": validator.version,
        "dataset_rows": total,
        "dataset_columns": field_count,
        "accepted_rows": accepted,
        "rejected_rows": rejected,
        "rejection_classes": dict(sorted(rejection_classes.items())),
        "elapsed_seconds": round(elapsed, 4),
        "rows_per_second": round(total / elapsed, 2) if elapsed else 0.0,
        "row_validation_latency_ms": {
            "p50": round(statistics.median(latencies_ms), 4) if latencies_ms else 0.0,
            "p95": percentile(latencies_ms, 0.95),
            "p99": percentile(latencies_ms, 0.99),
        },
        "missing_values_handled_by_field": dict(sorted(missing_counts.items())),
        "coercions_by_field": dict(sorted(coercion_counts.items())),
        "model_calls": 0,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "architecture": platform.machine(),
        },
        "privacy": "The CSV is read locally. Rows and field values are not written to the report.",
        "notes": [
            "Rows/second includes CSV parsing and contract validation.",
            "Per-row latency measures validator.validate after the CSV reader has produced a row.",
            "Results are machine- and dataset-specific; they are not a cross-machine performance guarantee.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--contract", default="health_insurance_claims.v1")
    parser.add_argument("--warmup-rows", type=int, default=100)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--fail-on-reject", action="store_true")
    args = parser.parse_args(argv)

    report = run(args.csv_path, args.contract, args.warmup_rows)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    if args.fail_on_reject and report["rejected_rows"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
