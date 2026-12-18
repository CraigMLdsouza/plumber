#!/usr/bin/env python3
"""Validate a CSV file against a reusable Plumber contract without an LLM.

Usage:
    python examples/health_insurance_claims/validate_dataset.py ./claims.csv

The tool reports row numbers and contract failures only. It never prints row
contents, identifiers, diagnosis values, or rejection-reason payloads.
"""

import argparse
import csv
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from vaiibu.plumber import ContractValidator, InputContractError


CONTRACT = "health_insurance_claims.v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--fail-on-reject", action="store_true")
    parser.add_argument("--max-errors", type=int, default=25)
    args = parser.parse_args()

    if not args.csv_path.is_file():
        parser.error(f"CSV file not found: {args.csv_path}")
    if args.max_errors < 0:
        parser.error("--max-errors must be zero or greater")

    validator = ContractValidator(CONTRACT)  # Load and lint the YAML once per batch.
    total = 0
    accepted = 0
    rejected = []
    missing_counts = Counter()
    coercion_counts = Counter()

    with args.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            parser.error("CSV is missing a header row")

        for row_number, row in enumerate(reader, start=2):
            total += 1
            try:
                # Keep contract validation quiet for batch execution. Runtime
                # diagnostics contain field names and types, never raw values.
                with redirect_stdout(StringIO()):
                    _, handling = validator.validate(row)
                accepted += 1
                missing_counts.update(handling["missing_fields"])
                coercion_counts.update(handling["coerced_fields"])
            except InputContractError as exc:
                if len(rejected) < args.max_errors:
                    rejected.append((row_number, str(exc)))

    print(f"Contract: {CONTRACT}")
    print(f"Rows read: {total}")
    print(f"Accepted: {accepted}")
    print(f"Rejected: {total - accepted}")
    print(f"Missing-value markers handled: {dict(sorted(missing_counts.items()))}")
    print(f"CSV fields coerced: {dict(sorted(coercion_counts.items()))}")

    if rejected:
        print(f"First {len(rejected)} rejected rows:")
        for row_number, reason in rejected:
            print(f"  row {row_number}: {reason}")
    if total - accepted > len(rejected):
        print(f"  ... {total - accepted - len(rejected)} additional rejected row(s) omitted")

    return 1 if args.fail_on_reject and accepted != total else 0


if __name__ == "__main__":
    raise SystemExit(main())
