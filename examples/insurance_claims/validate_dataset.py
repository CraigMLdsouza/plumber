#!/usr/bin/env python3
"""Run the bundled insurance-claim contract against a CSV export.

Usage:
    python examples/insurance_claims/validate_dataset.py ./insurance_claims.csv

This script intentionally reports rejected row numbers and contract reasons,
not row contents, so identifiers and addresses are not copied to the terminal.
"""

import argparse
import csv
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from vaiibu.plumber import ContractValidator, InputContractError


CONTRACT = "insurance_claims.v1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the insurance claims CSV")
    parser.add_argument(
        "--fail-on-reject",
        action="store_true",
        help="Exit with status 1 if any CSV row is rejected by the contract",
    )
    args = parser.parse_args()

    if not args.csv_path.is_file():
        parser.error(f"CSV file not found: {args.csv_path}")

    validator = ContractValidator(CONTRACT)
    total = 0
    accepted = 0
    rejected = []
    handling_counts = {
        "ignored_fields": Counter(),
        "missing_fields": Counter(),
        "coerced_fields": Counter(),
        "aliased_fields": Counter(),
        "normalized_fields": Counter(),
    }

    with args.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            parser.error("CSV is missing a header row")

        for row_number, row in enumerate(reader, start=2):
            total += 1
            try:
                # The SDK logger is intentionally verbose for interactive use.
                # Suppress per-row logs in this batch harness; no payload values
                # are printed or persisted by this script.
                with redirect_stdout(StringIO()):
                    _, handling = validator.validate(row)
                accepted += 1
                for key in handling_counts:
                    handling_counts[key].update(handling[key])
            except InputContractError as exc:
                rejected.append((row_number, str(exc)))

    print(f"Contract: {CONTRACT}")
    print(f"Rows read: {total}")
    print(f"Accepted: {accepted}")
    print(f"Rejected: {len(rejected)}")
    print(f"Severity bands: {dict(sorted(output_bands.items()))}")
    for key, counts in handling_counts.items():
        print(f"{key}: {dict(sorted(counts.items()))}")

    if rejected:
        print("Rejected CSV row numbers and contract reasons:")
        for row_number, reason in rejected:
            print(f"  row {row_number}: {reason}")

    return 1 if args.fail_on_reject and rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
