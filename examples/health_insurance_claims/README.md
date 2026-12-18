# Health-insurance claims contract example

This folder demonstrates a reusable input contract applied to a 15,000-row,
58-column CSV. The contract is a standalone data-boundary definition; it can be
referenced by several behaviors or used directly without any model call.

## Validate a CSV

From the repository root, install the current checkout and run:

```bash
python -m pip install -e ".[dev]"
plumber contract lint health_insurance_claims.v1
python examples/health_insurance_claims/validate_dataset.py ./dataset.csv
```

Use `--fail-on-reject` in CI to fail if any record violates the contract.

The runner constructs Plumber's public `ContractValidator` once, then reuses
it for every CSV row. This avoids reloading and re-linting the YAML for each
record. It prints aggregate counts and row numbers with field-level failure
reasons, not claim payload values.

## What the contract validates

- All 58 declared fields, including exact enum domains and boolean/numeric types.
- The raw CSV's literal `N/A` marker in `rejection_reason`, handled only for
  the optional field; rejected claims require one of 12 allowed reason values,
  while approved claims must not carry a reason.
- `settled_amount_inr <= claim_amount_inr`.
- Settlement ratio, claim-to-sum-insured ratio, and standard-rate deviation
  recalculated from their source amounts with a 0.01 percentage-point tolerance.
- Non-negative monetary amounts and timing values, bounded percentages, and a
  0–100 hospital risk score.

This is an integrity contract for a source file. It does not tell an insurer
whether a claim should be approved, does not verify policy wording, and does not
prove that the dataset values are clinically or legally correct.

The source fields `fraud_indicator`, `investigation_outcome`,
`claim_status`, and `rejection_reason` are historical outcomes in this file.
They should not be used as predictors when training a model intended to make
pre-decision assessments. Define a different contract and prompt allow-list
for that use case.

## Reuse

The demo behavior `health_claim_status_echo.v1` references the contract using
`contract: health_insurance_claims.v1`. It contains no duplicate input
schema. Multiple behaviors can reference the same contract, and the runtime
trace includes its name, version, and hash.


## Reproducible benchmark

The repository includes `benchmarks/contract_benchmark.py` for an aggregate,
model-free CSV validation run. It constructs `ContractValidator` once, reports
accepted/rejected totals, CSV throughput, per-record validation latency, and
the counts of explicit missing-value handling and coercions. It does not emit
or store row payloads.

Run it locally with a private CSV:

```bash
python -m pip install "vaiibu-plumber==0.2.1"
python benchmarks/contract_benchmark.py ./dataset.csv \
  --contract health_insurance_claims.v1 \
  --json-out benchmark-results.json \
  --fail-on-reject
```

The demonstration dataset used for the published benchmark is not distributed
with this repository. The checked-in result contains aggregate measurements
only; benchmark timing is machine-specific.
