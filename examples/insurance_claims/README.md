# Insurance claims contract example

This example demonstrates how Plumber can adapt a behavior contract to one
specific source format without baking that source's assumptions into the SDK.

The reusable input contract is
`src/vaiibu/plumber/contracts/insurance_claims.v1.yaml`. The example behavior
`insurance_claim_triage.v1` references it without duplicating the schema.

## What this contract declares

- The dataset's 38 operational feature columns, with categorical enums and
  explicit integer, float, and ISO date fields.
- Opt-in numeric coercion for CSV text fields, plus per-field minimum/maximum
  bounds.
- The literal `?` marker as a missing value for only three optional fields:
  `collision_type`, `property_damage`, and `police_report_available`.
- Explicitly ignored source columns: `fraud_reported` and `_c39`. The former
  is a historical target label, not a feature and must not be passed to a
  production model; the latter is an empty export column.
- An explicit model-prompt allow-list containing only `incident_severity`.
  The rest of the record is still contract-validated, but identifiers and
  location fields are not sent if execution falls through to a model.
- A sum check ensuring injury, property, and vehicle claim amounts equal the
  total claim amount.
- A date-order check requiring the policy bind date to be on or before the
  incident date.
- A deterministic example output that mirrors the source-reported incident
  severity. It does not predict fraud, decide coverage, or adjudicate claims.

The rest of the SDK stays domain-agnostic. Other behaviors can choose different
types, enums, missing markers, ignored fields, coercion rules, range checks,
and cross-field validations. By default, Plumber continues to reject unexpected
fields and invalid types.

## Run against a CSV

The released `vaiibu-plumber==0.2.1` includes the reusable-contract syntax used by this example. Install the release and run it from the repository root:

```bash
python -m pip install "vaiibu-plumber==0.2.1"
python examples/insurance_claims/validate_dataset.py ./insurance_claims.csv
```

The sample CSV is not included in the repository. Supply your own file with the expected source columns.

The script constructs `ContractValidator("insurance_claims.v1")` once and
validates each raw `csv.DictReader` row without invoking a model. The contract
handles explicitly configured type conversions, unknown markers, ignored
metadata, and semantic checks. It prints row numbers and failure reasons, not
claim contents.

Use `--fail-on-reject` in CI when any rejected row should fail the job:

```bash
python examples/insurance_claims/validate_dataset.py ./insurance_claims.csv --fail-on-reject
```

A contract rejection is not a row repair. Investigate the source record and
choose the correct business policy; do not silently rewrite the input data.
