# Plumber benchmarks

Plumber has two separate benchmark tracks. Keep their measurements separate:

- `contract_benchmark.py` measures reusable input-contract validation over a CSV batch. It does not call a model.
- `bench.py` measures the Rust Core HTTP proxy against a direct upstream. It needs a running mock upstream and Core process; its results are deployment- and machine-specific.

## Reusable-contract CSV benchmark

Install the released SDK, clone this repository, and run the harness against a local CSV:

```bash
python -m pip install "vaiibu-plumber==0.2.1"
python benchmarks/contract_benchmark.py ./your-data.csv \
  --contract health_insurance_claims.v1 \
  --json-out benchmark-results.json \
  --fail-on-reject
```

The harness loads `ContractValidator` once, warms up the validator (100 rows by default), then reads and validates each CSV record. It reports accepted/rejected counts, CSV throughput, validator-only p50/p95/p99 latency, coercion counts, and missing-value handling. It does not print or persist row payloads. The source CSV remains local and is not part of this repository.

### Recorded v0.2.1 sample run

The checked-in report `contract-validation-v0.2.1.json` records a replay of the committed benchmark harness against the local v0.2.1 source-snapshot parity module on Linux x86_64 / Python 3.13.5, using 100 warm-up rows:

| Metric | Result |
|---|---:|
| Rows / columns | 15,000 / 58 |
| Accepted / rejected | 15,000 / 0 |
| Wall-clock CSV pass | 2.6493 s |
| CSV throughput | 5,661.81 rows/s |
| Validator p50 | 0.1262 ms |
| Validator p95 | 0.2934 ms |
| Validator p99 | 0.5192 ms |
| Model calls | 0 |

The dataset is a synthetic health-insurance claims sample. Only aggregate results are published; the CSV, row values, and identifiers are not.

**Methodology caveat:** PyPI DNS was unavailable in the local benchmark environment, so this run used a local source-snapshot parity harness containing Plumber v0.2.1's reusable-contract runtime functions. It did not independently install the published PyPI wheel in that process. The release workflow separately built and installed the wheel in CI, ran the CLI/linter smoke checks, and published the wheel and source distribution successfully. Treat the throughput figures as one reproducible local measurement, not a universal performance claim.

The contract tests data shape and internal arithmetic. It does not adjudicate claims, determine coverage, detect fraud, or establish clinical/legal correctness.

## CI verification evidence

[Release workflow run](https://github.com/CraigMLdsouza/plumber/actions/runs/50348444091) completed successfully:

- Python runtime harness: 214 passed, 0 failed, 0 errors.
- pytest suite: 59 passed.
- Rust Core suite: 39 passed.
- Release binaries built for Linux x86_64, Linux ARM64 (glibc), macOS Intel, and Windows x86_64.
- Python wheel built, checked, installed in the CI runner, and exercised with `plumber list` and `plumber lint summarize_ticket`.
- GitHub Release assets and SHA-256 manifest published; PyPI Trusted Publishing completed successfully.

CI compilation is not a claim that every binary was executed on every end-user host. Model-provider integration still depends on configured Gemini/Ollama credentials and services. The Core HTTP benchmark is not part of this CSV benchmark.
