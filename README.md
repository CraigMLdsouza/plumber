# Plumber

Plumber is a deterministic, contract-enforced execution runtime for LLM-backed data transforms.

An LLM is treated as an untrusted component. The runtime enforces the contract: strict input/output schemas, deterministic normalization/validation, auditable traces, and explicit failure on malformed model output.

This repository contains two components:

- **Plumber (Python runtime)** — `app.py` + behavior contracts in `behaviors/*.yaml`. Runs a named behavior against JSON input and returns a schema-validated result (or a typed error).
- **Plumber Core (Rust proxy)** — `plumber-rust/` (`plumber-core`). An out-of-process HTTP/MCP governance proxy that enforces schema/state/rate/approval rules before forwarding traffic to an upstream.

## Python runtime

### Requirements

- Python 3.10+
- `pyyaml`

Install:

```bash
pip install pyyaml
```

### Run

```bash
# Run the default sample behavior
python app.py

# Lint a behavior contract (no model call)
python app.py lint summarize_ticket

# Show the rendered prompt for a behavior (no model call)
python app.py simulate summarize_ticket

# Diff two behavior contracts
python app.py diff summarize_ticket summarize_ticket.v2
```

### Behavior contracts

Behaviors live in `behaviors/<name>.yaml`. A behavior defines the execution contract:

- `name`
- `model` — `provider` (`ollama` or `gemini`), model name, temperature
- `input.schema` — strict required input fields
- `output.schema` — strict typed output fields (`string`, `integer`, `float`, `boolean`, `datetime`, `enum`, `array`; fields may be `optional`)
- `validation` — rule checks (e.g. `max_length`, `required_keywords`, `forbidden_values`)
- `normalization` — deterministic post-processing (e.g. `lowercase`, `strip`)
- `missing` / `defaults` — missing-field strategy (`reject` / `null` / `default`) and default values
- `short_circuit` (optional, contract-driven) — deterministic return for tiny/empty inputs:
  - `enabled`, `min_input_length`, `field` (optional), `output` (must satisfy the output schema)
- `deterministic` (optional, contract-driven) — rule-based pre-classification (keyword rules) that returns a schema-valid output without calling the model when a confident match exists

All model output is parsed as JSON, repaired minimally (whitespace/enum case/boolean-like strings), then strictly validated against the contract. Contract violations raise typed errors (`BehaviorDefinitionError`, `InputContractError`, `OutputContractError`, `ValidationRuleError`, `ModelExecutionError`).

### Library usage

```python
from app import run_behavior

result, trace = run_behavior("summarize_ticket", {"ticket_text": "User cannot log in."})
```

## Plumber Core (Rust proxy)

`plumber-core` is a local, zero-registration governance proxy. It validates/limits MCP tool calls (and can proxy plain HTTP) before forwarding to an upstream.

### Build

```bash
cd plumber-rust
cargo build --release
# binary: target/release/plumber-core
```

### Run

```bash
cd plumber-rust
./target/release/plumber-core --config configs/default.yaml --upstream http://127.0.0.1:9000
```

Key config (`plumber-rust/configs/default.yaml`): `listen`, `upstream_url`, `fail_closed`, per-tenant `rate_limit_per_minute`, `max_body_bytes`, rules (schema validation, stateful caps, `require-approval`), and optional cloud sync / HITL settings. See `plumber-rust/src/config.rs` for the full schema.

## Tests

```bash
# Python runtime tests
python test.py

# Rust tests
cd plumber-rust && cargo test
```

## Notes

- `benchmarks/bench.py` and `examples/` contain runnable local demos for the Rust proxy.
- `plumber_leads.py` is a small batch example that scores `leads.csv` through the `triage_lead` behavior.
- No secrets are required for lint/simulate/tests. Model-backed runs require the configured provider (e.g. a local Ollama model, or `GEMINI_API_KEY` for Gemini).
