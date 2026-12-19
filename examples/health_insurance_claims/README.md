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

## Local Ollama human-review agent

This additional example executes `health_claim_review.v1` through Plumber's behavior runtime. It is for synthetic or appropriately de-identified data and is not an insurance adjudication policy.

### Install

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[ollama,dev]"
```

Start Ollama in another terminal and pull a model:

```powershell
ollama serve
ollama pull qwen2.5:7b
```

### Run a pilot

Place your CSV at `dataset.csv` in the repository root, or provide an absolute path:

```powershell
python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --limit 25
```

After reviewing the pilot, run the entire file by removing `--limit 25`.

To compare models, give each model its own results and report paths:

```powershell
python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --model qwen2.5:7b --limit 25 --output qwen25.jsonl --report qwen25-report.json
python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --model qwen2.5-coder:7b --limit 25 --output qwen-coder.jsonl --report qwen-coder-report.json
```

Resume only skips completed records with matching model, behavior/contract fingerprint, row number, and input fingerprint. Failed rows can be retried on a later run. `--limit` counts new attempts including failures.

If an inference run completed and saved its JSONL but failed while writing the report (for example, a Windows temporary-directory cleanup issue), regenerate the report without making further model calls:

```powershell
python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --model qwen2.5:7b --output ollama-qwen25-governed.jsonl --report ollama-qwen25-governed-report.json --report-only
```

Report-only mode reads the existing JSONL, checks that it belongs to the configured behavior/model, rebuilds aggregate priority and latency statistics, and does not require a running Ollama server.

### GPU and performance diagnostics

The runner does not implement a separate CUDA inference path. Ollama manages supported GPU offload automatically. At startup and shutdown, the runner records `ollama ps` (including the `PROCESSOR` column) and `nvidia-smi` telemetry when available, plus per-call latency samples, median, p95 and total throughput.

Use Ollama's automatic placement first. `--num-gpu` is an optional GPU-layer override, not a CUDA switch. For example, with the default settings:

```powershell
python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --model qwen2.5:7b --limit 25 --num-ctx 4096 --num-predict 450
```

Other options include `--num-gpu`, `--keep-alive`, `--temperature`, and `--ollama-url`. The default Ollama URL is `http://127.0.0.1:11434`.

On Windows, if `ollama ps` reports `100% CPU`, the model is running entirely in system RAM. This is an Ollama GPU-discovery/runtime issue, not something the Plumber runner can fix by changing its prompt. Check the NVIDIA driver and environment first:

```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
$env:CUDA_VISIBLE_DEVICES
ollama run qwen2.5:7b "Reply only with OK"
ollama ps
```

Ollama's current Windows requirements specify NVIDIA driver 551.61 or newer. Make sure `CUDA_VISIBLE_DEVICES` is not set to `-1` or another invalid device. After changing drivers or environment variables, fully quit Ollama from the system tray and restart it so GPU discovery runs again. Inspect `%LOCALAPPDATA%\\Ollama\\server.log` if it still falls back to CPU. Do not set `--num-gpu` to force layers until `ollama ps` shows that Ollama detects the GPU; that option cannot fix a missing GPU backend.

### Model input and output governance

Plumber validates the full row against the 58-field contract. The example contract separately declares a 45-field `prompt_fields` allow-list; only those fields are sent to Ollama. Demographic attributes, prior-claim count and post-decision outcome fields are excluded. The example's contract and behavior YAML are copied to a temporary project workspace for execution; the installed package contracts are not modified.

The behavior prompt requires observation, contextual interpretation, field-level evidence, a neutral human verification action, and prioritisation. Plumber enforces that `review_recommended` is true exactly when `review_flags` is non-empty. Every flag must cite one or more supplied fields using `[field_name]`; Plumber checks that references are allowed and present in the current record. JSON, schema, consistency, and evidence-policy violations receive one corrective retry, and the corrected result passes the same validators.

Evidence references are provenance pointers, not proof that the model's interpretation is correct or that the source data is accurate.

### Outputs

- `ollama-claims-results.jsonl`: resumable per-row results without raw source payloads.
- `ollama-claims-report.json`: aggregate counts, model options, timing, GPU diagnostics and a bounded list of errors.

Use new output paths for different models or behavior changes. The runner warns when a remote Ollama endpoint is configured: the allow-listed prompt fields are then transmitted to that endpoint. With the default localhost endpoint, prompt data stays on the local machine.

### Safety boundary

This is human-review triage only. It must not approve, reject, determine coverage, diagnose, settle, or identify fraud. Provider, network, accreditation, zone, treatment-system, claim-size, or expense characteristics are not proof of wrongdoing. Verify each observation against source documents and applicable policy wording. The example is not legal, clinical, regulatory, privacy or security advice.

Customise `behaviors/health_claim_review.v1.yaml` for the model instructions, output schema, consistency, evidence policy and model options. Change `contracts/health_insurance_claims.v1.yaml`'s `prompt_fields` only after reviewing the data permitted to leave the application. Keep the domain-specific rules in the example behavior, not in Plumber's generic runtime.

See the root [README](../../README.md#behavioral-output-governance) for generic behavioral output policy configuration.


### Reasoning-capable Ollama models

Some Ollama models return reasoning separately in `message.thinking`; others
place `<think>...</think>` blocks inside `message.content`. Plumber removes
inline thinking blocks and validates only the remaining final content. Thinking
text is never treated as a candidate JSON answer.

For Ollama calls, the successful behavior trace records provider completion
metadata when available: `done_reason`, `eval_count`, `eval_duration`,
`prompt_eval_count`, `prompt_eval_duration`, `total_duration`,
`load_duration`, and whether a thinking trace was present. An empty final
content with `done_reason=length` is reported as generation-budget exhaustion;
an empty final content after `done_reason=stop` is reported separately.

Raw reasoning text is not persisted by default. To retain it in the behavior
trace (and therefore the example JSONL), explicitly set
`model.capture_thinking: true` in the behavior YAML. Reasoning traces can
repeat sensitive prompt content, so enable this only when local data-handling
and retention rules permit it. A configured `model.think` value is passed
through to Ollama, but it is not treated as a guarantee that a reasoning model
will suppress its thinking output.

For a DeepSeek R1 single-record budget test, use enough context for the prompt,
reasoning and final JSON together. For example:

```powershell
python examples/health_insurance_claims/ollama_claims_agent.py dataset.csv --model deepseek-r1:8b --limit 1 --num-ctx 8192 --num-predict 4096 --temperature 0.6 --output deepseek-r1-budget-test.jsonl --report deepseek-r1-budget-test-report.json
```

Use the resulting `eval_count` and `done_reason` measurements to tune the
production token budget; do not assume a particular model's reasoning trace can
be disabled with a request flag.
