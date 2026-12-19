# Behavior authoring and Python runtime

A behavior defines what Plumber does after an input record has passed its contract. It references a reusable input contract, configures a supported model provider or deterministic path, describes the output structure, and declares the checks that must pass before a result is returned.

For input schema design, read [Contract authoring](CONTRACTS.md). For proxying existing provider SDK calls through Core, read [Integrations](INTEGRATIONS.md).

## 1. Behavior file and resource resolution

Create a file under the project-local `behaviors/` directory:

```text
my-service/
  contracts/
    customer_message.v1.yaml
  behaviors/
    classify_message.v1.yaml
```

The behavior's declared `name` must match its filename stem. Project-local behavior and contract files take precedence over the corresponding packaged resource.

A behavior must contain `name`, `model`, `input`, and `output`, unless it uses `contract` to reference a reusable contract. A behavior that declares `contract:` must not also define its own `input:` block. Edit or version the referenced contract instead.

## 2. Minimal complete behavior

```yaml
name: classify_message.v1
contract: customer_message.v1

model:
  provider: gemini
  name: gemini-2.0-flash
  temperature: 0.2

instructions: |
  Classify the message for an operations reviewer.
  Use only facts in the input.
  Do not invent customer intent or promise an outcome.

output:
  schema:
    category:
      type: enum
      values: [billing, technical, account, other]
    priority:
      type: enum
      values: [low, normal, high]
    summary: string
    needs_human_review: boolean
```

The input schema comes from `customer_message.v1`. The output schema is defined in the behavior because different tasks can produce different results from the same input record.

## 3. Model/provider settings

The current Python behavior runtime supports `gemini` and `ollama`. If `model.provider` is omitted, it defaults to Gemini.

| Setting | Purpose and constraints |
|---|---|
| `provider` | `gemini` or `ollama`; defaults to `gemini` |
| `name` | Provider model identifier |
| `temperature` | Numeric value from 0.0 to 2.0 |
| `base_url` | Optional absolute HTTP(S) endpoint override; useful for routing the provider call through a Core route |
| `options` | Ollama-only mapping of provider runtime options |
| `keep_alive` | Ollama model keep-alive duration string or integer of at least -1 |
| `think` | Ollama reasoning hint, boolean or non-empty string |
| `capture_thinking` | Whether to retain extracted Ollama thinking in trace metadata; defaults to false |
| `allow_remote` | Ollama remote endpoint opt-in; defaults to local-only behavior |
| `timeout_seconds` | Ollama request timeout; positive finite number |

Gemini requires `GEMINI_API_KEY` in the application environment. Ollama requires an Ollama service reachable by the Python process.

### Ollama options

The current `model.options` keys are:

| Option | Type / constraint |
|---|---|
| `num_ctx` | Positive integer context window |
| `num_predict` | Positive integer generation limit |
| `num_gpu` | Non-negative integer GPU layer setting |
| `top_p` | Finite number in (0, 1] |
| `top_k` | Positive integer |
| `repeat_penalty` | Positive finite number |
| `seed` | Integer |

Example:

```yaml
model:
  provider: ollama
  name: qwen2.5:7b
  temperature: 0.1
  options:
    num_ctx: 8192
    num_predict: 1200
    num_gpu: 99
    top_p: 0.9
    top_k: 40
    repeat_penalty: 1.1
    seed: 42
  keep_alive: 10m
  timeout_seconds: 600
  allow_remote: false
  think: false
  capture_thinking: false
```

Ollama owns model placement and GPU offload. `num_gpu` is passed to Ollama; it is not a promise that a specific number of layers will be resident on a GPU. Validate actual allocation and latency on the target hardware.

The `think` option is a provider hint, not a reliable switch for every reasoning model. Some models may emit a separate thinking field or inline `<think>` block even when the hint is false. `capture_thinking` is off by default. Enable it only when retaining raw reasoning traces is acceptable under your data policy.

By default, Plumber rejects non-loopback Ollama endpoints unless `model.allow_remote: true` is explicitly configured. Do not set it casually: it changes where the prompt and its allowed input fields may be sent.

### Route a Python behavior through Core

Set a shared default:

```bash
export PLUMBER_CORE_URL="http://127.0.0.1:8080"
```

Or set `model.base_url` in one behavior to its Core route, for example:

```yaml
model:
  provider: gemini
  name: gemini-2.0-flash
  base_url: http://127.0.0.1:8080/gemini
```

The behavior-level endpoint takes precedence over `PLUMBER_CORE_URL`. Define a fixed `/gemini` upstream route in Core that points to the appropriate provider endpoint. See [Configuration](CONFIGURATION.md) and [Integrations](INTEGRATIONS.md).

## 4. Output schema

The output schema is strict. Required fields must be present, extra fields are rejected, and values must match their declared JSON-native types. Declare optional fields explicitly:

```yaml
output:
  schema:
    summary: string
    score:
      type: integer
      optional: true
    reasons:
      type: array
      items: string
    priority:
      type: enum
      values: [low, normal, high]
```

Supported output field types are `string`, `integer`, `float`, `boolean`, `datetime`, `enum`, and `array`. Array fields must declare a scalar `items` type. Nested arrays and array enums are not supported.

Output fields are not automatically coerced from arbitrary values. Plumber makes a small pre-validation repair for string whitespace, lowercase enum strings, and boolean-like strings (`true`, `false`, `yes`, `no`). All other structural/type constraints remain strict. Avoid relying on model output coercion as a substitute for good prompts and output schemas.

## 5. Output validation rules

Use top-level behavior `validation` to apply additional deterministic checks after the output has been parsed:

```yaml
validation:
  max_length:
    summary: 500
  required_keywords:
    escalation_note: [ticket, reviewer]
  pattern:
    customer_reference: "[A-Z]{3}-[0-9]{6}"
  min_items:
    evidence: 1
  forbidden_values:
    status: [paid, approved]
```

Supported rules:

| Rule | Format and behavior |
|---|---|
| `max_length` | Field-to-integer mapping; rejects strings longer than the limit |
| `required_keywords` | Field-to-list-of-strings mapping; every listed substring must appear, case-insensitively |
| `pattern` | Field-to-regex mapping; uses full-string matching |
| `min_items` | Field-to-integer mapping; requires an array to contain at least that many items |
| `forbidden_values` | Field-to-list mapping; rejects an exact value found in the list |

Each field must exist in `output.schema`. A missing optional array is treated as empty for `min_items`. Regex patterns containing nested quantifiers are guarded by a maximum input length to reduce pathological backtracking, but use simple, reviewed patterns whenever possible.

Do not use `required_keywords` as a semantic guarantee. It checks substring presence, not whether a sentence is correct or whether the keyword is used in the intended sense.

## 6. Output normalization

Use `normalization` to trim or lowercase selected output strings:

```yaml
normalization:
  strip: [summary, customer_reference]
  lowercase: [category]
```

Supported keys are `strip` and `lowercase`. Every listed field must be declared in the output schema and resolve to a string at runtime. Normalization occurs after missing/default values are resolved.

## 7. Missing optional values and defaults

Optional output fields can be omitted by the model. The behavior can resolve them deterministically:

```yaml
missing:
  strategy: null
  overrides:
    priority: low

defaults:
  score: 0
```

Resolution priority for each omitted optional field:

1. Field-specific `missing.overrides`.
2. Behavior-level `defaults`.
3. The `missing.strategy`.

Supported strategies:

- `null` (default): set the optional field to JSON null.
- `unknown`: set optional string/enum fields to `"unknown"`. Other optional types are incompatible unless an override/default supplies a valid value.
- `reject`: raise a validation error if an optional field is omitted and no override/default provides it.

Overrides and defaults may target only output fields declared optional. Their values are validated against the output type. Prefer `null` when absence is genuinely unknown; do not encode a fabricated value as if it were observed.

## 8. Deterministic execution paths

Behaviors can opt into paths that return a contract-valid result without a model call. Use these only when the input-to-output mapping is simple, explicit, and tested.

### Short-circuit for small or empty input

```yaml
short_circuit:
  enabled: true
  min_input_length: 10
  field: message
  output:
    category: other
    priority: low
    summary: Insufficient input for classification.
    needs_human_review: true
```

When the selected input text has fewer than `min_input_length` characters after trimming, Plumber returns the configured output after applying the same output normalization, defaults, validation, and output policies. The default threshold is 10. If `field` is omitted or does not identify a string value, the runtime selects a text field using its standard field-selection logic. The configured output must satisfy the output schema.

### Keyword-based deterministic rules

```yaml
deterministic:
  enabled: true
  input_field: message
  output_field: category
  keyword_rules:
    billing: [invoice, payment, charged]
    technical: [error, broken, timeout]
  defaults:
    priority: normal
    summary: Classified by deterministic keyword rule.
    needs_human_review: true
```

The runtime counts keyword matches in the configured input text. A label wins only when it has a positive score strictly higher than every other label. Ties and no-match cases fall through to the configured model provider. The result is validated against the output schema and all configured output policies before return. Labels and defaults must be allowed by the schema.

This is deterministic keyword matching, not semantic classification. Use it for narrow rules with clear precedence, not for ambiguous customer intent or consequential decisions.

### Legacy guidance pre-classification

The optional `guidance.intent_rules` path is a legacy heuristic for a fixed triage output shape. It expects output fields `intent`, `priority`, `segment`, and `qualified`. It scores keyword hits and falls through to the LLM on ties or no match. Prefer the newer explicit `deterministic` block for new behavior definitions.

## 9. Corrective retry

For the model execution path, a parse failure, output schema failure, or configured output validation/policy failure triggers one corrective retry. The runtime appends a correction requirement and asks for the complete JSON object again. The second response is validated through the same pipeline.

Provider transport failures can also be retried once by the behavior loop. A failure after the retry raises an exception and writes a privacy-conscious failure record containing diagnostic metadata and the last output's SHA-256/length, not the raw model response. Logging an exception message can still include details about the failed check; review your own diagnostic collection and avoid persisting input payloads elsewhere.

The deterministic short-circuit and deterministic keyword paths do not call the provider and do not enter the model corrective-retry loop.

## 10. Lint, inspect, and execute

```bash
# Structural validation without provider calls
plumber lint classify_message.v1

# Preview the system/user prompt without provider calls
plumber simulate classify_message.v1

# Execute the behavior against a JSON record
plumber run classify_message.v1 --input @message.json
```

Python:

```python
from vaiibu.plumber import lint_behavior, run_behavior

lint_behavior("classify_message.v1")
result, trace = run_behavior(
    "classify_message.v1",
    {"message": "The latest invoice contains a duplicate charge."},
)
```

A successful call returns the validated output and a trace with behavior identity/hash, model name, latency, decision mode, attempts, input-handling metadata, contract hash, trace schema version, UTC timestamp, and validation-check metadata. The legacy `validated` field remains for compatibility.

A successful trace indicates that the configured structural and deterministic checks passed. It does not certify that the model's summary, classification, or interpretation is factually correct.

## 11. Recommended authoring workflow

1. Define and lint a versioned input contract.
2. Prepare representative valid, invalid, sparse, and adversarial inputs.
3. Define the output schema and explicit optionality.
4. Add behavior instructions that describe the task but do not restate deterministic checks as if prompts could enforce them.
5. Add deterministic validation and output policies for every condition that can be checked by code.
6. Use `plumber simulate` to verify the prompt allow-list and data minimisation.
7. Run the behavior against a reviewer-labelled golden set and record precision/recall, false positives, false negatives, latency, and cost.
8. Keep human review for consequential decisions. Never treat JSON validity, evidence pointers, or deterministic keyword rules as proof of semantic correctness.

Related: [Contracts](CONTRACTS.md), [Integrations](INTEGRATIONS.md), [Troubleshooting](TROUBLESHOOTING.md).
