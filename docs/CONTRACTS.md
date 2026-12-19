# Reusable contracts and behavior authoring

This guide explains how to define a reusable input boundary, attach it to one or more behaviors, and validate the resulting outputs without trusting a model to enforce application rules.

## 1. The contract / behavior split

A **contract** describes the data an application accepts. It owns input field declarations, source aliases, normalization, missing-value handling, and record-level validation.

A **behavior** describes a task performed on data that has already passed its input contract. It references a contract and owns the model/provider configuration, system instructions, output schema, deterministic output policies, and execution settings.

This separation lets multiple behaviors share the same input definition without copying or drifting their input schemas.

- Contracts can be linted and executed independently. They do not call a model.
- Behaviors can reuse one contract and define different output shapes or policies.
- Project-local contract and behavior files take precedence over packaged examples.

## 2. Install and create a project

Install the standalone distribution:

```bash
python -m pip install vaiibu-plumber
```

Install an optional provider only when a behavior uses it:

```bash
python -m pip install "vaiibu-plumber[gemini]"
# Ollama uses the local Ollama service and currently has no extra Python dependency.
python -m pip install "vaiibu-plumber[ollama]"
```

Create this layout:

```text
my-service/
  contracts/
    order_record.v1.yaml
  behaviors/
    summarize_order.v1.yaml
  inputs/
    one-order.json
```

The contract filename stem must match its declared `name`. The behavior references the contract by its declared name / filename stem.

For a starting point, copy [examples/contracts/starter.v1.yaml](../examples/contracts/starter.v1.yaml) into your `contracts/` folder and edit it. Do not edit the installed package's bundled files to customise your application.

## 3. Write an input contract

A compact example:

```yaml
name: order_record.v1
version: "1.0.0"
description: Validated order data from the commerce service.

input:
  extra_fields: reject
  schema:
    order_id:
      type: string
      aliases: [legacy_order_no]
      strip: true
      pattern: "[A-Z]{2}-[0-9]{6}"
      min_length: 9
      max_length: 9

    status:
      type: enum
      values: [open, fulfilled, cancelled]
      strip: true
      lowercase: true

    quantity:
      type: integer
      coerce: true
      minimum: 1

    minimum_order_quantity:
      type: integer
      coerce: true
      minimum: 1

    unit_price:
      type: float
      coerce: true
      minimum: 0

    discount_pct:
      type: float
      coerce: true
      minimum: 0
      maximum: 100

    external_reference:
      type: string
      optional: true
      missing_values: ["", "N/A", null]
      max_length: 120

  validation:
    compare:
      - left: quantity
        operator: gte
        right: minimum_order_quantity
```

The last rule is illustrative only: it is valid when `minimum_order_quantity` is also declared as a required numeric input field. Every referenced field must exist and satisfy the rule's type requirements.

### Supported field declarations

| Option | Meaning |
|---|---|
| `type` | `string`, `integer`, `float`, `boolean`, `datetime`, `enum`, or `array` |
| `values` | Allowed values for an `enum` |
| `items` | Array item type |
| `optional` | Allows the field to be absent |
| `missing_values` | Exact source markers treated as missing, including values such as `""`, `"N/A"`, or `null`; requires `optional: true` |
| `coerce` | Opt-in conversion for supported scalar input types. Use only when the source format is known and conversion is safe for the domain. |
| `minimum` / `maximum` | Inclusive numeric bounds |
| `aliases` | Alternate incoming field names mapped to one canonical field |
| `strip` | Trim leading and trailing whitespace from string values |
| `lowercase` | Lowercase string values |
| `pattern` | Regular-expression constraint for string/enum values |
| `min_length` / `max_length` | String or array length bounds |

Use canonical field names in application code and behaviors. Aliases are for accepting source-system variation at the boundary, not for creating several names for the same field throughout your codebase.

### Unknown and ignored fields

Input contracts are strict by default:

```yaml
input:
  extra_fields: reject
```

Choose one of these explicit alternatives when the upstream source contains columns your application intentionally does not consume:

```yaml
input:
  extra_fields: ignore
```

This drops every undeclared extra field, or:

```yaml
input:
  extra_fields: reject
  ignore_fields: [export_note, source_batch_label]
```

This drops only the named fields. An ignored field cannot also be declared in the schema. Unknown columns should not be silently discarded merely to make a feed pass.

### Model prompt allow-list

When a behavior uses an LLM, `input.prompt_fields` restricts which validated fields are included in the model prompt:

```yaml
input:
  prompt_fields: [order_id, status, quantity]
  schema:
    order_id: string
    status: {type: enum, values: [open, fulfilled, cancelled]}
    quantity: {type: integer, coerce: true, minimum: 1}
    internal_note: {type: string, optional: true}
```

The deterministic runtime can still validate and use the full prepared input record. The model sees only the allow-listed fields. An empty `prompt_fields` list means no input fields are sent to the model. Treat this list as a data-minimisation control and review it whenever a behavior changes.

## 4. Add cross-field validation

All reusable record-level rules live under `input.validation`. They run as deterministic checks against the prepared record.

### `sum_equals`

Require a total to equal the sum of component fields, with an optional non-negative tolerance:

```yaml
validation:
  sum_equals:
    - total: invoice_total
      components: [subtotal, tax, shipping]
      tolerance: 0.01
```

### `date_order`

Require one date/datetime to be on or after another:

```yaml
validation:
  date_order:
    - earlier: service_start
      later: service_end
```

The referenced fields must be required `datetime` fields containing values the runtime can parse as ISO-8601 dates/datetimes.

### `ratio_equals`

Check a calculated ratio:

```yaml
validation:
  ratio_equals:
    - field: discount_pct
      numerator: discount_amount
      denominator: list_amount
      multiplier: 100
      tolerance: 0.01
```

The default multiplier is 100, offset is 0, and tolerance is 0. The denominator must be non-zero at runtime. All referenced fields must be required numeric fields.

### `compare`

Compare two compatible fields:

```yaml
validation:
  compare:
    - left: quantity
      operator: gte
      right: minimum_order_quantity
```

Supported operators: `lt`, `lte`, `gt`, `gte`, `eq`, and `ne`. The two fields must have the same type or both be numeric.

### `required_if` and `forbidden_if`

Apply conditional presence rules:

```yaml
validation:
  required_if:
    - field: delivery_reference
      when_field: status
      equals: fulfilled
  forbidden_if:
    - field: cancellation_reason
      when_field: status
      equals: fulfilled
```

The condition field must be required. `equals` is a scalar value. The target field must exist in the schema. These rules govern field presence, not the business truth of the values.

## 5. Attach a contract to a behavior

A behavior references a contract using its name:

```yaml
name: summarize_order.v1
contract: order_record.v1

model:
  provider: ollama
  name: llama3

instructions: |
  Summarize the order for an operations reviewer.
  Do not invent facts or infer payment or delivery status.

output:
  schema:
    summary: string
    action_required: boolean
```

Do not duplicate the input schema in the behavior. The referenced contract supplies the input boundary. Multiple behaviors can reference the same contract and use different output schemas, prompts, and execution policies.

The behavior's resolved definition includes the referenced contract version/hash in trace metadata. Make intentional input changes in a versioned contract file and review all behaviors that reference it before rollout.

## 6. Govern model output

The output schema is the structural contract for model results:

```yaml
output:
  schema:
    summary: string
    review_recommended: boolean
    findings:
      type: array
      items: string

validation:
  max_length:
    summary: 1200
```

Output field schemas are structural. Output validation rules such as `max_length` are declared in the behavior's top-level `validation` section, not as input-only field options. The SDK also supports deterministic output policies.

### Consistency: array-to-boolean

Use `output.consistency.array_boolean` to make an array and a boolean agree:

```yaml
output:
  schema:
    review_recommended: boolean
    findings:
      type: array
      items: string
  consistency:
    array_boolean:
      - array_field: findings
        boolean_field: review_recommended
        when_non_empty: true
        when_empty: false
```

When `when_non_empty` and `when_empty` are omitted, they default to `true` and `false`. The referenced array and boolean fields must exist in the output schema and have the matching types.

### Evidence references

Use `output.evidence.array_fields` to require every string item in selected output arrays to cite one or more exact input field names using square-bracket notation:

```yaml
input:
  prompt_fields: [document_status, invoice_total]
  schema:
    document_status: string
    invoice_total: {type: float, coerce: true, minimum: 0}

output:
  schema:
    findings:
      type: array
      items: string
  evidence:
    array_fields: [findings]
```

A finding may cite `[document_status]` or `[invoice_total]`. References must point to fields allowed into the model prompt and present in the current input record. Each evidence item needs at least one reference.

Evidence references are provenance pointers only. They do not prove that a model interpreted a field correctly, that the field is reliable, or that the conclusion logically follows from it. Use deterministic rules and source-system checks for facts that can be verified mechanically, and retain human review for consequential decisions.

### Conditional evidence requirements

Use `output.evidence.conditional_references` when a configured input value should require or forbid a reference in one or more evidence arrays:

```yaml
output:
  schema:
    findings:
      type: array
      items: string
  evidence:
    array_fields: [findings]
    conditional_references:
      - input_field: investigation_triggered
        equals: true
        effect: require
      - input_field: blacklist_flag
        equals: false
        effect: forbid
```

Supported keys:

| Key | Meaning |
|---|---|
| `input_field` | A field included in the behavior's prompt allow-list |
| `equals` | A scalar value compared to the prepared input value |
| `effect` | `require` or `forbid` the exact reference |
| `output_fields` | Optional non-empty subset of `output.evidence.array_fields`; omitted means all evidence arrays |

For a matching condition, `require` checks that at least one selected evidence item includes the exact reference `[input_field]`. `forbid` rejects that reference. The linter validates field references and basic scalar type compatibility. This mechanism does not assert the meaning of the reference or infer unconfigured conditions.

### Prohibited output terms

Use `output.prohibited_terms` to reject configured whole terms or phrases in output string fields and string items in output arrays:

```yaml
output:
  prohibited_terms:
    - approve
    - reject
    - fraudulent
```

Matching is case-insensitive. Configure only language that must not appear in the output. A term will be rejected even when it appears in a negated sentence. This is a lexical guard, not a semantic classifier.

## 7. Lint, simulate, and validate before execution

Run these commands from the project directory:

```bash
# List packaged behavior and contract names
plumber list
plumber contract list

# Lint a reusable contract and a behavior without calling a model
plumber contract lint order_record.v1
plumber lint summarize_order.v1

# Preview the generated prompt without calling a model
plumber simulate summarize_order.v1

# Validate one JSON record against a contract without calling a model
plumber contract validate order_record.v1 --input @inputs/one-order.json

# Execute the behavior
plumber run summarize_order.v1 --input @inputs/one-order.json
```

The `@path` syntax reads a JSON file. Inline JSON can also be passed directly:

```bash
plumber contract validate order_record.v1 --input '{"order_id":"AB-123456","status":"open","quantity":2}'
```

The CLI's `contract validate` command reports pass/fail and handling metadata. It does not print the prepared record and does not call a model.

## 8. Use the Python API

```python
from vaiibu.plumber import ContractValidator, lint_contract, validate_contract

# Check the contract once during startup/deployment.
lint_contract("order_record.v1")

# One-off validation returns a copied, prepared record and handling metadata.
prepared, handling = validate_contract(
    "order_record.v1",
    {"legacy_order_no": "AB-123456", "status": "OPEN", "quantity": "2"},
)

# For batch or request-serving workloads, reuse the compiled validator.
validator = ContractValidator("order_record.v1")
prepared, handling = validator.validate(
    {"legacy_order_no": "AB-123456", "status": "OPEN", "quantity": "2"}
)
```

`validate_contract` and `ContractValidator.validate` do not modify the caller's input mapping. The returned prepared record contains canonical names and configured normalization/missing-value handling. Handling metadata describes which field-handling operations occurred; avoid logging raw input records unless your data policy explicitly permits it.

For behavior execution:

```python
from vaiibu.plumber import run_behavior

result, trace = run_behavior(
    "summarize_order.v1",
    {"order_id": "AB-123456", "status": "open", "quantity": 2},
)
```

The provider must be configured for the behavior. Gemini requires `GEMINI_API_KEY`. Ollama requires a reachable Ollama server. Model-backed execution is separate from contract linting and validation.

## 9. Validation design recommendations

1. Make field names describe source facts, not model interpretations.
2. Be explicit about optionality. A field that is merely missing from some feeds should not silently become optional without a domain decision.
3. Prefer aliases to preprocessing code when upstream systems use stable alternate column names.
4. Keep unknown-field rejection as the default. Use ignore policies only for known, documented source noise.
5. Allow-list only the fields the model needs. Keep credentials, identifiers, free-text notes, and sensitive fields out unless there is a documented need.
6. Express calculable rules as deterministic contract checks, not prompt instructions.
7. Version breaking input-boundary changes. Run lint, sample validation, regression tests, and golden-set evaluation before deployment.
8. Treat model output as untrusted even when JSON parsing and schema validation succeed. Structural validity is not domain correctness.

## 10. Related material

- [Behavior authoring and Python runtime](BEHAVIORS.md)
- [Starter contract](../examples/contracts/starter.v1.yaml)
- [Health-insurance claims contract and behavior](../examples/health_insurance_claims/)
- [Integration guide](INTEGRATIONS.md)
- [Python SDK README](../README.md#python-sdk)
