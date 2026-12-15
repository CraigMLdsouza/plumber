# vaiibu 👨‍🔧

## Product Overview

**vaiibu** (pronounced "wave-bu") is a family of deterministic AI execution engines for product teams who need reliable, contract-enforced LLM output without compromising on model choice.

### Core Philosophy

- **LLM = untrusted component**: semantic misclassification is outside the SLA
- **Runtime = trusted contract enforcer**: schema, routing, state, cache, and float math are deterministic
- **PII-safe**: strict schema validation prevents data leakage beyond contracted fields
- **Provider-agnostic**: works with Gemini, Ollama (via langchain-community), or any JSON-compliant model

### The Problem We Solve

| Challenge | vaiibu Solution |
|-----------|----------------|
| Models return markdown fences (` ``` `) | Automatic rejection; models must return bare JSON |
| Unpredictable output schemas | Strict schema enforcement: no extra fields, type matches |
| Non-deterministic caching | Canonical JSON serialization with sorted keys |
| Float precision inconsistency | Configurable precision + half-even rounding |
| Models echo schema or add commentary | Fail-fast on non-JSON; no partial parsing |
| Multi-tenant data leakage | Tenant-isolated cache, circuit breaker, rate limits |
| Unpredictable model costs | Idempotency cache avoids re-processing same input |

### Quick Start

```bash
# 1. Install
pip install vaiibu[all]  # or: pip install pyyaml google-genai

# 2. Start the Rust backend (required for model calls)
vaiibu start
# Alternatively: plumber-rust/target/release/plumber-core --config examples/plumber.yaml

# 3. Import and use plumber
from vaiibu.plumber import run_behavior, lint_behavior

# 4. Run a behavior
result, trace = run_behavior(
    'summarize_ticket',
    {'ticket_text': 'User cannot log in during checkout.'}
)
# result = {'summary': 'User faced login issues during checkout', 'priority': 'high'}

# 5. Lint a behavior (no model call, instant)
lint_behavior('summarize_ticket')  # validates YAML contract
```

### Installation

```bash
# Install the vaiibu Python package
pip install vaiibu[all]

# Or install from the repository directly
pip install -e /path/to/vaiibu

# Ensure Rust backend is built and available:
# The first time you run vaiibu start, it builds plumber-core
# Or pre-build: cargo build --release --bin plumber-core --manifest-path plumber-rust/Cargo.toml
```

### Importing plumber

```python
# Option 1: Import from vaiibu.plumber
from vaiibu.plumber import run_behavior, lint_behavior
from vaiibu.plumber import BehaviorDefinitionError, ModelExecutionError
from vaiibu.plumber import _get_field_type, _is_optional, _validate_scalar_value

# Option 2: Import from vaiibu top-level
from vaiibu import plumber
from vaiibu.plumber import run_behavior

# Option 3: Import individual symbols
from vaiibu.plumber.run_behavior import run_behavior
from vaiibu.plumber.lint_behavior import lint_behavior
```

### Key Features

#### Deterministic Pipeline (18 steps)

1. **Tenant ID presence check** - ensures multi-tenancy
2. **Per-tenant rate limiting** - token bucket algorithm
3. **Queue limits & backpressure** - `reject` or `wait` configuration
4. **Behavior YAML load + content hash** - integrity verification
5. **Input JSON canonicalization** - sorted keys, NFC normalization
6. **Idempotency cache check** - TTL-based cache keyed on hash + input
7. **Input schema strict validation** - required fields, no extras allowed
8. **Deterministic rules evaluation** - LLM bypass when matched
9. **Prompt building with schema instructions** - strict output contract
10. **Circuit breaker state check** - tenant-isolated failure tracking
11. **Timeout budget enforcement** - global + provider timeouts
12. **JSON parsing & fail-fast on non-JSON** - no partial parsing
13. **Missing-field strategy** - `null`, `reject`, or `unknown`
14. **Field constraints & cross-field rules** - patterns, min/max, cross-field
15. **Audit log hash chain append** - tamper-evident logging
16. **Idempotency cache store** - deterministic key + TTL
17. **Validated payload return** - sorted keys, consistent types

#### PII Handling

- **Input schema validation**: rejects extra fields and type mismatches
- **Output schema enforcement**: prevents data leakage beyond contracted fields
- **Canonical JSON serialization**: sorted keys for deterministic caching
- **Float rounding**: configurable precision + half-even rounding
- **Strict JSON parsing**: fails on non-JSON output (no partial parsing)
- **Deterministic rule outputs**: validated with same schema enforcement

#### Behavior YAML Definitions

21 behaviors included, each with:
- `name` - behavior identifier
- `model` - provider + model name (gemini, ollama)
- `input.schema` - input field types and constraints
- `output.schema` - output field types and constraints
- `validation` - max_length, min_length, pattern, min_items constraints
- `normalization` - lowercase, strip, uppercase transformations
- `defaults` - default field values
- `missing` - strategy: `null`, `reject`, or `unknown`
- `deterministic_rules` - optional inline rules for LLM bypass

#### CLI Commands

| Command | Description |
|---------|-------------|
| `vaiibu start` | Start plumber-core Rust server |
| `vaiibu pipe <name>` | Run a behavior with keyword args |
| `vaiibu lint <name>` | Validate behavior YAML without model calls |
| `vaiibu diff <a> <b>` | Compare two behavior definitions |

#### API Reference

```python
from vaiibu.plumber import run_behavior

# Signature
result, trace = run_behavior(
    name: str,
    input: dict,
    timeout_ms: int = None,
)

# Returns
# result: dict - validated output matching output schema
# trace: dict - pipeline metadata {behavior, model, latency_ms, steps}

# Example
result, trace = run_behavior(
    'summarize_ticket',
    {'ticket_text': 'User cannot log in during checkout.'}
)
# result == {'summary': '...', 'priority': 'high', 'category': 'support'}
# trace == {'behavior': 'summarize_ticket', 'model': 'phi3:mini', 'latency_ms': 123}

# Linting (no model call)
lint_behavior('summarize_ticket')  # Returns None on success, raises BehaviorDefinitionError on failure
```

#### Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `GEMINI_API_KEY` | - | Gemini API key for Gemini provider |
| `PLUMBER_REDIS_URL` | - | Redis connection URL for shared state |
| `PLUMBER_CACHE_BACKEND` | `memory` | `memory` or `redis` |
| `PLUMBER_CB_BACKEND` | `memory` | `memory` or `redis` |
| `PLUMBER_FLOAT_PRECISION` | `4` | Decimal places for float rounding |
| `PLUMBER_FLOAT_ROUNDING` | `half_even` | Rounding method |
| `PLUMBER_CACHE_TTL` | `3600` | Cache TTL in seconds |
| `PLUMBER_CB_FAILURES` | `5` | Circuit breaker failure threshold |
| `PLUMBER_CB_WINDOW` | `3600` | Circuit breaker window in seconds |
| `PLUMBER_CB_COOLDOWN` | `300` | Circuit breaker cooldown in seconds |
| `BILLING_WEBHOOK_URL` | - | POST webhook after successful execution |

#### Behavior YAML Example

```yaml
name: summarize_ticket
model:
  provider: gemini
  name: gemini-2.0-flash
  temperature: 0.1
input:
  schema:
    ticket_text: string
output:
  schema:
    summary: string
    priority:
      type: enum
      values: [low, medium, high]
    category: string
validation:
  max_length:
    summary: 120
normalization:
  strip: [summary]
```

#### Real Data Processing

```python
# Process actual leads data
from vaiibu.plumber import run_behavior

with open('leads.csv', newline='', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

for row in rows[:5]:
    result, trace = run_behavior(
        'triage_lead',
        {'source': row['source'], 'content': row['content']}
    )
    print(f"Source: {row['source']}, Intent: {result.get('intent')}, "
          f"Priority: {result.get('priority')}")
```

### Testing

**187 unit tests** pass with `python test.py`. Tests cover:

- Field type detection and validation
- Optional field detection
- Scalar value validation
- Output parsing (including markdown fence rejection)
- Input validation
- Output validation
- Missing/defaults application
- Normalization rules
- Validation rules
- Pipeline ordering
- Behavior loading and linting

### PII Compliance

vaiibu ensures PII safety through:

1. **Schema-enforced boundaries**: Output contract prevents data leakage
2. **No partial JSON parsing**: Complete failure on malformed output
3. **Deterministic rules**: Validated with same schema enforcement
4. **Tenant isolation**: Cache, circuit breaker, rate limits per-tenant
5. **Audit hash chain**: Tamper-evident logging of all executions

### Roadmap

| Product | Status |
|---------|--------|
| `vaiibu.plumber` | ✅ Available now |
| `vaiibu.licensing` | Coming Q2 2025 - HMAC-signed tokens, monthly quotas |
| `vaiibu.tenancy` | Coming Q3 2025 - Multi-tenant isolation, shared state |

### Versioning

```
vaiibu 0.1.0 - Initial release with plumber core
- 21 behavior YAML definitions
- 187 unit tests
- Gemini + Ollama provider support
- Deterministic pipeline v1.0
- Canonical JSON + NFC normalization
- Idempotency cache v1.0
- Circuit breaker v1.0
```

### Support

- **GitHub Issues**: Report bugs and feature requests
- **Discussions**: Ask questions and share use cases
- **Enterprise Support**: Contact for SLA-backed support and custom integrations

---

*vaiibu - Deterministic AI execution for product teams who can't afford unpredictability.*