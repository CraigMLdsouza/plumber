<p align="center"> <img src="docs/banner.png" alt="Plumber by Vaiibu" width="100%" /> </p>

# Plumber — Deterministic Governance for AI Agent Workflows

<p align="left"> <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg" alt="License: AGPL-3.0-only" /></a> <a href="https://github.com/CraigMLdsouza/plumber/actions"><img src="https://img.shields.io/github/actions/workflow/status/CraigMLdsouza/plumber/ci.yml?branch=main&label=build" alt="Build Status" /></a> <a href="https://pypi.org/project/vaiibu-plumber/"><img src="https://img.shields.io/pypi/v/vaiibu-plumber?label=pypi&color=84cc16" alt="PyPI Version" /></a> <a href="https://github.com/CraigMLdsouza/plumber/releases"><img src="https://img.shields.io/github/v/release/CraigMLdsouza/plumber?label=core&color=1f2937" alt="Core Release" /></a> <a href="https://pypi.org/project/vaiibu-plumber/"><img src="https://img.shields.io/pypi/pyversions/vaiibu-plumber?label=python" alt="Python Versions" /></a> </p>

> **Deterministic contracts and runtime governance for AI-powered systems.** Plumber sits between AI models, agents, tools, and the systems that consume their outputs—validating data at boundaries, enforcing operator-defined policies, and making execution decisions visible without replacing your existing model SDK or orchestration layer.

Plumber has two cooperating components:

* **Plumber Python SDK** for reusable YAML input contracts, behavior definitions, deterministic validation, optional model execution, and a managed Core launcher.
* **Plumber Core** for out-of-process Rust HTTP governance, fixed upstream routing, JSON and MCP tool-call policy enforcement, rate limits, stateful caps, human approval gates, and metadata-only audit events.

The design principle is simple: treat model output and tool invocations as untrusted until they satisfy the contracts and policies defined by the system owner.

---

## Start here

```bash
python -m pip install vaiibu-plumber
plumber --help
```

Install Plumber Core proactively:

```bash
plumber install-core
```

Or launch it directly:

```bash
plumber core --listen 127.0.0.1:8080 --upstream https://api.example.com
```

The Python package and Core binary are separate artifacts. The first Core operation downloads the matching release binary, verifies it against the release's `SHA256SUMS` manifest, and caches it for the current user. Installing the Python wheel does not run a network installer. An operator can provide an externally managed executable using `VAIIBU_PLUMBER_CORE_PATH` or `PLUMBER_CORE_PATH`.

The latest published release and the current unreleased work are distinguished in the [changelog](CHANGELOG.md) and [production-readiness guide](docs/PRODUCTION_READINESS.md). Do not assume a feature branch or release candidate is available from PyPI or GHCR until its release workflow has published the artifacts.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Documentation index](docs/README.md) | Product documentation map and developer paths |
| [Contract authoring](docs/CONTRACTS.md) | Input schemas, aliases, coercion, cross-field rules, behaviors, output policies, and validation |
| [Behavior authoring](docs/BEHAVIORS.md) | Provider configuration, output validation, normalization, defaults, deterministic paths, retries |
| [Core policy authoring](docs/CORE_POLICY.md) | Rule selectors, JSON Schema subset, actions, fail-open/fail-closed behavior, rate limits, approvals |
| [Integration guide](docs/INTEGRATIONS.md) | Python OpenAI/Anthropic, Node.js, HTTP clients, HTTP-based MCP, and Python behavior runtime |
| [Core API reference](docs/CORE_API.md) | Health, metrics, admin approvals, error responses, signed tenant assertions, audit JSONL |
| [Configuration reference](docs/CONFIGURATION.md) | Core YAML, defaults, environment variables, Python launcher settings |
| [Production deployment](deploy/README.md) | Docker Compose, Kubernetes/Helm, ECS/Fargate, Cloud Run, Azure Container Apps |
| [Policy signing](plumber-rust/POLICY_SIGNING.md) | Offline Ed25519 publisher CLI, verification, keyrings, rotation |
| [Production readiness](docs/PRODUCTION_READINESS.md) | Implemented capabilities, operational boundaries, release gates |
| [Architecture](docs/ARCHITECTURE.md) | Request lifecycle, trust boundaries, shared state, failure semantics |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Installation, routing, policy, approvals, tenant identity, and provider errors |
| [Security policy](SECURITY.md) | Reporting security issues |
| [Changelog](CHANGELOG.md) | Versioned changes and release notes |

---

## Product model

```mermaid
flowchart TD
    App["<b>Application / Agent</b><br/>Python SDK or existing HTTP client"]

    subgraph Boundary["Plumber contract & policy boundary"]
        direction LR
        subgraph Py["Python behavior runtime"]
            P1["Reusable input contracts<br/>Deterministic & cross-field checks<br/>Model execution<br/>Output schema & policy validation"]
        end
        subgraph Core["Plumber Core (Rust proxy)"]
            C1["Fixed upstream route table<br/>HTTP JSON body policies<br/>MCP tools/call policies<br/>Limits, approvals & audit events"]
        end
    end

    Up["<b>Upstream Targets</b><br/>Model API · MCP HTTP Server · Internal API"]

    App --> Py
    App --> Core
    Py --> Up
    Core --> Up
```

The Python SDK and Core solve related but distinct problems:

* Use the **Python behavior runtime** when Plumber should own the behavior definition, model call, and structured output validation.
* Use **Core as a proxy** when an application already owns its model or tool orchestration and only needs a governance boundary around existing HTTP traffic.
* Use both when a system has Python behaviors and other HTTP/MCP traffic that must share a policy boundary.

Core does not require an application to adopt a Plumber-specific provider SDK. Standard HTTP clients can change their base URL to a private Core route.

## Python SDK

Install:

```bash
python -m pip install vaiibu-plumber
```

The public Python namespace is `vaiibu.plumber`:

```python
from vaiibu.plumber import (
    ContractValidator,
    lint_contract,
    validate_contract,
    run_behavior,
)

# Lint a reusable contract without making a model call.
lint_contract("order_record.v1")

# Validate a single record without making a model call.
prepared, handling = validate_contract(
    "order_record.v1",
    {"legacy_order_no": "AB-123456", "status": "OPEN", "quantity": "2"},
)

# Reuse a validator for a batch or request-serving process.
validator = ContractValidator("order_record.v1")
prepared, handling = validator.validate(
    {"legacy_order_no": "AB-123456", "status": "OPEN", "quantity": "2"}
)

# Execute a behavior after configuring its model provider.
result, trace = run_behavior(
    "summarize_order.v1",
    {"order_id": "AB-123456", "status": "open", "quantity": 2},
)
```

### Contracts and behaviors

A **contract** owns the input boundary: canonical field names, types, aliases, optionality, normalization, missing-value handling, unknown-field policy, and deterministic cross-field validation.

A **behavior** references a contract and owns a task: model/provider configuration, instructions, output schema, and output governance policies.

```text
contracts/
  order_record.v1.yaml
behaviors/
  summarize_order.v1.yaml
```

Lint and validate without calling a model:

```bash
plumber contract list
plumber contract lint order_record.v1
plumber contract validate order_record.v1 --input @order.json
plumber lint summarize_order.v1
plumber simulate summarize_order.v1
```

Contracts support strict field declarations, aliases, supported scalar/array types, opt-in coercion, normalization, explicit missing-value treatment, extra-field reject/ignore policies, prompt-field allow-lists, and deterministic rules such as `sum_equals`, `ratio_equals`, `date_order`, `compare`, `required_if`, and `forbidden_if`.

Behaviors can enforce output schemas, array/boolean consistency, evidence references, conditional evidence requirements, and prohibited output terms. Evidence references are provenance pointers, not proof that a model's interpretation is correct.

Read the [full contract authoring guide](docs/CONTRACTS.md) and [behavior authoring guide](docs/BEHAVIORS.md), or start from [the reusable contract example](examples/contracts/starter.v1.yaml).

### Optional model providers

Gemini support:

```bash
python -m pip install "vaiibu-plumber[gemini]"
export GEMINI_API_KEY="..."
```

Ollama runs through the local Ollama service. Its optional extra currently adds no additional Python dependency:

```bash
python -m pip install "vaiibu-plumber[ollama]"
```

Provider configuration belongs in the behavior YAML. The exact provider options and safety controls should be reviewed in the behavior examples and contract guide before deployment.

## Plumber Core

Core is a standalone Rust HTTP proxy. It uses an operator-defined YAML configuration and an explicit upstream route table.

Example:

```yaml
listen: "127.0.0.1:8080"
upstream_url: ""
fail_closed: true
max_body_bytes: 1048576
rate_limit_per_minute: 120

upstream_routes:
  - name: openai
    path_prefix: /openai
    upstream_url: https://api.openai.com
    strip_prefix: true
  - name: internal-mcp
    path_prefix: /mcp
    upstream_url: https://mcp.internal.example
    strip_prefix: false

rules:
  - name: tools.validate-export
    action: allow
    path_prefix: /mcp
    tool: reports.export
    schema:
      type: object
      required: [format, report_id]
      properties:
        format: {type: string, enum: [csv, json]}
        report_id: {type: string, minLength: 1}
      additionalProperties: false

  - name: tools.require-payment-approval
    action: require-approval
    path_prefix: /mcp
    tool: payments.transfer
```

Launch:

```bash
plumber core --config ./plumber.yaml
```

Existing OpenAI-compatible clients can route through Core by changing their base URL:

```python
from openai import OpenAI

client = OpenAI(
    api_key="loaded-from-your-secret-manager",
    base_url="http://127.0.0.1:8080/openai/v1",
)
```

Core forwards requests to statically configured upstreams. It inspects HTTP JSON request bodies and JSON-RPC 2.0 MCP `tools/call` arguments. It does not intercept local stdio MCP connections.

See the [Core policy guide](docs/CORE_POLICY.md), [integration guide](docs/INTEGRATIONS.md), and [Core API reference](docs/CORE_API.md) for complete configuration, response shapes, approvals, and identity handling.

## Capabilities

### Python contracts and runtime

* Reusable versioned input contracts shared across behaviors.
* Canonical field names, aliases, explicit optionality, missing-value handling, normalization, and opt-in coercion.
* Cross-field checks for sums, ratios, date order, comparisons, and conditional field presence.
* Model prompt allow-lists for data minimization.
* Output schema validation, deterministic consistency rules, evidence reference checks, conditional evidence requirements, and prohibited output terms.
* Trace metadata and failure diagnostics designed to avoid retaining raw model output by default.

### Core proxy and governance

* Separate Rust process for fault isolation from the Python application.
* Static multi-upstream routing with longest-prefix matching and optional prefix stripping.
* JSON body schema validation and MCP tool-call argument validation.
* Fail-closed or fail-open allow rules, explicit block rules, and human approval gates.
* Per-tenant global rate limits and per-rule stateful caps.
* Redis/Valkey shared state for distributed counters, approvals, and signed-tenant nonce replay protection.
* Optional Ed25519-signed tenant assertions at trusted ingress.
* Offline Ed25519 policy signing and Core-side public-key verification.
* Health and readiness endpoints, Prometheus metrics, and metadata-only JSONL audit records.
* Incremental upstream response forwarding, including SSE/chunked responses.

## Operational boundaries

Plumber is designed to make policies explicit, not to imply that a deployment is automatically production-certified.

* Core buffers incoming request bodies for policy/schema evaluation. It is not a streaming-upload proxy.
* Upstream responses are streamed subject to `max_body_bytes`. An unknown-length response that crosses the ceiling after streaming starts is terminated.
* Core's upstream HTTP client currently uses a fixed 30-second timeout.
* `require-approval` pauses the original request. It is not an asynchronous job queue. A Core restart interrupts in-flight requests and Core does not automatically replay them.
* Redis/Valkey shared state currently expects a compatible standalone primary endpoint; Redis Cluster/Sentinel discovery is not implemented.
* Local audit JSONL files and in-memory buffers are node-local and are not a tamper-evident compliance ledger.
* The offline `plumber-policy` binary supports signing and verification, but hosted Cloud policy publishing is not yet integrated with the signing workflow.
* HTTP-based MCP traffic is supported when the client/server use a compatible HTTP transport. Core does not wrap stdio MCP servers.

For the current implementation status, environment-level acceptance gates, and known limitations, read [Production readiness](docs/PRODUCTION_READINESS.md).

## Examples

* [Reusable order contract](examples/contracts/starter.v1.yaml)
* [Health-insurance claims review workflow](examples/health_insurance_claims/README.md)
* [Ollama claims behavior](examples/health_insurance_claims/behaviors/health_claim_review.v1.yaml)
* [Integration recipes](docs/INTEGRATIONS.md)
* [Deployment templates](deploy/)

The claims example is human-review triage only. It must not make claim adjudication, coverage, medical, legal, settlement, or fraud decisions.

## Development

Clone the repository and install development dependencies:

```bash
git clone https://github.com/CraigMLdsouza/plumber.git
cd plumber
python -m pip install -e ".[dev]"
```

Run the Python runtime suite:

```bash
python test.py
pytest
```

Run the Rust checks:

```bash
cargo fmt --manifest-path plumber-rust/Cargo.toml --check
cargo clippy --manifest-path plumber-rust/Cargo.toml --all-targets --all-features -- -D warnings
cargo test --manifest-path plumber-rust/Cargo.toml
cargo build --manifest-path plumber-rust/Cargo.toml --release
```

Build the offline policy publisher:

```bash
cargo build --manifest-path plumber-rust/Cargo.toml --release --bin plumber-policy
```

The CI workflow also validates supported Python versions, container builds, deployment manifests, Helm rendering, and Core integration smoke tests. See [production readiness](docs/PRODUCTION_READINESS.md) for the exact verification scope and outstanding acceptance work.

## Release status

The Python package and Core binary are released together under the Plumber version. The latest published version, release candidate status, downloadable platform targets, and remaining publishing steps are recorded in the [changelog](CHANGELOG.md) and [production-readiness document](docs/PRODUCTION_READINESS.md).

Do not deploy a release candidate or a feature-branch build as though it were a published stable release. Pin published versions or immutable image digests in production.

## License

Plumber is distributed under the **GNU Affero General Public License v3.0 only (AGPL-3.0-only)**. See [LICENSE](LICENSE).

---

Plumber is built by [Vaiibu](https://vaiibu.vercel.app/).
