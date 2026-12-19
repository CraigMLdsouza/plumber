# Plumber by Vaiibu

**Deterministic governance for AI agent workflows.**

**Production status:** see [the production-readiness roadmap and verified acceptance boundaries](docs/PRODUCTION_READINESS.md) for the current state of Docker/cloud deployment, distributed enforcement, security, observability, and release validation.

Plumber is a Vaiibu product: a contract and policy enforcement layer for AI-powered systems. It treats model output as untrusted, validates data at system boundaries, and provides an out-of-process Rust proxy for governing HTTP and MCP tool traffic.

The product has two coordinated components:

- **Plumber Python SDK** — behavior contracts, strict input/output validation, deterministic normalization, optional Gemini/Ollama execution, trace metadata, and a managed launcher for Plumber Core.
- **Plumber Core** — a standalone Rust HTTP/MCP governance proxy with fail-closed policy enforcement, schema rules, rate limits, stateful caps, approvals and audit logging.

The Python package is the user-facing installation. It obtains the matching Rust executable automatically the first time Core is needed.

## Install

Install the standalone Plumber product:

    python -m pip install vaiibu-plumber

Or install the Vaiibu umbrella distribution, which currently includes Plumber:

    python -m pip install vaiibu

Both routes expose Plumber under the same import namespace. The standalone distribution is independently versioned; the umbrella distribution is a lightweight dependency bundle.

The distribution installs the Python SDK and plumber command. It does not run a network installer during pip install. On first use of a Core command, Plumber downloads the matching platform binary from the corresponding GitHub release, verifies it against that release's SHA-256 manifest, and caches it in the current user's application cache. This avoids unsupported or unreliable pip post-install hooks.

Install the binary proactively:

    plumber install-core

Or let the first Core operation install it automatically:

    plumber core --listen 127.0.0.1:8080 --upstream http://127.0.0.1:9000

The first Core invocation requires network access to GitHub Releases. Subsequent invocations use the cached executable. The Python package and Rust executable share one version; the launcher will not silently switch to an unrelated latest binary.

### Published v0.2.1 prebuilt Core platforms

- Linux x86_64 and aarch64 (glibc)
- macOS Intel (x86_64)
- Windows x86_64

The prepared v0.2.2 release candidate adds a native macOS Apple Silicon (aarch64/arm64) Core binary. It is not downloadable yet: the v0.2.2 tag must be pushed and the release workflow must publish its assets first. Alpine/musl Linux, Windows ARM64 and other targets remain unsupported by the prepared prebuilt matrix. Build Core from source for unsupported environments, or set VAIIBU_PLUMBER_CORE_PATH to an executable you manage.

The cached binary can be overridden explicitly:

    # Linux/macOS
    export VAIIBU_PLUMBER_CORE_PATH=/opt/plumber/bin/plumber-core

    # PowerShell
    $env:VAIIBU_PLUMBER_CORE_PATH = "C:\tools\plumber-core.exe"

## Route multiple providers through one Core

One Core instance can serve multiple fixed upstream origins. This is useful when an agent workflow calls different model providers, internal APIs, or MCP HTTP services. Routes are operator-defined in YAML or injected as JSON; request headers, query parameters, and bodies can never choose an upstream host.

Example Core configuration:

```yaml
listen: "0.0.0.0:8080"
upstream_url: "" # optional fallback for paths without a dedicated route
upstream_routes:
  - name: openai
    path_prefix: /openai
    upstream_url: https://api.openai.com
    strip_prefix: true
  - name: anthropic
    path_prefix: /anthropic
    upstream_url: https://api.anthropic.com
    strip_prefix: true
  - name: internal-tools
    path_prefix: /internal-tools
    upstream_url: https://tools.internal.example
    strip_prefix: false
```

The caller sends OpenAI-compatible traffic to `http://plumber.internal:8080/openai/v1/chat/completions`; Core forwards it to `https://api.openai.com/v1/chat/completions`. Anthropic requests use the `/anthropic` prefix. The longest matching path prefix wins, matching respects path-segment boundaries (`/openai` does not match `/openaiish`), and query strings are preserved. Set `strip_prefix: false` when the upstream expects the complete incoming path. A configured `upstream_url` remains the optional fallback; with routes configured and no fallback, unmatched paths receive `404 upstream_route_not_found`.

Policy rules continue to match the original request path, before any route prefix is stripped. This lets one policy table govern multiple providers without confusing the client-facing path with the upstream path.

For environment-based deployments, set `PLUMBER_UPSTREAM_ROUTES` to a JSON array with the same fields. Example:

```bash
PLUMBER_UPSTREAM_URL=
PLUMBER_UPSTREAM_ROUTES='[{"name":"openai","path_prefix":"/openai","upstream_url":"https://api.openai.com","strip_prefix":true},{"name":"anthropic","path_prefix":"/anthropic","upstream_url":"https://api.anthropic.com","strip_prefix":true}]'
```

Compose reads this variable from `deploy/docker/.env`; Helm exposes it as `config.upstreamRoutes`; the ECS, Cloud Run, and Azure templates include the environment variable for platform-specific injection. Keep Core private behind your authenticated ingress. Client provider credentials are passed through to their selected upstream; Core does not store provider API keys.

When `audit_path` is configured, Core now refuses to start if it cannot open the file. Subsequent file-write failures are logged without writing event contents to the log. Local JSONL audit files are append-only operational records, not a tamper-evident ledger; use durable external retention/export controls for compliance requirements.

For copyable Python OpenAI/Anthropic, Node.js, generic HTTP, and streaming client examples, see the [integration recipes](docs/INTEGRATIONS.md). Core forwards upstream SSE and chunked response bodies incrementally while enforcing `max_body_bytes`.

## Rust policy publisher

The Rust package also builds an offline Ed25519 policy publisher CLI. It generates signing keys, signs YAML/JSON policy bundles, verifies signatures, and supports overlapping public-key rotation in Core. See [the policy signing and key rotation guide](plumber-rust/POLICY_SIGNING.md). Keep publisher private keys outside the repository and Core data-plane deployment.

## Python SDK

Install only the model provider used by your behavior definitions:

    python -m pip install "vaiibu-plumber[gemini]"
    # or
    python -m pip install "vaiibu-plumber[ollama]"

List bundled behavior contracts:

    plumber list

Validate a contract without making a model call:

    plumber lint summarize_ticket

Preview the prompt generated from a contract:

    plumber simulate summarize_ticket

Execute a behavior using JSON:

    plumber run summarize_ticket --input '{"ticket_text":"Customer cannot log in."}'

Or pass a JSON file:

    plumber run summarize_ticket --input @ticket.json

Python API:

    from vaiibu.plumber import run_behavior

    result, trace = run_behavior(
        "summarize_ticket",
        {"ticket_text": "Customer cannot log in."},
    )

### Launching Plumber Core from Python

    from vaiibu.plumber import start_core

    # Downloads and verifies the matching Core binary on first use.
    proxy = start_core([
        "--listen", "127.0.0.1:8080",
        "--upstream", "http://127.0.0.1:9000",
    ])

    # Later, when your application is shutting down:
    proxy.terminate()
    proxy.wait(timeout=10)

Use run_core([...]) when the Python process should wait for Core to exit. Use get_core_binary() to obtain the managed executable path.

Model-backed behavior execution requires the provider configured by the behavior. Gemini requires GEMINI_API_KEY; Ollama requires a reachable local Ollama service and the optional ollama extra. Contract linting and prompt simulation do not require model credentials.

Built-in contracts are packaged under vaiibu/plumber/behaviors/. For custom contracts, place YAML files in a behaviors/ directory relative to the working directory. The runtime checks packaged contracts first and then the working-directory directory.

#### Reusable contracts

Plumber separates **what data is accepted** from **what a behavior does**.

- A **contract** is a versioned, reusable input boundary: field types, source mappings, missing-value policy, normalization, and record-level invariants.
- A **behavior** references a contract and owns its output schema, model/provider settings, deterministic rules, and execution policy.

A contract can be linted and used to validate records by itself. That path never calls an LLM.

##### 1. Create a contract

Put a YAML file in your project-level `contracts/` directory. The filename stem and the declared `name` must match:

```text
my-project/
  contracts/
    orders.v1.yaml
  behaviors/
    summarize_order.v1.yaml
```

Minimal contract structure:

```yaml
name: orders.v1
version: "1.0.0"
description: Input boundary for order records.

input:
  extra_fields: reject
  schema:
    order_id:
      type: string
      aliases: [legacy_order_no]
      strip: true
      pattern: "[A-Z]{2}-[0-9]{6}"
    status:
      type: enum
      values: [open, fulfilled, cancelled]
      strip: true
      lowercase: true
    quantity: {type: integer, coerce: true, minimum: 1}
    amount: {type: float, coerce: true, minimum: 0}
    amount_limit: {type: float, coerce: true, minimum: 0}
    active: {type: boolean, coerce: true}
    optional_reference:
      type: string
      optional: true
      missing_values: ["", "N/A", null]
      max_length: 120
  validation:
    compare:
      - left: amount
        operator: lte
        right: amount_limit
```

The field options available in an input schema are:

| Option | Purpose |
|---|---|
| `type` | `string`, `integer`, `float`, `boolean`, `datetime`, `enum`, or `array` |
| `values` / `items` | Allowed enum values or array item type |
| `optional` | Permit an omitted field |
| `missing_values` | Exact source markers treated as missing, such as `"?"`, `""`, or `null` |
| `coerce` | Explicit safe conversion for integer, float, or boolean CSV values |
| `minimum` / `maximum` | Inclusive numeric bounds |
| `aliases` | Alternate incoming column names mapped to one canonical field |
| `strip` / `lowercase` | Opt-in string normalization |
| `pattern` | Full-match regular expression for string/enum fields |
| `min_length` / `max_length` | String, enum, or array length bounds |

Unknown columns are rejected by default. Set `extra_fields: ignore` to drop every undeclared column, or use `ignore_fields: [export_note]` to drop only named columns. Both are explicit data-boundary choices. Use `prompt_fields: [field_a, field_b]` to allow-list the fields that a referenced behavior may send to its model. An empty list means no input fields are sent to an LLM; deterministic rules can still use the validated record.

##### 2. Define cross-field rules

The contract engine supports these reusable record-level rules:

| Rule | Meaning |
|---|---|
| `sum_equals` | One numeric field equals the sum of configured component fields, with optional tolerance |
| `date_order` | One ISO-8601 date/datetime must be on or after another |
| `ratio_equals` | A numeric field equals a configured numerator/denominator calculation with multiplier, offset, and tolerance |
| `compare` | Compare two compatible fields using `lt`, `lte`, `gt`, `gte`, `eq`, or `ne` |
| `required_if` | Require an optional field when another field equals a declared value |
| `forbidden_if` | Require a field to be absent when another field equals a declared value |

All rules are declared under `input.validation`. Their field references and types are checked by the linter before runtime.

##### 3. Reference the contract from a behavior

A behavior references a contract by its filename stem. Do not duplicate an `input:` block in that behavior; the reusable contract supplies it.

```yaml
name: summarize_order.v1
contract: orders.v1

model:
  provider: ollama
  name: llama3

output:
  schema:
    summary: string
```

Multiple behaviors can reference the same contract while defining different output schemas and execution policies. A behavior's hash includes the referenced contract hash, and each runtime trace records the contract name, version, and hash. Project-level `contracts/` and `behaviors/` files take precedence over packaged examples, so you can own and evolve your schemas without editing installed files. Create a new versioned contract file when you intentionally change a data boundary.

#### Behavioral output governance

A behavior can carry task-specific system instructions and declarative output policies. These rules are generic and belong to the behavior—not to a particular model or industry.

```yaml
name: review_record.v1
model:
  provider: ollama
  name: qwen2.5:7b
  keep_alive: 10m
  options:
    num_ctx: 4096
    num_predict: 450

instructions: |
  Identify only observations supported by the supplied input.
  Never infer an outcome that is not present in the source data.

input:
  prompt_fields: [record_status, amount]
  schema:
    record_status: string
    amount: {type: float, coerce: true}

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
  evidence:
    array_fields: [findings]
```

Supported output policies:

- `output.consistency.array_boolean`: enforce a declared relationship between an array and a boolean field. This example requires a review recommendation exactly when findings are present.
- `output.evidence.array_fields`: require each string item to reference at least one exact supplied input field using `[field_name]`. References must be in the prompt allow-list and present in that record.
- Top-level `instructions`: append behavior-specific system instructions after the generated output-schema instructions. Input is still treated as untrusted data; the schema and deterministic policies remain authoritative.

When an LLM response fails JSON parsing, output schema validation, or a configured output policy, Plumber retries once with the validation error and a correction request. The corrected response passes the same validators; a retry does not bypass enforcement.

Evidence references establish which input fields the model says it relied on. They do not prove that the interpretation is correct, that the field is reliable, or that a conclusion follows from it. Domain rules, source-document checks, authorisation and human review remain application responsibilities.

Ollama model options are behavior-configurable. Supported options currently include `num_ctx`, `num_predict`, `num_gpu`, `top_p`, `top_k`, `repeat_penalty`, and `seed`; `keep_alive` controls model residency. Ollama controls GPU offload automatically unless an explicit `num_gpu` layer setting is provided. See the [health-insurance Ollama example](examples/health_insurance_claims/README.md) for a complete runnable workflow. The provider calls Ollama's native `/api/chat` endpoint with separate `system` and `user` messages and JSON response mode; it does not require LangChain.

##### 4. Lint and validate without a model

```bash
plumber contract list
plumber contract lint orders.v1
plumber contract validate orders.v1 --input @one-record.json
```

The validate command reports whether the record passed and what handling policies ran, without printing the normalized record or calling a model. For Python batch jobs:

```python
from vaiibu.plumber import lint_contract, validate_contract

lint_contract("orders.v1")
prepared_record, handling = validate_contract("orders.v1", row_dict)
```

`validate_contract` returns a copied, prepared record and field-name-only handling metadata. It never modifies the supplied input mapping. For batch processing, create a `ContractValidator` once and call `.validate(row)` for each record; this loads and lints the contract only once.

##### Starter and full examples

- Copy `examples/contracts/starter.v1.yaml` into your project's `contracts/` directory to start a new contract.
- `src/vaiibu/plumber/contracts/health_insurance_claims.v1.yaml` demonstrates a larger typed source contract with optional rejection reasons, financial ratios, numeric field comparisons, and conditional rules.
- `examples/health_insurance_claims/` contains a CSV batch runner that validates records through the public contract API.
- `health_claim_status_echo.v1` demonstrates a behavior that references the health-claims contract without embedding a duplicate input schema. It only mirrors the source's existing status; it does not make coverage or fraud decisions.

Plumber stays domain-agnostic: the health-claims file is one reusable contract example, not a schema imposed on other users or industries.

## Production deployment (Docker / cloud)

The recommended production topology is a separately deployed Rust Core data plane with the Python SDK configured to route supported provider requests through it. Deploy Core as a standalone container in your private network; connect it outbound to Plumber Cloud only when centralized policy distribution and metadata telemetry are required. The Python wheel and the Core container are separate artifacts.

- Docker: build from the repository root with `docker build -t plumber-core .` or use the hardened Compose stack in [deploy/docker](deploy/docker/).
- Kubernetes: install the Helm chart in [deploy/kubernetes/helm](deploy/kubernetes/helm/) on EKS, GKE, AKS, or a private cluster.
- Cloud containers: reference deployments for AWS ECS/Fargate, Google Cloud Run, and Azure Container Apps live in [deploy/cloud](deploy/cloud/).
- Python-to-Core routing: set `PLUMBER_CORE_URL` to the private Core Service address in the Python application (for example, `http://plumber-plumber-core:8080` for the documented Helm release). Gemini and Ollama calls route through this endpoint; a behavior-level `model.base_url` overrides it.
- Shared enforcement state: Redis/Valkey supports atomic global rate limits, per-rule stateful counters, shared approval metadata/decisions, and signed-tenant nonce replay protection across Core replicas. Set `PLUMBER_REDIS_URL` and `PLUMBER_SHARED_STATE_REQUIRED=true`; `/readyz` checks that the shared backend is reachable. The current adapter expects a compatible standalone Redis/Valkey primary endpoint; Redis Cluster/Sentinel discovery is not supported.
- Authenticated policy distribution: Core verifies Ed25519 policy bundles and supports a key-ID public-key ring with overlapping key rotation. The offline `plumber-policy` CLI generates keys and signs/verifies YAML or JSON bundles. Keep publisher private keys outside Core. The hosted Plumber Cloud policy API still needs integration with this signing workflow; do not enable strict signed-policy mode against an endpoint that does not emit matching signed bundles.
- Prometheus: Core exports low-cardinality request counts, response classes, active requests and latency buckets at `/metrics`. Keep the scrape endpoint on the private service network.
- Signed tenant identity: optionally require Ed25519-signed tenant assertions with Redis-backed replay protection by setting `PLUMBER_TENANT_IDENTITY_REQUIRED=true`, pinning `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY`, and enabling `PLUMBER_SHARED_STATE_REQUIRED=true`. The private signing key stays at trusted ingress.
- Cloud-native configuration: environment variables override YAML settings. In production, Core requires an upstream URL, rejects unauthenticated admin mode, and requires HTTPS plus a node token for Cloud sync. `/livez` and `/readyz` are provided for orchestrator health probes.

**Remaining scaling boundary:** with Redis configured, global rate limits, stateful rule counters, pending approval metadata and decisions, and signed-tenant nonce replay protection are shared across Core replicas. Approval records contain metadata and an invocation hash only; prompts, tool arguments and request bodies are not persisted. A Core restart still interrupts its active HTTP request, and Plumber never automatically replays a potentially side-effecting invocation. Audit buffers and local JSONL files remain node-local.

See [deploy/README.md](deploy/README.md) for the full production deployment guide, provider examples, security model, and configuration reference.

## Plumber Core (Rust proxy)

The Python package manages the executable, but Core remains an independent out-of-process service. You can also build it from source:

    cd plumber-rust
    cargo build --locked --release

The packaged default config binds to loopback and points to a local upstream at 127.0.0.1:9000. It includes sample payment schema/rate-cap rules and a database-write human-approval rule to demonstrate policy enforcement. Replace these sample rules and the upstream address with your own before routing real traffic; the sample configuration is not a production policy.

### Production deployment checklist

- Put the proxy behind a trusted ingress or private network boundary. The proxy does not authenticate arbitrary data-plane callers itself.
- Treat x-tenant-id and the tenant query parameter as untrusted input. Strip caller-supplied values at the ingress and inject the tenant ID from authenticated identity context.
- Configure a strong admin token with PLUMBER_ADMIN_TOKEN. Never enable unauthenticated admin access in production.
- Terminate TLS at a trusted ingress when traffic crosses an untrusted network.
- Configure Redis/Valkey and `PLUMBER_SHARED_STATE_REQUIRED=true` for shared rate limits and stateful counters across replicas; without Redis, these remain process-local.
- Restrict access to audit logs and define retention/rotation. Audit buffers and local JSONL files remain node-local and are not a cryptographically tamper-evident ledger; export them to a durable, access-controlled audit system for fleet-wide retention.
- Store cloud and upstream credentials in a secret manager, not in source control.
- Load-test with representative upstream latency and payload sizes before production rollout.

The packaged default YAML is for local development, not a production configuration. Review plumber-rust/src/config.rs for all supported settings.

## Development

Python:

    python -m pip install -e ".[dev]"
    python test.py
    python -m pytest tests
    python -m build
    python -m twine check dist/*

Rust:

    cd plumber-rust
    cargo fmt --all
    cargo clippy --locked --all-targets --all-features
    cargo test --locked --all-targets
    cargo build --locked --release

GitHub Actions tests Python 3.10–3.13 and builds/tests the Rust Core. Tagging a release as vX.Y.Z builds platform-specific Core archives, publishes SHA256SUMS, creates the GitHub release, and publishes the matching Python distribution to PyPI.

## Documentation and benchmark

- **Online documentation:** https://vaiibu.vercel.app/plumber
- **Release candidate:** Plumber v0.2.2 (merged to `main`; GitHub/PyPI/GHCR publication is pending the `v0.2.2` tag)
- **Latest published release:** v0.2.1
- **Reproducible benchmarks:** see [benchmarks/README.md](benchmarks/README.md) and [benchmarks/contract_benchmark.py](benchmarks/contract_benchmark.py).

The v0.2.1 health-claims source-snapshot benchmark validated 15,000 rows across 58 columns with 15,000 accepted and 0 rejected. One local Linux x86_64 / Python 3.13.5 run measured 5,661.81 rows/second including CSV parsing; validator-only p99 was 0.5192 ms. This is one machine-specific source-snapshot measurement, not a cross-platform guarantee or an independent local installation of the PyPI wheel. The private sample CSV is not published.

CI for v0.2.1 reports 214 runtime-harness tests, 59 pytest tests, and 39 Rust tests passed; the four supported Core release targets and PyPI publishing workflow also completed successfully. See the linked Actions run and benchmark report for scope and caveats.

## Publishing

The standalone Plumber distribution is **vaiibu-plumber**. The Vaiibu umbrella distribution is **vaiibu** and installs Plumber as a dependency. The generic PyPI name **plumber** belongs to an unrelated project.

The PyPI release workflow uses a Trusted Publisher configured for:

- Owner: CraigMLdsouza
- Repository: plumber
- Workflow: .github/workflows/release.yml
- Environment: pypi

Then push a version tag matching the Python, Cargo and launcher versions, for example v0.2.2. The release workflow builds and validates the Python distribution and all Core binaries before creating the GitHub release. It then attaches the binaries with a SHA256 manifest and publishes the Python wheel and source distribution to PyPI. A missing or mismatched release asset causes the Python launcher to fail clearly rather than substituting an incompatible binary.

## Security notes

The SDK verifies release archive hashes against SHA256SUMS before extraction. This detects corruption and mismatched assets; it is not an independent signature and depends on the integrity of the GitHub release process. The v0.2.2 release candidate contains Ed25519-authenticated policy bundles, key-ID-based key rotation, and static multi-upstream routing; these capabilities are not yet available from the published v0.2.1 package. The offline policy publisher is not a hosted Cloud signing service; integrate Cloud signing and install trusted public keys before enabling strict signed-policy enforcement against a Cloud endpoint.

See SECURITY.md for deployment and vulnerability-reporting details.

## License

AGPL-3.0-only. See LICENSE.


## Vaiibu Python distribution architecture

Vaiibu uses a native Python namespace so products can be installed and released independently without competing for a shared `vaiibu/__init__.py`.

- Product distributions use names such as `vaiibu-plumber` and import paths such as `vaiibu.plumber`.
- Every product owns only its own namespace subtree (for example, `src/vaiibu/plumber/`).
- The umbrella distribution is maintained in the central Vaiibu repository under `python/`. It contains dependency metadata only and does not ship files into the shared `vaiibu/` import namespace.
- `pip install vaiibu` currently installs Plumber. Future products will be added as optional umbrella extras once those product distributions are published.

For a new Vaiibu Python product, create a separate subpackage under `src/vaiibu/<product>/`, omit `src/vaiibu/__init__.py`, and ensure its wheel includes only its own subtree. See the [Vaiibu Python packaging guide](https://github.com/CraigMLdsouza/vaiibu/blob/main/python/README.md).

### Publishing the Vaiibu umbrella distribution

Publish Plumber first so the umbrella dependency can resolve. The umbrella
package has its own version and release tag: update
`python/pyproject.toml` in the central Vaiibu repository, configure a PyPI Trusted Publisher
for owner `CraigMLdsouza`, repository `vaiibu`, workflow
`publish-python.yml`, and environment `pypi`, then push a tag such as
`vaiibu-v0.1.0`. This publishes the metadata-only `vaiibu` distribution;
it does not create or replace any product code.
