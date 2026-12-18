# Plumber by Vaiibu

**Deterministic governance for AI agent workflows.**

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

### Supported prebuilt Core platforms

- Linux x86_64 and aarch64 (glibc)
- macOS Intel (x86_64) and Apple Silicon (arm64)
- Windows x86_64

Alpine/musl Linux, Windows ARM64 and other targets are not covered by the published binaries. Build Core from source for unsupported environments, or set VAIIBU_PLUMBER_CORE_PATH to an executable you manage.

The cached binary can be overridden explicitly:

    # Linux/macOS
    export VAIIBU_PLUMBER_CORE_PATH=/opt/plumber/bin/plumber-core

    # PowerShell
    $env:VAIIBU_PLUMBER_CORE_PATH = "C:\tools\plumber-core.exe"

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

#### Custom input contracts

Plumber is not tied to one dataset or domain. Each behavior owns its input and output schemas, and input-boundary relaxations are explicit per behavior. The default remains strict: unexpected columns, missing required fields, invalid types, and invalid enum values are rejected.

Input schemas support:

- `coerce: true` on an integer, float, or boolean field for safe, explicit conversion of common CSV string representations. Model outputs are never coerced.
- `optional: true` with a field-specific `missing_values: ["?", "", "N/A"]` list. Only those exact markers are omitted; other values still undergo strict type and enum validation.
- `minimum` and `maximum` for numeric input fields.
- `input.ignore_fields` for named source columns that must be dropped, or `input.extra_fields: ignore` to drop all undeclared columns. The default is `reject`.
- `input.prompt_fields` as an allow-list for what reaches a model prompt. All fields are still validated and remain available to deterministic rules; only the selected fields are sent to the model. When omitted, legacy behavior sends the full validated input.
- `input.validation.sum_equals` and `input.validation.date_order` for cross-field checks.

For example:

```yaml
input:
  extra_fields: reject
  ignore_fields: [source_export_note]
  schema:
    amount_a: {type: float, coerce: true, minimum: 0}
    amount_b: {type: float, coerce: true, minimum: 0}
    shipping: {type: float, coerce: true, minimum: 0}
    optional_reference:
      type: string
      optional: true
      missing_values: ["", "N/A"]
    total: {type: float, coerce: true, minimum: 0}
  validation:
    sum_equals:
      - total: total
        components: [amount_a, amount_b, shipping]
        tolerance: 0.01
```

The runtime trace records field names handled by coercion, missing-value rules, or ignored-column policies; it does not include the values. Input and output validation logs show field types rather than payload contents.

See `examples/insurance_claims/` for a complete CSV-oriented behavior contract with numeric coercion, selective unknown markers, explicit target-column exclusion, claim arithmetic, and date-order checks. It is an example of a project-specific contract, not an insurance schema imposed on other Plumber users.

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
- Treat stateful and rate-limit counters as local to one Core process; they reset on restart and are not shared across replicas.
- Restrict access to audit logs and define retention/rotation. The current JSONL audit file is append-oriented, not a cryptographically tamper-evident ledger.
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

## Publishing

The standalone Plumber distribution is **vaiibu-plumber**. The Vaiibu umbrella distribution is **vaiibu** and installs Plumber as a dependency. The generic PyPI name **plumber** belongs to an unrelated project.

Before the first release, configure a PyPI Trusted Publisher for:

- Owner: CraigMLdsouza
- Repository: plumber
- Workflow: .github/workflows/release.yml
- Environment: pypi

Then push a version tag matching the Python and Cargo versions, for example v0.2.0. The release workflow builds and validates the Python distribution and all Core binaries before creating the GitHub release. It then attaches the binaries with a SHA256 manifest and publishes the Python wheel and source distribution to PyPI. A missing or mismatched release asset causes the Python launcher to fail clearly rather than substituting an incompatible binary.

## Security notes

The SDK verifies release archive hashes against SHA256SUMS before extraction. This detects corruption and mismatched assets; it is not an independent signature and depends on the integrity of the GitHub release process. The current cloud policy bundle SHA-256 field is also an integrity check, not an authenticated cryptographic signature. Do not describe it as signed policy provenance.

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
