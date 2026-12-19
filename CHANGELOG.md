# Changelog

All notable changes to Plumber are recorded here.

## Unreleased

### Added
- Behavior-specific `instructions` for system-prompt composition without embedding domain prompts in the Plumber runtime.
- Declarative `output.consistency.array_boolean` policies for cross-field logical invariants.
- Declarative `output.evidence.array_fields` policies that require output findings to reference input fields allowed by `input.prompt_fields` and present in the current record.
- A corrective retry for model responses that fail parsing, output schema validation, or configured output policies; retried output is revalidated through the same pipeline.
- Configurable Ollama `model.options` (`num_ctx`, `num_predict`, `num_gpu`, `top_p`, `top_k`, `repeat_penalty`, `seed`) and `model.keep_alive`.
- Native Ollama `/api/chat` provider calls with distinct system/user message roles and JSON mode; the Ollama provider no longer depends on LangChain.
- Reasoning-aware Ollama response handling that separates `message.thinking` and inline `<think>` blocks from final content, captures completion/token timing metadata, and distinguishes generation-budget exhaustion from empty final output.
- Optional `model.capture_thinking` for explicitly retaining raw reasoning traces; raw traces are omitted by default to reduce sensitive-data retention.
- A local Ollama health-claims human-review example with model-aware resumability, a prompt-safe input allow-list, output/evidence governance, GPU diagnostics, and benchmark reporting.
- Unit tests for output consistency, evidence references, prompt composition, behavior linting, and corrective retry.
- Declarative `output.evidence.conditional_references` policies that require or forbid evidence citations when prompt-allowlisted input fields match configured scalar values.
- Configurable `output.prohibited_terms` policies for blocking forbidden phrases in generated output.
- A reusable, dependency-free `vaiibu.plumber.testing.MockOllamaServer` for scripted local provider responses, request capture, delays, disconnects, malformed bodies, and NDJSON pulls.
- Local-only Ollama endpoint defaults with explicit opt-in for remote destinations, bounded request timeouts, response-envelope checks, and fail-closed handling for `done_reason=length`.
- Privacy-safe failure diagnostics that retain error type, attempt count, latency, output digest, and output length without persisting raw model responses.
- Trace provenance fields for contract hashes, timestamps, attempts, trace schema version, schema validity, policy validity, and the configured validation checks; the legacy `validated` field remains for compatibility.
- Health-claims CSV header preflight, including missing required columns, aliases, case normalization, duplicate headers, and contract-configured extra-column handling.
- Example runner configuration precedence (CLI, environment, behavior YAML, defaults), latest-record-wins resume/reporting, torn-JSONL-tail recovery, output-path safety checks, and restrictive POSIX file permissions.
- Windows Python 3.10–3.13 CI coverage alongside the existing Linux matrix.
- Regression and integration tests for the privacy, transport, evidence, resume, trace, configuration, and CSV preflight cases above.
- Comprehensive developer references for reusable contract authoring, Core policy design, HTTP/MCP integrations, Core endpoints and response contracts, environment configuration, signed tenant assertions, and audit JSONL.
- A dedicated Python behavior guide covering Gemini/Ollama configuration, output validation, defaults, normalization, deterministic paths, and corrective retry.
- A product-focused README and documentation index that separate the Python SDK, Core proxy, deployment workflow, and operational boundaries.
- Core schema validation diagnostics that avoid echoing rejected values or unexpected JSON property names into policy responses and audit reasons.
- UTF-8-safe standalone test harness output for Windows consoles.
- Behavior prompt simulation now includes configured instructions, output policies, and only the fields allowed by `input.prompt_fields`.
- Python output-validation diagnostics no longer echo rejected field values for pattern and forbidden-value failures.

### Notes
- Evidence references verify field provenance pointers only; they do not prove that a model's interpretation is correct.
- The claims example is human-review triage only and is not a claim adjudication, coverage, medical, legal, settlement, or fraud decision.
- This work has not yet been assigned a release version. Run the CI matrix and review the pull request before preparing a package release.

## 0.2.2 — release candidate (2026-12-19; not yet published)

### Added
- Fixed, operator-configured multi-upstream routing in Plumber Core. Route by path prefix to different model providers, MCP HTTP services, or internal APIs from one Core deployment.
- Native macOS Apple Silicon (aarch64) Core release binary and Python launcher platform detection.
- Longest-prefix matching, path-segment boundary matching, optional prefix stripping, query-string preservation, and a default fallback upstream.
- `PLUMBER_UPSTREAM_ROUTES` JSON environment configuration, plus Helm values and Docker Compose, AWS ECS, Google Cloud Run, and Azure Container Apps examples.
- Ed25519 policy signing and verification with the offline `plumber-policy` CLI, key IDs, and overlapping trusted-key rotation.
- Shared Redis/Valkey coordination for distributed rate limits, stateful rule caps, approvals, and signed-tenant nonce replay protection.
- Signed tenant identity assertions and production-oriented deployment templates for Docker, Kubernetes, ECS/Fargate, Cloud Run, and Azure Container Apps.

### Improved
- Stream upstream HTTP response bodies incrementally so SSE and chunked model output reaches callers without waiting for the full response; apply the configured response-size ceiling while streaming.
- Keep active-request and duration metrics alive through streamed response completion, and stop upstream reads when a downstream caller closes its response.
- Added integration recipes for Python OpenAI/Anthropic SDKs, Node.js OpenAI, generic HTTP clients, internal APIs, and HTTP-based MCP endpoints.
- Configured audit files must open successfully before Core accepts traffic; runtime audit serialization and write failures are logged.
- Response forwarding preserves repeated headers such as `Set-Cookie` and filters hop-by-hop response headers named by `Connection`.
- Rule path-prefix matching now respects complete path segments.
- CI covers Rust formatting, Clippy, tests, release build, policy publisher smoke tests, Python 3.10–3.13, Helm rendering, hardened Docker image builds, and multiple real upstream round-trips.
- Documentation clarifies data-plane/control-plane boundaries, signed-policy integration requirements, shared-state requirements, and operational limitations.

### Operational notes
- Routes are static startup configuration. Changing a destination requires a controlled configuration rollout.
- Core does not store provider API keys; trusted clients or ingress layers supply upstream credentials.
- Local JSONL audit files are not a tamper-evident ledger. Use an external audit sink with retention and access controls where compliance requires it.
- The offline policy publisher does not replace a hosted Cloud signing service, KMS/HSM integration, automated key distribution, or a transparency log.
- Production acceptance still requires deployment and load/failure testing in the target customer's cloud account, networking, IAM, secrets, and Redis/Valkey environment.

### Upgrade (after publication)

Once the `v0.2.2` release workflow has completed successfully, upgrade the Python package with:
```bash
python -m pip install --upgrade vaiibu-plumber
```

The matching container image is available only after publication:
```bash
docker pull ghcr.io/craigmldsouza/plumber-core:0.2.2
```
