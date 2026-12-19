# Production readiness status

Last reviewed: 2026-12-20  
Repository: `CraigMLdsouza/plumber`  
Main commit reviewed: `7b15db25bf516b51005a46dc948d21882d86e81c` (latest `main` before this documentation update)  
Release candidate: `v0.2.2` (version tag and publishing still pending)

This document distinguishes capabilities present in the repository from capabilities that still require integration or operational validation. It is not a claim that every deployment topology has been production-certified.

## PR #26 product and documentation review

The feature branch now includes a consolidated developer documentation set: the [documentation index](README.md), [contract authoring](CONTRACTS.md), [behavior authoring](BEHAVIORS.md), [Core policy authoring](CORE_POLICY.md), [Core API and wire contracts](CORE_API.md), [Core configuration](CONFIGURATION.md), expanded [integration recipes](INTEGRATIONS.md), [architecture](ARCHITECTURE.md), and [troubleshooting](TROUBLESHOOTING.md). The top-level README has been reworked as the product entry point. These pages are written against the current Rust/Python implementation and explicitly describe unsupported or incomplete areas, including HTTP-only MCP proxying, fixed upstream timeout, approval request lifecycle, and the hosted Cloud policy-publisher boundary.

The same branch also fixes Windows test-harness console encoding and removes rejected JSON values and unknown property names from Core schema-validation error messages. The latter change is intended to keep policy response reasons and audit metadata from echoing submitted values. The new exact-head CI run must pass before this PR is merged. Do not treat the historical `main` verification snapshot below as verification of PR #26.

The latest `main` commit reviewed here (`7b15db2`) passed push-triggered CI run `50393287327` (run #164). All six jobs passed: Rust Core, the Docker image smoke test, and Python 3.10, 3.11, 3.12 and 3.13. The Docker job validated deployment manifests, linted/rendered Helm, built the production image and completed the hardened-container upstream round trip. Python 3.12 also built and validated the distributions. The release-publishing workflow was skipped because this was not a release-tag event.

## Current verification

The CI run for PR #19 (run 143), release preparation PR #20 (run 148), streaming/integration PR #21 (run 156; GitHub Actions run ID `50390619966`), and streaming lifecycle PR #22 (GitHub Actions run ID `50391508422`) completed successfully before merge. PR #21's run covered:

- Python 3.10, 3.11, 3.12 and 3.13 test jobs; Python 3.12 also built and validated the package distributions.
- Rust formatting, Clippy, the full test suite, optimized release build, runtime configuration smoke test and policy-publisher CLI smoke test.
- Production Docker image build and hardened-container round trips through two configured upstreams.
- A delayed two-event SSE response: the first event reached the caller in 0.043 seconds, before the mock upstream completed its 3-second delay; the second event was also received.
- Response-size enforcement: a known oversized upstream response returned 413.
- Helm lint/render, including multi-upstream routing configuration, and deployment-manifest validation.

PR #22's CI run (`50391508422`) additionally verified that the active-request gauge stays at 1 while an SSE response is open and returns to 0 after the response completes. Its Python matrix, Rust formatting/Clippy/tests/release build, binary smoke tests, Helm checks and Docker integration job all passed.

The streaming/integration work is merged to `main` in commit `98f6c57e576e6b5f0b4310c35d0bd92a98c222b3`; streaming lifecycle accounting and downstream-disconnect cancellation are merged in `3e15faa0973d231abe9750638afd5fd7ba4e7c07`. The published release remains v0.2.1 until the v0.2.2 tag is pushed and its release workflow successfully publishes the GitHub assets, PyPI distributions and GHCR image. Do not describe v0.2.2 as published before verifying those artifacts.

## Milestone 1 — Production data-plane packaging and deployment

Status: implemented and CI-verified; validate in each target account/cluster before production use.

- Standalone Rust Core binary, separate from the Python SDK process.
- Multi-stage Docker build; non-root runtime user, read-only/hardened Compose deployment, health endpoint and container smoke test.
- Kubernetes Helm chart with probes, resource controls, non-root security context and configuration/secrets integration.
- Deployment templates for AWS ECS/Fargate, Google Cloud Run and Azure Container Apps.
- Python SDK can route supported provider traffic to a separately deployed Core using `PLUMBER_CORE_URL`.
- Core supports an explicit, validated multi-upstream route table with longest-path-prefix matching, optional prefix stripping, and a default fallback; Compose, Helm, ECS, Cloud Run and Azure templates expose the configuration.
- Upstream response bodies are forwarded incrementally, including SSE/chunked streaming responses, while enforcing the configured response-size ceiling; the CI Docker test verifies time-to-first-event before the upstream stream completes.
- Copyable integration recipes are published for Python OpenAI/Anthropic SDKs, Node.js OpenAI, generic HTTP clients, and HTTP-based MCP endpoint routing. Streaming support is merged and verified in PR #21; lifecycle metrics and upstream cancellation on downstream disconnect are verified in PR #22.
- Multi-architecture GHCR image workflow targets Linux amd64 and arm64.
- The prepared v0.2.2 Core release matrix targets Linux x86_64/aarch64, macOS Intel/Apple Silicon, and Windows x86_64. Only Linux x86_64/aarch64, macOS Intel, and Windows x86_64 assets are present in the published v0.2.1 release; Apple Silicon becomes downloadable only after v0.2.2 is published.

Operational validation still required: build/push a versioned image, deploy it into representative AWS/GCP/Azure or Kubernetes environments, exercise ingress/TLS and secret injection, and run load/failure tests using each provider's actual networking and Redis service.

## Milestone 2 — Distributed enforcement and identity security

Status: implementation and CI coverage present; production key-management integrations remain outstanding.

- Redis/Valkey-backed shared rate limits and stateful rule counters.
- Shared approval metadata and atomic approval decisions across Core replicas.
- Signed tenant assertions using Ed25519 with Redis-backed nonce replay protection.
- Ed25519 policy bundle verification, key-ID-based publisher keyring and overlapping key rotation.
- Offline `plumber-policy` CLI for key generation, YAML/JSON signing and verification.
- Deployment configuration exposes policy keyrings to Docker Compose, Helm, ECS, Cloud Run and Azure Container Apps.

Important boundaries:

- Redis/Valkey is required for cross-replica shared enforcement and replay protection. Use a managed, private, persistent endpoint with TLS. The current adapter does not provide Redis Cluster redirection or Sentinel discovery.
- Tenant signing private keys belong at the trusted ingress, never in Core or client containers.
- Policy publisher private keys belong in a controlled signing environment. The CLI is not itself a hosted KMS/HSM signing service.
- The repository contains the signing contract and offline publisher. The hosted Plumber Cloud policy API must still be integrated with this signing workflow before claiming that Cloud automatically publishes authenticated V2 bundles.
- Do not enable strict signed-policy enforcement against a Cloud endpoint until that endpoint actually emits matching signed bundles and the corresponding public keyring is installed.

## Milestone 3 — Operations, observability and recovery

Status: foundational capabilities implemented; operational depth remains.

Implemented:
- `/livez` and `/readyz` health endpoints.
- Streaming upstream responses avoid buffering a complete generated response in Core memory; known-length oversized responses are rejected before forwarding, and unknown-length streams are terminated when the configured limit is exceeded.
- Active-request metrics and request duration accounting remain live through response streaming and are released when the stream completes; Core cancels upstream reads when the downstream response consumer closes.
- Configured audit paths are checked before serving; inability to open the file fails startup, and runtime write failures are logged.
- Low-cardinality Prometheus request, response-class, active-request and latency metrics at `/metrics`.
- Redis-backed shared approval coordination and readiness behavior.
- Container and Helm smoke tests.

Still required for a mature production operations posture:
- OpenTelemetry traces and correlated upstream/provider latency and error metrics.
- Policy decision, rejection, Redis health and approval lifecycle metrics, designed to avoid high-cardinality labels and sensitive data.
- Published dashboards, actionable alert rules, SLOs and runbooks.
- External/durable audit export, retention and rotation. Local JSONL/audit buffers remain node-local; do not represent them as a tamper-evident ledger.
- Chaos tests for Redis outages, node termination, policy rollout, approval timeout and upstream failure.
- Documented backup/restore and disaster-recovery exercises.

Plumber intentionally does not replay an interrupted approval-gated invocation after a Core restart. Clients must reconcile uncertain side effects with their own idempotency keys.

## Milestone 4 — Release and customer acceptance

Status: release candidate prepared; publication and customer acceptance remain pending.

1. Run full CI on the exact release tag and verify all target binaries and the multi-architecture container image.
2. Publish Python distributions through the configured PyPI Trusted Publisher, GitHub release archives with SHA-256 manifest, and GHCR image tags/digests.
3. Verify installation from the published wheel in clean Python 3.10–3.13 environments and verify Core binary download/hash verification on every supported platform.
4. Deploy the exact immutable image digest to a staging environment; validate TLS, authentication, signed tenant identity, Redis shared state, policy signing/rotation, readiness, metrics and graceful shutdown.
5. Run representative load, soak, failover and security tests; record results and known limits before promoting to production.

The current published v0.2.1 release does not contain these post-release capabilities. v0.2.2 is not consumable until its release workflow has published the tag, GitHub assets, PyPI distribution and GHCR image.

## Known architectural boundaries

- Upstream route tables are static startup configuration; changing destinations requires a controlled config rollout. Core does not provide dynamic service discovery or per-route credentials.
- Request bodies are still buffered for deterministic policy/schema evaluation (within `max_body_bytes`); only upstream responses are streamed. For chunked/unknown-length responses that exceed the configured limit after headers are sent, Core terminates the stream and the caller observes an incomplete response.
- Core restarts interrupt in-flight requests; no automatic replay is performed.
- Redis shared-state support currently expects a compatible standalone Redis/Valkey primary endpoint, not Redis Cluster/Sentinel discovery.
- Audit files/buffers are node-local and are not a cryptographically tamper-evident ledger.
- Prometheus metrics are intentionally low-cardinality; full tracing, dashboards and alerting are not yet included.
- The offline policy publisher does not replace a hosted Cloud publisher, KMS/HSM integration, transparency log or monotonic anti-rollback policy-version enforcement.
- Deployment templates and CI smoke tests do not substitute for validation in the customer's cloud account, ingress, IAM, secrets and network environment.

## Release rule

Only mark a milestone complete when implementation, automated tests, documentation and an environment-level acceptance check all agree. Keep repository `main` capabilities distinct from the last published version, and promote the same immutable container digest between environments.
