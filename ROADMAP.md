# Plumber production-readiness roadmap

This is the working delivery checklist for hardening Plumber Core and Plumber Cloud for real production teams. Keep this file current as milestones are completed. A checklist item is **Done** only when its acceptance test is implemented and passing; manifest examples alone do not count as a provider deployment.

Last updated: 2026-12-19 (Ed25519 tenant identity added)

## Architecture direction

- **Data plane:** independent Rust `plumber-core` instances deployed inside the customer network / VPC.
- **Shared enforcement state:** Redis or Valkey for atomic rate limits and stateful rule counters across Core replicas.
- **Durable control-plane state:** PostgreSQL for policy versions, approvals, fleet inventory and durable audit metadata.
- **Control plane:** Plumber Cloud distributes authenticated/signed policy versions and collects metadata only. It does not need customer request payloads or inbound network access to customer nodes.
- **Application layer:** Python SDK and other clients connect to the private Core endpoint; provider/model routing remains independent of cloud control-plane availability.

## Milestone 1 — Distributed state and request reliability

Goal: run multiple Core replicas without changing enforcement semantics.

- [x] Define the shared Redis/Valkey adapter and retain in-memory mode for local development.
- [x] Enforce global per-tenant rate limits through one atomic Redis Lua sliding-window operation.
- [x] Enforce per-rule stateful caps through the same shared atomic state path.
- [x] Add bounded Redis connection pooling, URL credential parsing, RESP2 support and TLS via `rediss://`.
- [x] Fail startup when `PLUMBER_SHARED_STATE_REQUIRED=true` but Redis is missing/unreachable.
- [x] Make `/readyz` test the shared-state backend so unhealthy nodes leave service.
- [x] Add an independent-store concurrency integration test and Redis service to CI.
- [x] Add Docker Compose, Helm, ECS, Cloud Run and Azure Container Apps Redis configuration examples.
- [x] Persist metadata-only approval requests and decisions in shared Redis/Valkey with per-approval TTL; never persist tool arguments or request payloads.
- [x] Deliver reviewer decisions across Core replicas using atomic state transitions and bounded polling; expose a fleet-wide pending approval list.
- [x] Add cross-registry Redis concurrency/integration tests and expiry behavior; interrupted HTTP requests are never automatically replayed after a Core restart.
- [ ] Add explicit restart/orphaned-approval reconciliation tests and operational alerts for pending records whose originating request was interrupted.
- [ ] Define Redis outage/recovery behavior under active load and add failover tests.
- [ ] Define request idempotency/correlation semantics for retried proxied operations.

Current boundary: rate limits, stateful rule counters, approval metadata and decisions are shared when Redis is configured. In-flight request waiters live in their originating Core process; if that process restarts, the HTTP request is interrupted and is never replayed. Approval metadata expires by TTL. Audit buffers/files remain node-local. The initial adapter targets a standalone Redis/Valkey primary endpoint; Redis Cluster redirection/Sentinel discovery and custom private CA roots are not supported yet.

## Milestone 2 — Security and policy integrity

Goal: ensure nodes enforce only authenticated, current, customer-authorized policy.

- [x] Implement Core-side Ed25519 verification against a pinned 32-byte public key, strict rejection mode and tamper/wrong-key tests.
- [x] Add an offline Ed25519 policy publisher CLI for key generation, bundle signing, verification and PKCS#8 private-key permission checks.
- [x] Add V2 key-ID-bound signatures and Core keyring verification with overlapping-key rotation and explicit key revocation by removing a trusted key ID.
- [ ] Integrate the signer with the hosted Cloud policy API and production KMS/HSM-backed private-key lifecycle; the hosted Cloud service is not present in this repository.
- [ ] Add node registration and revocable per-node identity.
- [ ] Add mTLS certificate rotation and documented overlap/expiry behavior.
- [x] Add an opt-in Ed25519-signed tenant assertion contract; strict mode ignores legacy tenant hints, rejects expired/invalid assertions and forwards only the verified tenant.
- [x] Add Redis-backed nonce replay protection across Core replicas and tests for valid, tampered, stale, spoofed and replayed assertions.
- [x] Document the trusted-ingress contract and public-key configuration in Docker Compose, Helm, ECS, Cloud Run and Azure examples.
- [ ] Add standard gateway/ingress adapters and support tenant-identity key IDs with overlapping rotation/revocation.
- [ ] Add admin API roles/permissions beyond a single shared token.
- [ ] Add policy versions, monotonic rollback protection, staged activation and rollback to last-known-good.
- [ ] Add replay protection and expiry to policy packages and node credentials (tenant assertion replay protection is implemented separately).
- [ ] Add security integration tests for invalid signatures, unauthorized nodes, revoked identities, expired bundles and tenant spoof attempts.

Existing safeguards: production config checks, admin token authentication, optional Cloud mTLS, private-service deployment guidance and fail-closed policy defaults. These are not substitutes for the remaining controls above.

## Milestone 3 — Observability, streaming and operations

Goal: operate Core under sustained model and tool traffic with usable telemetry and graceful degradation.

- [x] Add a basic Prometheus `/metrics` endpoint with bounded-cardinality request totals, response classes, active requests and latency histogram.
- [ ] Extend metrics with upstream/policy/backend health and decision counters, then publish dashboards and alerts.
- [ ] Add OpenTelemetry traces and propagation across inbound request, policy evaluation and upstream call.
- [ ] Add opt-in GenAI usage telemetry (provider/model, latency, status and token usage when reliably available); never collect prompts or tool arguments.
- [ ] Implement SSE and token-streaming passthrough with bounded streaming limits and cancellation propagation.
- [ ] Preserve graceful shutdown and add explicit in-flight request draining / timeout tests.
- [ ] Standardize structured logs and redact secrets, prompts, arguments and response bodies.
- [ ] Add durable audit export with retry, backpressure, retention and delivery guarantees.
- [ ] Add load, stress, fault-injection and soak tests with explicit throughput and latency SLOs.
- [ ] Publish operator dashboards and actionable alerts for upstream failures, policy blocks and state-backend degradation.

Existing safeguard: Core already handles SIGINT/SIGTERM with graceful Axum shutdown. The current proxy buffers upstream responses and is not suitable for SSE/token streaming until that work is done.

## Milestone 4 — Cloud deployment and release engineering

Goal: make deployment, promotion, upgrades and rollback repeatable for platform teams.

- [x] Add a multi-stage hardened Docker image and Docker Compose baseline.
- [x] Add a Helm chart with private ClusterIP service, resource limits, probes and security context.
- [x] Add ECS/Fargate, Cloud Run and Azure Container Apps reference manifests.
- [x] Validate cloud manifests and Helm rendering in CI.
- [x] Add Docker runtime HTTP round-trip smoke test in CI.
- [x] Add multi-architecture GHCR publishing workflow with provenance/SBOM configuration.
- [ ] Publish and verify real versioned AMD64/ARM64 images in GHCR; pin by digest in examples.
- [ ] Add Redis/PostgreSQL secret, network, backup and HA guidance for EKS/GKE/AKS and managed cloud services.
- [ ] Add disruption budgets, topology spread, startup budgets and autoscaling guards for Kubernetes.
- [ ] Add real deployment smoke tests in AWS, GCP and Azure accounts (not only YAML parsing).
- [ ] Add multi-node rollout tests with shared state, policy compatibility and approval safety.
- [ ] Add SDK-to-remote-Core end-to-end tests for Gemini, Ollama and MCP clients.
- [ ] Publish compatibility matrix, migration, backup/restore and rollback guides.
- [ ] Cut a production release only after all release gates are met.

Provider examples are templates, not provider deployments. Cloud account deployment, GHCR publication, real multi-region/HA testing and production certification must be separately verified.

## Definition of production-ready

A release is not called production-ready until all four milestone exit criteria are met: multi-node enforcement (including approvals) is consistent; policies and node identities are cryptographically authenticated; operators can observe and stream real workloads safely; and supported deployment targets pass real environment smoke tests.
