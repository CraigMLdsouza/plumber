# Plumber architecture and trust boundaries

This document explains the responsibilities of the Python SDK, Rust Core, and optional Cloud connection. It focuses on request flow, data boundaries, shared state, and operational failure behavior.

## 1. Component responsibilities

| Component | Responsibility | Deployment boundary |
|---|---|---|
| Python SDK | Reusable input contracts, deterministic record validation, behavior execution, output validation, trace metadata | Imported by the application or run as a CLI |
| Plumber Core | HTTP reverse proxy and request policy enforcement, MCP tool-call inspection, routing, limits, approval waits, audit events | Separate Rust process/container in the application's private network |
| Redis/Valkey | Shared rate-limit counters, stateful rule counters, pending approval metadata/decisions, tenant nonce replay protection | Private state service reachable by each Core replica |
| Optional Plumber Cloud connection | Core node registration/heartbeat, policy polling, metadata telemetry | Outbound connection from Core to configured Cloud endpoint |
| Policy publisher | Offline Ed25519 signing and verification of policy bundles | Trusted release/operator environment, separate from data-plane Core |

The SDK and Core are complementary, not interchangeable. The SDK governs data as it is prepared and returned by a Python behavior. Core governs HTTP traffic crossing a proxy boundary.

## 2. Python behavior lifecycle

A behavior references one reusable input contract and defines model/provider instructions and output governance.

```text
Application input
      |
      v
Resolve behavior + referenced contract
      |
      v
Prepare input
  - aliases to canonical fields
  - configured missing values
  - explicit coercion / normalization
  - ignore or reject unknown fields
      |
      v
Validate input
  - types and field constraints
  - deterministic cross-field rules
      |
      v
Build prompt from input.prompt_fields
      |
      v
Configured provider call
      |
      v
Parse structured response
      |
      v
Validate output schema
      |
      v
Enforce output policies
  - array / boolean consistency
  - evidence references
  - conditional evidence references
  - prohibited output terms
      |
      v
Return validated result + trace
```

The runtime can retry a model response that fails parsing, output schema validation, or configured output policies. Retried output passes through the same validation pipeline. The deterministic contract itself does not prove domain meaning or model reasoning correctness.

Input contracts can also be used without any provider call through `lint_contract`, `validate_contract`, and `ContractValidator`.

## 3. Core request lifecycle

Core is a reverse proxy. A request is processed through these broad stages:

1. Resolve the tenant. In normal mode the legacy tenant extraction path is used. In signed mode, verify the Ed25519 assertion and reserve its nonce in state.
2. Enforce the configured maximum request body size while buffering the request for policy evaluation.
3. Apply the global per-tenant sliding-window rate limit when enabled.
4. Detect JSON-RPC 2.0 MCP `tools/call` messages and extract the tool name and arguments. Other bodies remain ordinary HTTP proxy traffic.
5. Evaluate every matching rule against the original caller-facing path and, for parsed tool calls, the tool selector.
6. If allowed, route to a statically configured upstream. Apply path-prefix stripping if selected for that route.
7. Forward the upstream response, filtering hop-by-hop headers. Response bodies are streamed incrementally.
8. Record metadata-only audit outcomes and update low-cardinality metrics.

A policy rejection stops forwarding. A rule with `require-approval` waits on the original request until approval, denial, or expiry. Core does not create a detached durable job and does not replay the original request after a process restart.

## 4. Route and policy separation

The upstream route table and policy rules solve different problems:

- A **route** determines where a request can be sent. It is operator-configured and matched from the incoming path. Request data cannot choose or override the upstream origin.
- A **rule** determines whether a request matching a path/tool selector satisfies a policy constraint, should be blocked, or requires a human decision.

Routes use longest-prefix matching with path-segment boundaries. Rules use their own optional path and tool selectors. Rules are evaluated against the original request path, not the path after route prefix stripping.

Core does not dynamically discover upstreams and does not presently support arbitrary method/header/JSON-path rule selectors.

## 5. Tenant and trust model

### Signed tenant identity

When signed tenant mode is enabled, Core does not trust the legacy `X-Tenant-ID` header or the `tenant` query parameter. A trusted ingress authenticates the caller, derives a tenant ID, signs a short-lived assertion using an Ed25519 private key, and sends the assertion headers to Core.

Core holds only the matching public key. The signer must remove any caller-supplied `X-Plumber-Tenant-*` headers before adding trusted values. The nonce is reserved in shared state to prevent replay across replicas.

See [signed tenant assertion details](CORE_API.md#5-signed-tenant-assertion).

### Provider credentials

For direct provider-SDK proxy integrations, the application holds the provider key and sends the normal authorization header through Core. Core forwards eligible request headers but does not store provider credentials. Keep Core behind a private network and do not place credentials in URLs.

### Admin credentials

The approval API requires `X-Admin-Token` using the configured `PLUMBER_ADMIN_TOKEN` or YAML `admin_token`. Keep the API private and grant access only to the reviewer service or operators who are allowed to decide protected operations.

### Policy publisher keys

Policy bundle signing private keys belong in a trusted publisher/release environment, not in Core or the customer data plane. Core is configured with public keys only. The existing CLI supports offline signing and verification; hosted Cloud policy publishing and KMS/HSM integration are separate work.

## 6. Shared state and replica behavior

Redis/Valkey is used for coordination that must be shared by Core replicas:

- Global per-tenant rate-limit counters.
- Per-rule per-tenant stateful request counters.
- Pending approval metadata and decisions.
- Signed tenant nonce replay protection.

Without shared state, some features operate only within one process. Production configuration validation requires Redis and `shared_state_required=true` for signed tenant identity. Use a compatible private Redis/Valkey primary endpoint. Redis Cluster/Sentinel discovery is not implemented in this version.

The readiness endpoint checks state-store health. If a required state backend is unavailable, Core may return HTTP 503 rather than silently proceeding, depending on the rule and fail-closed configuration.

## 7. Failure semantics

| Failure | Current behavior |
|---|---|
| Policy violation with effective fail-closed | Reject request and do not forward |
| Policy violation with allow-rule fail-open | Record a flag and forward |
| Block rule violation | Reject regardless of fail-open |
| Global rate limit exceeded | HTTP 429 |
| Shared state unavailable during a required check | HTTP 503 in fail-closed paths |
| Approval denied | HTTP 403 |
| Approval expires | Deny with fail-closed; allow to continue with global fail-open |
| Upstream transport failure | HTTP 502 fail-closed; HTTP 200 with `fail_open:true` body if fail-open |
| Core restart during approval wait | Original request is interrupted; no automatic replay |
| Unknown-length upstream response exceeds size ceiling after streaming begins | Response stream is terminated |

Client applications must distinguish provider errors from Core-generated responses and must inspect the fail-open body before treating a 2xx response as success.

## 8. Data and observability boundary

- Core request bodies are buffered in memory only for request handling and policy checks; they are not intentionally written into the audit JSONL.
- Approval metadata includes the tenant, tool, rule, IDs, expiry, and an invocation hash. It does not include the original arguments or request body.
- Audit events include timestamp, node, tenant, request ID, caller path/method, optional tool, outcome, rule names, reasons, and latency.
- Prometheus metrics are low-cardinality and do not label by tenant, request path, model, or tool name.
- Python failure logging retains output digest/length and diagnostic metadata rather than raw model output by default.

These defaults reduce payload retention, but they do not remove the operator's obligations. Tenant IDs, path segments, rule names, exception details, provider logs, application logs, crash dumps, reverse-proxy logs, and external tracing systems still need review. Apply appropriate file permissions, retention, redaction, and access controls.

Local audit JSONL is not tamper-evident. Use your organization's approved durable log pipeline and integrity controls when audit evidence must meet a regulatory or contractual standard.

## 9. Performance and transport considerations

- Core buffers incoming request bodies for policy evaluation up to `max_body_bytes`; large uploads and streaming request bodies are not supported as an unbuffered path.
- Upstream response bodies are streamed so SSE/chunked responses can reach callers before the upstream completes.
- The response size ceiling is enforced while streaming. An unknown-length response that crosses the ceiling after headers have been sent is terminated.
- Core's current upstream HTTP client timeout is fixed at 30 seconds.
- Approval-gated calls hold the request open for the approval TTL.
- Core does not retry or replay side-effecting operations after uncertain failure.

Load test representative request and response sizes, provider latencies, approval durations, Redis behavior, and concurrency in the actual target deployment.

## 10. What this architecture does not claim

Plumber is not a semantic truth engine, a full JSON Schema implementation, an OPA/Rego engine, a durable workflow orchestrator, a hosted policy publisher, a compliance certification, or a replacement for application authorization. It provides configurable structural and deterministic controls at specific boundaries. Application owners remain responsible for domain correctness, user authorization, identity proofing, idempotency, human-review procedure, and environment security.
