# Plumber Core HTTP API reference

Plumber Core is an HTTP reverse proxy with policy enforcement. This document lists the endpoints and response shapes implemented by the current Rust Core.

## 1. Service endpoints

| Method | Path | Success response | Purpose |
|---|---|---|---|
| GET | `/healthz` | `204 No Content` | Basic health probe |
| GET | `/livez` | `204 No Content` | Liveness probe |
| GET | `/readyz` | `204 No Content` or `503` | Readiness, including shared-state backend health |
| GET | `/metrics` | Prometheus text | Low-cardinality Core metrics |
| GET | `/admin/approvals` | JSON array | List currently pending approvals |
| POST | `/admin/approvals/{id}` | JSON object | Approve or deny a pending invocation |

Keep the admin and metrics endpoints on a private service network. Do not expose them directly to the public internet.

## 2. Admin authentication

Configure a secret token in the environment:

```bash
PLUMBER_ADMIN_TOKEN="$(openssl rand -hex 32)"
```

Core accepts the token in the `X-Admin-Token` header. The environment variable takes precedence over the `admin_token` YAML setting.

If no token is configured, the admin API is disabled and returns HTTP 403, unless `admin_allow_unauthenticated: true` is explicitly set for local development. Core logs a warning in that mode. Production validation rejects unauthenticated admin mode.

Example request:

```bash
curl -H "X-Admin-Token: $PLUMBER_ADMIN_TOKEN" \
  http://127.0.0.1:8080/admin/approvals
```

An invalid or missing token returns HTTP 403 with an error object:

```json
{"error":"invalid admin token"}
```

When the API is disabled, the error is:

```json
{"error":"admin API disabled: no admin token configured"}
```

## 3. Human approval endpoints

### List pending approvals

`GET /admin/approvals` returns a JSON array. Each pending record contains:

```json
{
  "id": "b4af4ce0-2c04-4a37-b973-53b02fef11d3",
  "tenant": "tenant-acme",
  "tool": "payments.transfer",
  "rule": "payments.approval-required",
  "invocation_hash": "sha256-hex-digest",
  "created_at": "2026-12-20T10:00:00Z",
  "expires_at": "2026-12-20T10:05:00Z"
}
```

The example values are illustrative. `invocation_hash` is a SHA-256 fingerprint of the tool name and canonicalized arguments. The request body and tool arguments are deliberately not stored in the approval record.

### Decide an approval

`POST /admin/approvals/{id}` accepts exactly one decision value:

```bash
curl -X POST \
  -H "X-Admin-Token: $PLUMBER_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"decision":"approved"}' \
  http://127.0.0.1:8080/admin/approvals/APPROVAL_ID
```

To deny, send `{"decision":"denied"}`.

| Status | Meaning | Example body |
|---|---|---|
| 200 | Decision accepted | `{"id":"...","decision":"approved"}` |
| 400 | Missing or unsupported decision | `{"error":"decision must be approved|denied"}` |
| 403 | Admin token missing, invalid, or API disabled | `{"error":"invalid admin token"}` |
| 404 | Unknown, expired, or already-decided approval | `{"error":"unknown, already decided or expired approval"}` |
| 503 | Shared approval state unavailable | `{"error":"approval_state_unavailable","message":"..." }` |

Approval semantics are important:

- The protected request remains open while Core waits for a decision.
- The pending record stores metadata and an invocation hash, not prompts or arguments.
- When Redis/Valkey is configured, approval metadata and decisions are shared across Core replicas.
- Without shared state, approvals are local to one process.
- The approval expires after `hitl_ttl_seconds` (default 300 seconds).
- A Core restart interrupts its in-flight request. The request is not replayed automatically.
- An expired approval is denied when the global `fail_closed` setting is true. With global fail-open, it is allowed to continue. Keep fail-closed enabled for protected operations.

### Approval webhook

When `hitl_webhook_url` / `PLUMBER_HITL_WEBHOOK_URL` is configured, Core sends a best-effort metadata-only POST notification when an approval is registered:

```json
{
  "event": "approval.requested",
  "approval_id": "b4af4ce0-2c04-4a37-b973-53b02fef11d3",
  "tenant": "tenant-acme",
  "tool": "payments.transfer",
  "rule": "payments.approval-required",
  "expires_at": "2026-12-20T10:05:00Z"
}
```

Webhook delivery is asynchronous and does not gate approval registration. Do not treat the notification as a durable queue or a guaranteed delivery channel.

## 4. Proxy errors and status codes

Core does not wrap every upstream response in a common envelope. When a request is allowed, the upstream HTTP status, response body, and eligible headers are forwarded. The following JSON envelopes describe Core-generated policy and infrastructure responses.

| HTTP status | Error | When it occurs |
|---|---|---|
| 401 | `tenant_identity_invalid` | Missing, invalid, expired, tampered, or replayed signed tenant assertion |
| 413 | `payload_too_large` | Incoming request body exceeds `max_body_bytes` |
| 413 | `upstream_response_too_large` | Known-length upstream response exceeds the body limit before forwarding |
| 403 | `policy_blocked` | An HTTP JSON request violates a blocking policy |
| 403 | `approval_denied` / `approval_expired` | An approval was denied or expired under fail-closed mode |
| 404 | `upstream_route_not_found` | No configured route or fallback upstream matches the path |
| 429 | `rate_limited` | Global per-tenant sliding-window cap exceeded |
| 502 | `upstream_unavailable` | Upstream request failed and Core is fail-closed |
| 503 | `tenant_identity_backend_unavailable` | Replay-protection state store is unavailable |
| 503 | `policy_state_unavailable` | A required policy/rate-limit state check could not run |
| 503 | `approval_state_unavailable` | Approval state could not be registered/read |
| 503 | readiness failure | `/readyz` cannot reach required state backend |

### HTTP policy block

For ordinary HTTP JSON requests, a policy block is returned as:

```http
HTTP/1.1 403 Forbidden
Content-Type: application/json
```

```json
{
  "error": "policy_blocked",
  "rule": "invoices.validate-create",
  "reasons": ["$.amount: value is above maximum 1000000"]
}
```

The rule name and reasons are examples. Policy validation errors are designed to describe the failed constraint without echoing rejected values.

### MCP tool-call policy block

For parsed JSON-RPC 2.0 `tools/call` requests, Core returns HTTP 403 with a JSON-RPC error body:

```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "error": {
    "code": -32000,
    "message": "plumber policy block [payments.validate]: ..."
  }
}
```

The original JSON-RPC request ID is preserved. MCP clients should handle the transport-level HTTP status as well as the JSON-RPC error.

### Other common envelopes

```json
{"error":"payload_too_large","limit_bytes":1048576}
```

```json
{"error":"upstream_response_too_large","limit_bytes":1048576}
```

```json
{"error":"rate_limited"}
```

```json
{"error":"upstream_route_not_found"}
```

```json
{"error":"upstream_unavailable"}
```

With fail-open enabled, an upstream transport failure is currently returned as HTTP 200 with:

```json
{"error":"upstream_unavailable","fail_open":true}
```

Clients that use fail-open must inspect this body; a 2xx status does not necessarily mean the upstream operation completed. Do not enable fail-open for side-effecting or safety-critical calls unless the application explicitly handles this response.

For unknown-length/chunked upstream responses, the size limit may be crossed after response headers have been sent. Core terminates the response stream in that case. The caller will observe an incomplete stream rather than a new JSON error body.

## 5. Signed tenant assertion

Signed tenant identity lets a trusted ingress assign the tenant after authenticating the original caller. It is not a JWT and not a bearer token. Core verifies a short-lived Ed25519 assertion carried in four headers.

Enable it with:

```yaml
tenant_identity_required: true
tenant_identity_public_key: "<64 hex characters for the 32-byte Ed25519 public key>"
tenant_identity_max_skew_seconds: 60
```

In production, signed tenant identity requires Redis/Valkey and `shared_state_required: true` so nonce replay protection works across replicas.

### Required headers

| Header | Format |
|---|---|
| `X-Plumber-Tenant-Id` | 1–128 ASCII letters, digits, dot, underscore, colon, or hyphen |
| `X-Plumber-Tenant-Timestamp` | Positive Unix timestamp in seconds |
| `X-Plumber-Tenant-Nonce` | 16–128 URL-safe characters: letters, digits, hyphen, underscore |
| `X-Plumber-Tenant-Signature` | 64-byte Ed25519 signature encoded as 128 hexadecimal characters |

The Core public key is 32 raw Ed25519 bytes represented by 64 hexadecimal characters. The matching private key must remain at the trusted ingress signer.

### Signed message format

The signer and verifier construct exactly these bytes:

1. UTF-8 bytes for `plumber-tenant-identity:v1`, followed by one NUL byte.
2. Tenant ID byte length as unsigned 64-bit big-endian, then tenant ID UTF-8 bytes.
3. Timestamp as signed 64-bit big-endian.
4. Nonce byte length as unsigned 64-bit big-endian, then nonce ASCII bytes.

Core rejects timestamps outside `tenant_identity_max_skew_seconds` (default 60, configured maximum 600), invalid signatures, malformed identifiers, and repeated nonces. The nonce is stored for the assertion's validity window plus a small margin.

### Ingress requirements

1. Authenticate the caller using your own identity provider.
2. Remove any caller-supplied `X-Plumber-Tenant-*` headers.
3. Derive the tenant ID from the authenticated identity, not from an untrusted request field.
4. Generate a fresh cryptographically random nonce for each assertion.
5. Sign the exact byte sequence above with the ingress private key.
6. Forward the four headers to Core over a private, authenticated network path.

When signed mode is enabled, Core ignores the legacy `X-Tenant-ID` header and removes the `tenant` query parameter before forwarding. See the [deployment guide](../deploy/README.md#10-signed-tenant-identity-and-replay-protection) for a Python signing helper.

## 6. Audit JSONL schema

Set `audit_path` or `PLUMBER_AUDIT_PATH` to append one JSON object per line:

```json
{
  "ts": "2026-12-20T10:00:00Z",
  "node_id": "core-01",
  "tenant": "tenant-acme",
  "request_id": "c28e7c18-0d93-4c13-a67b-e2e9cf93c2cf",
  "path": "/mcp",
  "method": "POST",
  "tool": "payments.transfer",
  "outcome": "block",
  "rules": ["payments.approval-required"],
  "reasons": ["policy constraint failed"],
  "latency_ms": 2.31
}
```

Fields:

- `ts`: RFC3339 UTC timestamp.
- `node_id`: configured node ID, or resolved runtime node identity.
- `tenant`: tenant used for policy evaluation.
- `request_id`: generated Core request identifier.
- `path`, `method`: caller-facing HTTP path and method.
- `tool`: optional parsed MCP tool name.
- `outcome`: operational outcome such as `allow`, `block`, `flag`, `require-approval`, `approved`, `denied`, `expired`, or a state/upstream error outcome.
- `rules`: matched rule names.
- `reasons`: constraint/policy reasons. Treat these as operational metadata, not as a complete decision explanation for a human auditor.
- `latency_ms`: elapsed request handling time in milliseconds.

Core does not intentionally store prompts, tool arguments, or response bodies in audit events. Schema validation messages avoid echoing rejected values. Still review your own rule names, paths, tenant identifiers, and configured reason text before enabling audit export.

Local JSONL is append-only operational output, not a cryptographically tamper-evident ledger. Files and in-memory buffers are node-local. Configure file permissions, retention, rotation, backups, and export to your approved durable logging system. The configured audit file must be openable at Core startup or Core exits with an error.

## 7. Metrics

`GET /metrics` exports low-cardinality Prometheus metrics for request totals, active requests, response status classes, and request duration. Tenant IDs, paths, model names, prompts, and tool names are not metric labels. Keep the scrape endpoint private.

## 8. Transport and limits

- Request bodies are buffered for rule/schema evaluation up to `max_body_bytes`.
- Upstream response bodies are streamed incrementally, including SSE and chunked responses.
- A known `Content-Length` above the configured limit is rejected before the response is forwarded.
- An unknown-length response that crosses the ceiling after streaming begins is terminated.
- Core's upstream HTTP client currently has a fixed 30-second timeout. It is not exposed as a Core YAML or environment setting in this version.
- Core does not automatically replay interrupted or side-effecting requests.

See [Core policy](CORE_POLICY.md), [configuration](CONFIGURATION.md), and [production deployment](../deploy/README.md).
