# Troubleshooting Plumber

This guide maps common installation, integration, policy, and operations symptoms to concrete checks. For configuration names and exact response bodies, use the [configuration reference](CONFIGURATION.md) and [Core API reference](CORE_API.md).

## 1. Python installation succeeds, but Core is not available

**Symptoms:** `plumber install-core` or the first `plumber core` command cannot find or execute the binary.

Check:

1. Confirm the Python package and `CORE_VERSION` are aligned with a published GitHub release.
2. Confirm the machine has outbound HTTPS access to GitHub Releases for the initial binary download.
3. Confirm the platform is supported: Linux x86_64/aarch64 with glibc, macOS Intel/Apple Silicon, or Windows x86_64.
4. Alpine/musl Linux is not currently a downloadable binary target. Build Core from source on a supported Rust toolchain.
5. If using an externally built binary, set `VAIIBU_PLUMBER_CORE_PATH` (or compatibility alias `PLUMBER_CORE_PATH`) to the executable file.

The launcher verifies the release archive against `SHA256SUMS` and verifies the binary's reported version. It does not silently accept an unrelated latest binary.

## 2. Core starts but the caller receives 404 upstream_route_not_found

This means no explicit route matched the incoming path and no fallback `upstream_url` was configured.

Check:

- The request path starts with the configured `path_prefix`.
- Prefix matching follows path-segment boundaries. `/api` does not match `/apix`.
- `strip_prefix` controls the path sent to the upstream, not whether a route matches.
- The provider SDK may append `/v1` or another path to its configured base URL. Include the route prefix in the base URL and account for the remaining provider path.
- If an explicit route is not intended, configure a fallback `upstream_url`.

For multi-provider routing, see [Integration guide](INTEGRATIONS.md).

## 3. A request is blocked unexpectedly

A Core-generated HTTP 403 for ordinary JSON requests contains `error: policy_blocked`, the rule name, and reasons. For an MCP `tools/call`, the HTTP status is 403 and the body is a JSON-RPC error.

Check:

1. Which `path_prefix` and `tool` selectors matched the request?
2. Does the schema apply to the entire HTTP JSON body or, for MCP tool calls, to `params.arguments`?
3. Is `additionalProperties: false` rejecting a field the caller sends?
4. Are required fields absent or numeric/string bounds violated?
5. Does a `max_requests` cap apply to this tenant/rule window?
6. Is an `action: block` rule configured without constraints? That blocks every matching request.

Use a known safe request to test the schema, then review the rule in [Core policy authoring](CORE_POLICY.md). Do not switch to fail-open merely to suppress a block without understanding the violated condition.

## 4. A rule flags a request but forwards it

This is the expected behavior for an `action: allow` rule when a constraint is violated and the effective fail-closed setting is false. Core records a `flag` outcome and forwards the request. The effective setting comes from the rule-level `fail_closed` value when present, otherwise the global setting.

An `action: block` rule rejects a constraint violation regardless of fail-open. A block rule without constraints denies all matching requests.

## 5. Global rate limit or stateful cap returns 429/503

- HTTP 429 `rate_limited` means the global per-tenant 60-second limit was exceeded.
- HTTP 503 `policy_state_unavailable` means Core could not complete a shared policy-state check in a fail-closed path.
- Verify `PLUMBER_REDIS_URL` reaches the expected Redis/Valkey primary endpoint.
- For shared limits across replicas, configure all Core nodes with the same shared backend and set `PLUMBER_SHARED_STATE_REQUIRED=true`.
- Check Redis authentication, TLS, connectivity, firewall rules, memory, and readiness probes.
- Avoid using a per-process in-memory state configuration as evidence of fleet-wide enforcement.

## 6. Approval is pending, rejected, or expires

Approval rules suspend the original request while Core waits.

- List pending approvals with `GET /admin/approvals` and the `X-Admin-Token` header.
- Decide with `POST /admin/approvals/{id}` and `{"decision":"approved"}` or `{"decision":"denied"}`.
- HTTP 404 means the ID is unknown, expired, or already decided.
- HTTP 503 indicates approval state is unavailable.
- The default TTL is 300 seconds and can be set using `hitl_ttl_seconds`.
- With Redis shared state, a decision can be received by a different Core replica from the one holding the original wait.
- A Core restart still interrupts the original request. No retry/replay occurs.

The notification webhook is best-effort. Treat it as a signal to a reviewer interface, not as a durable queue. Do not expose the admin API publicly.

## 7. Signed tenant identity returns 401 or 503

HTTP 401 `tenant_identity_invalid` covers missing/malformed headers, expired timestamps, invalid signatures, or nonce replay. HTTP 503 `tenant_identity_backend_unavailable` indicates that replay-protection state could not be used.

Check:

- All four `X-Plumber-Tenant-*` headers are present.
- Tenant ID uses only the allowed ASCII characters and is at most 128 bytes.
- Timestamp is positive Unix seconds and within the configured skew.
- Nonce is fresh, 16–128 URL-safe characters, and unique for every assertion.
- Signature is a 64-byte Ed25519 signature encoded as 128 hexadecimal characters.
- Signer and Core use the same public/private key pair and exactly the documented canonical byte sequence.
- Trusted ingress removes caller-provided tenant-assertion headers before setting its own.
- In production, Redis and `shared_state_required=true` are configured.

This format is not JWT. See [Core API: signed tenant assertion](CORE_API.md#5-signed-tenant-assertion).

## 8. Upstream returns 502 or an unexpected 200 error

When the upstream transport fails:

- Fail-closed mode returns HTTP 502 `upstream_unavailable`.
- Fail-open mode currently returns HTTP 200 with `{"error":"upstream_unavailable","fail_open":true}`.

With fail-open, clients must inspect the response body. A 2xx status does not prove the provider completed the request. Do not use fail-open for non-idempotent operations without application-level reconciliation.

Check DNS, upstream TLS, egress firewall rules, provider URL, credentials, and whether the upstream is reachable from the Core container rather than only from your laptop.

Core's current upstream timeout is fixed at 30 seconds.

## 9. Request or response exceeds max_body_bytes

The default `max_body_bytes` is 1 MiB. Increase it only after considering memory pressure and concurrency.

- Oversized incoming request: HTTP 413 `payload_too_large`.
- Known-length oversized upstream response: HTTP 413 `upstream_response_too_large`.
- Unknown-length response exceeds limit after streaming has begun: Core terminates the stream because headers may already have been sent.

Use realistic test payloads in staging and monitor active requests, memory, latency, and upstream response sizes.

## 10. SDK output fails validation even though the model returned JSON

Valid JSON is not necessarily a valid contract result.

Check:

- Required fields and exact scalar types in `output.schema`.
- Enum membership and array item types.
- Configured behavior-level `validation` rules.
- `output.consistency.array_boolean` invariants.
- Required or forbidden evidence references.
- Prohibited terms that may also match negated language.

Use `plumber simulate` to inspect the prompt without calling the model, `plumber lint` to validate the behavior definition, and a fixed input set to reproduce the output. Use `plumber contract validate` to test the input contract independently of the model.

Evidence references confirm field provenance only. They do not prove semantic correctness. Keep a reviewer-labelled evaluation set for any domain-specific quality claim.

## 11. Where to look next

- [Documentation index](README.md)
- [Contract authoring](CONTRACTS.md)
- [Core policies](CORE_POLICY.md)
- [Core API and errors](CORE_API.md)
- [Configuration](CONFIGURATION.md)
- [Integrations](INTEGRATIONS.md)
- [Deployment](../deploy/README.md)
- [Production readiness and remaining release gates](PRODUCTION_READINESS.md)
