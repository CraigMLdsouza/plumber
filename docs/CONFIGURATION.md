# Plumber configuration reference

Core accepts a YAML configuration file plus environment overrides. The CLI applies the configuration file first, then environment variables, then explicit CLI flags. Therefore, the precedence is:

```text
CLI flags > environment variables > YAML file > built-in defaults
```

The Python SDK has a small number of separate runtime settings described below.

## 1. Minimal Core config

```yaml
listen: "127.0.0.1:8080"
upstream_url: "https://api.example.internal"
fail_closed: true
rate_limit_per_minute: 0
max_body_bytes: 1048576
node_id: "plumber-node-1"
audit_path: "./var/audit.jsonl"

upstream_routes: []
rules: []
```

The default listen address is `127.0.0.1:8080`. The default body limit is 1 MiB. The global per-tenant rate limit defaults to `0`, which disables the global cap. The default `fail_closed` is true.

## 2. Core YAML settings

| Setting | Type | Default | Description |
|---|---|---:|---|
| `listen` | string | `127.0.0.1:8080` | Bind address in `host:port` form |
| `upstream_url` | URL string | empty | Fallback upstream origin. Required in production unless routes are configured. |
| `upstream_routes` | list | empty | Static path-prefix to upstream mappings. |
| `fail_closed` | boolean | `true` | Global default for fail-closed behavior. |
| `rate_limit_per_minute` | integer | `0` | Global per-tenant sliding 60-second request cap; zero disables it. |
| `max_body_bytes` | integer | `1048576` | Maximum buffered request and forwarded response size. |
| `node_id` | string | empty | Node identifier used in audit and control-plane metadata. |
| `audit_path` | path string | unset | Append-only local JSONL audit file. Startup fails if configured file cannot be opened. |
| `redis_url` | URL string | unset | Redis/Valkey URL for shared rate limits, stateful counters, approvals, and replay protection. |
| `shared_state_required` | boolean | `false` | Refuse startup unless a shared-state URL is configured. |
| `tenant_identity_required` | boolean | `false` | Require signed Ed25519 tenant assertions. |
| `tenant_identity_public_key` | hex string | unset | 32-byte Ed25519 public key, represented as 64 hex characters. |
| `tenant_identity_max_skew_seconds` | integer | `60` | Maximum accepted timestamp skew; valid range is 1–600 seconds. |
| `cloud_url` | URL string | unset | Optional Plumber Cloud control-plane endpoint. |
| `cloud_node_token` | secret | unset | Node credential for Cloud synchronization. |
| `cloud_poll_seconds` | integer | `15` | Cloud policy/heartbeat polling interval. |
| `cloud_policy_public_key` | hex string | unset | Legacy single Ed25519 public key used for V1 compatibility. |
| `cloud_policy_public_keys` | map | empty | Key-ID to public-key map for signed V2 policy bundles and key rotation. |
| `require_signed_policies` | boolean | `false` | Reject unsigned or unauthenticated policy bundles. Requires a trusted public key. |
| `cloud_client_cert_pem` | file path | unset | Optional mTLS client certificate file for Cloud sync. |
| `cloud_client_key_pem` | file path | unset | Optional mTLS client private-key file. Must be set with the certificate. |
| `cloud_ca_pem` | file path | unset | Optional CA PEM file for Cloud endpoint verification. |
| `hitl_ttl_seconds` | integer | `300` | How long approval requests remain pending. |
| `admin_token` | secret | unset | Token required for `/admin/*`; prefer the environment variable. |
| `admin_allow_unauthenticated` | boolean | `false` | Local-development-only admin bypass. Rejected in production mode. |
| `hitl_webhook_url` | URL string | unset | Best-effort webhook for metadata-only approval-request notifications. |
| `rules` | list | empty | Ordered policy rules. See [Core policy](CORE_POLICY.md). |

### Static upstream route format

Each entry in `upstream_routes` has these fields:

```yaml
upstream_routes:
  - name: openai
    path_prefix: /openai
    upstream_url: https://api.openai.com
    strip_prefix: true
```

- `name` must be unique and non-empty.
- `path_prefix` must be an absolute path without a query, fragment, or whitespace.
- `upstream_url` must be an HTTP or HTTPS URL with a host. Embedded credentials, query strings, and fragments are rejected.
- `strip_prefix` defaults to false.

The longest matching path prefix wins. Matching respects complete path segments. A configured `upstream_url` is used as a fallback for requests that match no explicit route.

### Rule format

See [Core policy authoring](CORE_POLICY.md) for the complete rule semantics. A rule supports `name`, `enabled`, `action`, `fail_closed`, `path_prefix`, `tool`, `schema`, `max_requests`, and `window_seconds`.

## 3. Core environment variables

Environment variables override the same YAML setting when present. Values are parsed according to their target type; malformed booleans, integers, JSON route arrays, or public-key maps cause startup/configuration errors.

| Variable | Maps to | Notes |
|---|---|---|
| `PLUMBER_LISTEN` | `listen` | Core bind address |
| `PLUMBER_UPSTREAM_URL` | `upstream_url` | Fallback upstream origin |
| `PLUMBER_UPSTREAM_ROUTES` | `upstream_routes` | JSON array of route objects; example below |
| `PLUMBER_FAIL_CLOSED` | `fail_closed` | Boolean |
| `PLUMBER_RATE_LIMIT_PER_MINUTE` | `rate_limit_per_minute` | Integer; zero disables global cap |
| `PLUMBER_MAX_BODY_BYTES` | `max_body_bytes` | Integer |
| `PLUMBER_NODE_ID` | `node_id` | Audit/control-plane node identifier |
| `PLUMBER_AUDIT_PATH` | `audit_path` | Local JSONL path; empty unsets it |
| `PLUMBER_REDIS_URL` | `redis_url` | Use `rediss://` for TLS in production |
| `PLUMBER_SHARED_STATE_REQUIRED` | `shared_state_required` | Boolean |
| `PLUMBER_TENANT_IDENTITY_REQUIRED` | `tenant_identity_required` | Boolean |
| `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY` | `tenant_identity_public_key` | 64-hex Ed25519 public key |
| `PLUMBER_TENANT_IDENTITY_MAX_SKEW_SECONDS` | `tenant_identity_max_skew_seconds` | Integer from 1 to 600 |
| `PLUMBER_CLOUD_URL` | `cloud_url` | Cloud control-plane URL |
| `PLUMBER_CLOUD_NODE_TOKEN` | `cloud_node_token` | Secret; inject from a secret manager |
| `PLUMBER_CLOUD_POLL_SECONDS` | `cloud_poll_seconds` | Integer |
| `PLUMBER_CLOUD_POLICY_PUBLIC_KEY` | `cloud_policy_public_key` | Legacy single-key format |
| `PLUMBER_CLOUD_POLICY_PUBLIC_KEYS` | `cloud_policy_public_keys` | JSON object mapping key IDs to 64-hex public keys |
| `PLUMBER_REQUIRE_SIGNED_POLICIES` | `require_signed_policies` | Boolean |
| `PLUMBER_CLOUD_CLIENT_CERT_PEM` | `cloud_client_cert_pem` | File path |
| `PLUMBER_CLOUD_CLIENT_KEY_PEM` | `cloud_client_key_pem` | File path; configure with client certificate |
| `PLUMBER_CLOUD_CA_PEM` | `cloud_ca_pem` | CA certificate file path |
| `PLUMBER_HITL_TTL_SECONDS` | `hitl_ttl_seconds` | Integer |
| `PLUMBER_ADMIN_TOKEN` | `admin_token` | Secret; takes precedence over YAML |
| `PLUMBER_ADMIN_ALLOW_UNAUTHENTICATED` | `admin_allow_unauthenticated` | Local development only |
| `PLUMBER_HITL_WEBHOOK_URL` | `hitl_webhook_url` | Approval notification URL |
| `PLUMBER_ENV` | startup validation mode | Set to `prod` or `production` to enable production configuration checks. |

Example route environment variable:

```bash
export PLUMBER_UPSTREAM_ROUTES='[
  {"name":"openai","path_prefix":"/openai","upstream_url":"https://api.openai.com","strip_prefix":true},
  {"name":"anthropic","path_prefix":"/anthropic","upstream_url":"https://api.anthropic.com","strip_prefix":true}
]'
```

For a compact one-line value in a container environment, remove the whitespace and line breaks.

## 4. Python SDK and binary launcher settings

These variables are read by the Python SDK/launcher rather than the Rust Core configuration parser:

| Variable | Purpose |
|---|---|
| `PLUMBER_CORE_URL` | Default private Core URL used by supported Python behavior providers when routing through Core. A behavior-level `model.base_url` can override it. |
| `VAIIBU_PLUMBER_CORE_PATH` | Explicit path to an externally managed Core executable. |
| `PLUMBER_CORE_PATH` | Compatibility alias for the external Core executable path. |

When no binary path override is present, the Python package resolves the platform target and downloads the matching Core binary on first use. It verifies the archive against the release's `SHA256SUMS` manifest and caches the executable per user. Installing the Python wheel does not itself execute a network installer.

## 5. Production-mode validation

Set `PLUMBER_ENV=production` to activate additional startup checks. Current checks include:

- Unauthenticated admin mode is rejected.
- An upstream URL or at least one upstream route is required.
- If `shared_state_required` is enabled, Redis/Valkey must be configured.
- Signed tenant identity requires a public key, Redis/Valkey, and `shared_state_required=true`.
- If Cloud sync is enabled, the Cloud URL must use HTTPS and a node token must be set.
- If signed policies are required, a trusted public key must be configured.

These validations catch incomplete configurations. They do not certify a deployment or replace staging tests of ingress, network boundaries, secret injection, Redis availability, upstream behavior, key rotation, load, observability, and recovery.

## 6. Core CLI

The Python `plumber` command forwards arguments after `plumber core` to the Rust executable:

```bash
plumber core --config ./plumber.yaml
plumber core --listen 127.0.0.1:8080 --upstream https://api.example.com
plumber core --print-config
plumber core version
```

Core CLI flags currently include `--config`, `--listen`, `--upstream`, `--fail-open`, and `--print-config`. Explicit CLI flags override environment values and YAML. The Python launcher supplies the packaged default config when `--config` is omitted.

## 7. Security guidance

- Inject tokens, Redis URLs, Cloud credentials, and private keys from an approved secret manager.
- Do not put provider credentials inside route URLs or in source control.
- Keep Core private behind authenticated ingress or a service mesh.
- Keep the admin and metrics endpoints private.
- Use `rediss://` for Redis/Valkey across untrusted network boundaries.
- Keep tenant signing private keys at trusted ingress. Core receives only the public key.
- Keep policy publisher private keys outside Core data-plane deployments.
- Use the [policy signing guide](../plumber-rust/POLICY_SIGNING.md) for key generation, signing, and rotation.

Related: [Core API](CORE_API.md), [Core policies](CORE_POLICY.md), [deployment guide](../deploy/README.md).
