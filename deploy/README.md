# Production deployment

Plumber uses a control-plane / data-plane model.

- Data plane: deploy plumber-core as a standalone Rust HTTP/MCP proxy inside your VPC or private application network. It handles request traffic and enforces its local policy snapshot. Configure Redis/Valkey for shared global rate limits and stateful rule counters across Core replicas.
- Control plane: optionally connect nodes outbound to Plumber Cloud using cloud_url, a per-node token, and optionally mTLS. Nodes poll policy bundles and send metadata-only heartbeats/telemetry; Cloud does not need inbound access to your private network.
- Application / SDK: Python and other clients call the Core URL. The Python behavior runtime routes Gemini and Ollama requests through Core when PLUMBER_CORE_URL is set. A behavior-level model.base_url overrides that default.

The official container image is ghcr.io/craigmldsouza/plumber-core. Use a release tag (not latest) in production and pin by digest for reproducible rollouts. The Python wheel and Rust container are separate artifacts and are versioned together on tagged releases.

## 1. Docker Compose

Requirements: Docker Engine with Compose v2.

~~~bash
cp deploy/docker/.env.example deploy/docker/.env
# Edit deploy/docker/.env: set PLUMBER_UPSTREAM_URL and strong secrets.
docker compose -f deploy/docker/compose.yaml up --build -d
docker compose -f deploy/docker/compose.yaml ps
curl http://127.0.0.1:8080/readyz
~~~

Compose starts a Redis 7 service with AOF persistence, waits for Redis readiness, and configures Core with shared state required. It binds the proxy to loopback by default, runs Core as a non-root user, drops Linux capabilities, enables a read-only root filesystem, and persists both Redis data and the JSONL audit file in named volumes. Put an authenticated reverse proxy or private load balancer in front before accepting remote traffic. The bundled Redis container is a local/demo baseline; for production HA, replace it with a managed Redis/Valkey service using TLS, backups and private networking.

Do not commit the real .env file. Prefer your platform secret store over environment files in production.

## 2. Kubernetes: EKS, GKE, AKS, private clusters

The Helm chart in deploy/kubernetes/helm is the recommended Kubernetes deployment. It creates a Deployment, ClusterIP Service, ConfigMap, and (by default) a persistent volume claim for the JSONL audit file. It uses non-root execution, a read-only root filesystem, dropped capabilities, resource requests/limits, and startup/liveness/readiness probes.

Create secrets outside Helm (for example with External Secrets Operator, Sealed Secrets, or your approved secret manager):

~~~bash
kubectl create secret generic plumber-core-admin --from-literal=token="$PLUMBER_ADMIN_TOKEN"
kubectl create secret generic plumber-core-cloud --from-literal=token="$PLUMBER_CLOUD_NODE_TOKEN"
helm upgrade --install plumber ./deploy/kubernetes/helm \
  --set config.upstreamUrl=https://generativelanguage.googleapis.com \
  --set config.cloudUrl=https://YOUR-PLUMBER-CLOUD \
  --set config.requireSignedPolicies=true \
  --set config.cloudPolicyPublicKey="$PLUMBER_CLOUD_POLICY_PUBLIC_KEY" \
  --set secrets.adminTokenSecret.name=plumber-core-admin \
  --set secrets.cloudNodeTokenSecret.name=plumber-core-cloud \
  --set sharedStateRequired=true \
  --set tenantIdentityRequired=true \
  --set config.tenantIdentityMaxSkewSeconds=60 \
  --set config.tenantIdentityPublicKey="$PLUMBER_TENANT_IDENTITY_PUBLIC_KEY"
~~~

For local-only operation, leave config.cloudUrl empty and omit the Cloud token secret. Use TLS at your ingress / Gateway API implementation. Keep the Service private unless you intend to expose the proxy.

**Replica safety:** global rate limits, stateful rule counters, pending approval metadata and approval decisions use shared Redis/Valkey when `PLUMBER_REDIS_URL` is configured. Set `PLUMBER_SHARED_STATE_REQUIRED=true` to refuse startup without it. Sliding-window enforcement uses an atomic Lua operation; reviewer decisions are also applied atomically and are polled by the Core replica holding the waiter. The admin approval list is shared across replicas. Approval records contain tenant/tool/rule metadata and an invocation hash only—no tool arguments or request bodies are stored. A Core restart terminates the in-flight HTTP request; Plumber never replays an approval-gated operation automatically. Keep Redis persistence enabled (AOF or the managed service's persistence/backup equivalent) if approval metadata and decisions must survive Redis restarts. Audit buffers/files remain node-local. The default rollout strategy remains Recreate; change it only after considering policy-version compatibility and request interruption during upgrades.

## 3. AWS ECS / Fargate

Use deploy/cloud/aws/ecs-task-definition.json as a task-definition starting point. Replace account, region, image version, upstream, and Secrets Manager ARNs. Create the ECS service in private subnets and attach an internal Application Load Balancer. Keep the task role least-privilege.

The sample enables a read-only root filesystem, container health checks, awslogs, and Secrets Manager injection. When Cloud sync is enabled, provide HTTPS PLUMBER_CLOUD_URL and a node-specific PLUMBER_CLOUD_NODE_TOKEN. Add `PLUMBER_REDIS_URL` to the task definition's Secrets Manager injection and set `PLUMBER_SHARED_STATE_REQUIRED=true` for shared counters. For signed tenant identity, set `PLUMBER_TENANT_IDENTITY_REQUIRED=true` and configure `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY` as a non-secret 64-character hex environment value. Keep the matching private signing key in the trusted ingress secret manager. Redis-backed approval coordination permits multiple Core tasks when every task uses the same Redis backend. A task restart still interrupts its in-flight approval-gated request; do not automatically retry that invocation.

## 4. Google Cloud Run

Apply deploy/cloud/gcp/cloud-run.yaml after replacing image version, upstream URL, and Secret Manager secret names. Use internal ingress and configure VPC access to reach the upstream. The sample keeps one warm instance and enables instance-based CPU allocation because the optional Cloud sync agent runs in the background. Cloud Run supports startup, liveness, and readiness probes; Plumber exposes /readyz and /livez for them.

~~~bash
gcloud run services replace deploy/cloud/gcp/cloud-run.yaml --region YOUR_REGION
~~~

Cloud Run's local filesystem is ephemeral. Leave the file audit path unset and send metadata telemetry to Plumber Cloud, or integrate an external audit sink. Use a managed standalone Redis/Valkey endpoint (cluster-mode disabled or a compatible primary endpoint) and set `PLUMBER_REDIS_URL` from Secret Manager to share rate limits, stateful counters and tenant assertion replay protection. Set `PLUMBER_SHARED_STATE_REQUIRED=true` in the container. If enabling signed tenant identity, also set `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY` in the service configuration and set `PLUMBER_TENANT_IDENTITY_REQUIRED=true`. Redis-backed approval metadata and decisions are shared across instances. A Cloud Run instance restart still interrupts its in-flight approval-gated request; clients must reconcile its outcome rather than automatically replay a potentially side-effecting operation.

## 5. Azure Container Apps

Use deploy/cloud/azure/container-app.yaml as a revision template. Create the Container Apps environment and app, add plumber-admin-token and plumber-cloud-node-token as app secrets (prefer Key Vault references with managed identity), configure the tenant public key as a normal environment value when strict tenant identity is enabled, then apply the YAML with your image tag and upstream values:

~~~bash
az containerapp secret set -n plumber-core -g YOUR_RESOURCE_GROUP \
  --secrets plumber-admin-token="$PLUMBER_ADMIN_TOKEN" plumber-cloud-node-token="$PLUMBER_CLOUD_NODE_TOKEN" plumber-redis-url="$PLUMBER_REDIS_URL"
az containerapp update -n plumber-core -g YOUR_RESOURCE_GROUP \
  --yaml deploy/cloud/azure/container-app.yaml
~~~

Keep ingress internal and route through your approved internal gateway. The template defines startup, liveness, and readiness probes and pins min/max replicas to 1 by default. Supply a managed standalone Redis/Valkey URL through the `plumber-redis-url` secret and set `PLUMBER_SHARED_STATE_REQUIRED=true` to share counters, approval decisions and tenant nonce replay protection across nodes. When signed identity is enabled, set `PLUMBER_TENANT_IDENTITY_REQUIRED=true` and configure `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY` as a non-secret app environment value; keep the matching private key in the ingress secret manager. Redis-backed approval metadata and decisions are shared across replicas. A Container Apps restart still interrupts in-flight approval-gated requests; clients must reconcile the outcome rather than automatically replay a potentially side-effecting operation. Use an external audit/log sink or Plumber Cloud telemetry; do not rely on ephemeral container storage.

## 6. Python application integration

Install the SDK in the application container independently:

~~~bash
pip install vaiibu-plumber
~~~

Set the Core service URL in the Python application:

~~~bash
PLUMBER_CORE_URL=http://plumber-plumber-core:8080
~~~

The Python runtime passes this base URL to Gemini and Ollama provider clients. A behavior can override it with model.base_url. For a multi-provider application, set each provider client's base URL to the corresponding path prefix on one Core service (for example, `/openai` or `/anthropic`) and configure `upstream_routes` to map those prefixes to their fixed provider origins.

For non-Python clients, point the provider base URL or MCP server URL at the Core Service. Core preserves the request path and query unless the selected route explicitly strips its prefix.

## 6a. Multiple upstreams from one Core service

A Core process can route different request path prefixes to independently configured HTTP(S) origins. This avoids running one proxy per model provider or internal service while keeping destinations allow-listed in operator-owned configuration. No request header, query parameter, or body field can set the destination host.

For Helm, put the route list in your values file:

~~~yaml
config:
  upstreamUrl: ""
  upstreamRoutes:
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
~~~

For Compose, ECS, Cloud Run, or Azure, inject `PLUMBER_UPSTREAM_ROUTES` as a JSON array:

~~~bash
PLUMBER_UPSTREAM_URL=
PLUMBER_UPSTREAM_ROUTES='[{"name":"openai","path_prefix":"/openai","upstream_url":"https://api.openai.com","strip_prefix":true},{"name":"anthropic","path_prefix":"/anthropic","upstream_url":"https://api.anthropic.com","strip_prefix":true}]'
~~~

A request to `/openai/v1/chat/completions?stream=true` is sent to the OpenAI origin as `/v1/chat/completions?stream=true`. The most specific matching prefix wins; prefixes match complete path segments. `strip_prefix: false` preserves the incoming path. If `upstreamUrl` / `PLUMBER_UPSTREAM_URL` is also set, it is the fallback for unmatched paths. Without a fallback, an unmatched path returns 404. Policy rules still evaluate the original path.

Use only explicit, trusted HTTP(S) destinations. Keep the Core endpoint private behind an authenticated ingress; forward provider credentials only from your application's trusted secret store. Do not expose Core as a public open proxy.

When `audit_path` is configured, Core fails startup if that path cannot be opened. Runtime write errors are logged. Local JSONL records remain node-local and are not a tamper-evident ledger; send them to an approved external audit/logging system with retention and access controls when required.

See [Integration recipes](../docs/INTEGRATIONS.md) for working Python OpenAI/Anthropic and Node.js client base-URL examples, generic HTTP usage, and streaming response behavior.

## 7. Production checklist

- Terminate external TLS at an approved ingress/load balancer; keep Core on a private network.
- For signed tenant identity, set `PLUMBER_TENANT_IDENTITY_REQUIRED=true`, configure the pinned 32-byte Ed25519 public key as 64 hex characters in `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY`, and keep the matching private key only at the trusted ingress. The ingress must strip client-supplied Plumber identity headers before signing. In this mode Core ignores legacy `X-Tenant-ID` and `?tenant=` values and rejects unsigned, expired and replayed assertions.
- When signed tenant identity is disabled, treat `X-Tenant-ID` and `?tenant=` as untrusted hints only. The trusted ingress must overwrite them from its authenticated identity.
- Set PLUMBER_ENV=production. Core refuses to start without PLUMBER_UPSTREAM_URL or PLUMBER_UPSTREAM_ROUTES, rejects unauthenticated admin mode, and requires HTTPS plus a node token when Cloud sync is configured.
- Use PLUMBER_ADMIN_TOKEN from a secret manager.
- When Cloud sync is enabled in production, use HTTPS and a node token. mTLS is available through certificate/key/CA file settings.
- Enable `PLUMBER_REQUIRE_SIGNED_POLICIES=true` after the policy publisher is signing with Ed25519, and pin the publisher's 32-byte public key in `PLUMBER_CLOUD_POLICY_PUBLIC_KEY`. Keep the private signing key in a dedicated secret manager or signing service; never on Core nodes.
- Set resource requests/limits and configure startup, liveness, and readiness probes.
- Keep audit files on durable storage or send metadata-only telemetry to an approved destination. Define retention and rotation.
- Pin images by release version and preferably OCI digest; promote the same image between environments.
- Configure Redis/Valkey for shared global rate limits and stateful rule caps, and set `PLUMBER_SHARED_STATE_REQUIRED=true` so Core refuses an accidental in-memory fallback.
- Configure shared Redis/Valkey with `PLUMBER_SHARED_STATE_REQUIRED=true` before scaling Core replicas; global limits, stateful caps, approvals and signed-identity nonce replay checks share that backend. In-flight requests still terminate on a Core restart and are never replayed automatically.
- Load-test with real upstream latency, model payload sizes, provider timeouts, and expected concurrency.

## 9. Authenticated policy bundles

Core verifies Plumber policy bundles with Ed25519. The repository now includes the offline **plumber-policy** publisher utility, which can generate publisher keys, sign YAML/JSON policy definitions, and verify the emitted bundle before it is uploaded to your Cloud policy endpoint.

### Generate a publisher key

Build the CLI from the repository:

~~~bash
cargo build --manifest-path plumber-rust/Cargo.toml --release --bin plumber-policy
~~~

Generate a new key pair in a controlled release environment:

~~~bash
./plumber-rust/target/release/plumber-policy keygen \
  --key-id publisher-2026-12 \
  --private-key /secure/plumber/policy-2026-12.pk8 \
  --public-keys ./policy-public-keys.json
~~~

The private key is PKCS#8 Ed25519 material. On Unix, the CLI creates the file with mode 0600; it refuses to overwrite existing key paths and checks that group/other permissions are not granted when loading a key. Keep the private key in a KMS/HSM-backed signing workflow or a tightly controlled secret store for production. Never commit it, put it in a Core container, or distribute it to Core nodes. The generated JSON file contains only public key material.

### Sign and verify a policy

The input can be YAML or JSON. The output is Core-compatible JSON:

~~~bash
./plumber-rust/target/release/plumber-policy sign \
  --input policy.yaml \
  --output policy.signed.json \
  --key-id publisher-2026-12 \
  --private-key /secure/plumber/policy-2026-12.pk8

./plumber-rust/target/release/plumber-policy verify \
  --input policy.signed.json \
  --public-keys ./policy-public-keys.json
~~~

A signed bundle includes key_id and a signature in the form ed25519:<128 hex characters>. V2 signs a domain-separated message containing the key ID, policy version and canonical rules JSON; the key ID is therefore cryptographically bound to the signature. Core validates the rules and verifies the signature before replacing its live policy snapshot.

### Configure Core with a trusted keyring

For a single key, the existing PLUMBER_CLOUD_POLICY_PUBLIC_KEY setting remains supported for V1 compatibility. For managed V2 publisher keys, configure an overlapping keyring instead:

~~~yaml
cloud_policy_public_keys:
  publisher-2026-12: "64_HEX_CHARACTERS_FOR_OLD_PUBLIC_KEY"
  publisher-2027-01: "64_HEX_CHARACTERS_FOR_NEW_PUBLIC_KEY"
require_signed_policies: true
~~~

Or inject the JSON object through PLUMBER_CLOUD_POLICY_PUBLIC_KEYS:

~~~bash
PLUMBER_CLOUD_POLICY_PUBLIC_KEYS='{"publisher-2026-12":"OLD_64_HEX_PUBLIC_KEY","publisher-2027-01":"NEW_64_HEX_PUBLIC_KEY"}'
PLUMBER_REQUIRE_SIGNED_POLICIES=true
~~~

Each value must be a 32-byte Ed25519 public key encoded as 64 hexadecimal characters. Key IDs are 1–64 ASCII letters, digits, dots, underscores or hyphens. A configured keyring requires a matching key_id and a valid Ed25519 signature even when the global strict flag is false. The old single-key setting continues to verify V1 bundles that do not contain a key ID.

### Safe rotation and revocation

1. Generate a new key with a new key ID in the signing environment.
2. Add the new public key to the Core keyring everywhere, keeping the old public key present. Deploy the overlapping keyring before signing with the new key.
3. Start signing policy bundles with the new key ID and verify each artifact before publishing it.
4. After the fleet has accepted the new-key policy and no older signed bundle is required, remove the old key ID from the Core keyring. Removing an ID revokes that publisher key for subsequent bundle verification.

The Core keyring accepts multiple active keys, so old and new bundles can coexist during a controlled rollout. Keep the private keys separate and rotate/revoke them independently. This release does not yet provide an online KMS/HSM adapter, managed publisher API, transparency log, monotonic policy-version/anti-rollback enforcement, or an automated key-distribution control plane.

**Publisher integration boundary:** this repository ships the signing utility and Core verification/keyring support. It does not contain the hosted Plumber Cloud policy API implementation. The Cloud service must invoke the same signing contract (or this CLI in its release pipeline) before returning a bundle from /api/v1/policy-bundle. Until that backend integration and its secret-management controls are deployed, do not claim that the hosted Cloud publisher is signing automatically. Keep PLUMBER_REQUIRE_SIGNED_POLICIES disabled on a live Cloud-connected fleet until the Cloud endpoint emits these V2 bundles and the corresponding public keyring is installed.

For backwards compatibility, a legacy SHA-256 digest is still accepted only when no publisher key or strict/keyring enforcement is configured. It detects accidental changes but does **not** authenticate the publisher.

## 10. Signed tenant identity and replay protection

Core can optionally require a short-lived Ed25519 tenant assertion from a trusted ingress. Enable it with `PLUMBER_TENANT_IDENTITY_REQUIRED=true` and pin the ingress signing public key using `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY` (32 raw bytes encoded as 64 hex characters). The corresponding 32-byte private key stays exclusively at the ingress signer; Core never receives it. In production this mode requires Redis and `PLUMBER_SHARED_STATE_REQUIRED=true`; the shared nonce registry prevents the same signed assertion being accepted by different replicas.

The ingress must authenticate the original caller first, remove any caller-supplied `X-Plumber-Tenant-*` headers, choose the tenant from its verified identity, generate a fresh cryptographically random nonce, and sign the assertion with Ed25519. The private key stays only at ingress; Core holds the public key. Keep Core behind private ingress/network policy.

Required headers:

- `X-Plumber-Tenant-Id`: tenant ID, 1–128 ASCII characters from letters, digits, dot, underscore, colon or hyphen.
- `X-Plumber-Tenant-Timestamp`: Unix timestamp in seconds.
- `X-Plumber-Tenant-Nonce`: fresh base64url/URL-safe nonce, 16–128 characters using letters, digits, underscore or hyphen.
- `X-Plumber-Tenant-Signature`: lowercase or uppercase hex Ed25519 signature (64 bytes / 128 hex characters).

The exact signed byte sequence is:

1. UTF-8 bytes `plumber-tenant-identity:v1` followed by a NUL byte.
2. Tenant byte length as unsigned 64-bit big-endian, then tenant UTF-8 bytes.
3. Timestamp as signed 64-bit big-endian, then nonce byte length as unsigned 64-bit big-endian and nonce UTF-8 bytes.

Example signing helper for a trusted Python ingress (private key material must come from the ingress secret manager or signing service):

~~~python
import secrets
import time
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

def plumber_tenant_headers(tenant_id: str, private_key_hex: str) -> dict[str, str]:
    private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_key_hex))
    tenant = tenant_id.encode("utf-8")
    timestamp = int(time.time())
    nonce = secrets.token_urlsafe(24).rstrip("=")
    nonce_bytes = nonce.encode("ascii")

    message = (
        b"plumber-tenant-identity:v1\0"
        + len(tenant).to_bytes(8, "big")
        + tenant
        + timestamp.to_bytes(8, "big", signed=True)
        + len(nonce_bytes).to_bytes(8, "big")
        + nonce_bytes
    )
    signature = private_key.sign(message).hex()
    return {
        "X-Plumber-Tenant-Id": tenant_id,
        "X-Plumber-Tenant-Timestamp": str(timestamp),
        "X-Plumber-Tenant-Nonce": nonce,
        "X-Plumber-Tenant-Signature": signature,
    }
~~~

Set the public key on Core as `PLUMBER_TENANT_IDENTITY_PUBLIC_KEY`. Never distribute the private signing key to Core nodes or clients. The example uses a raw Ed25519 private seed for clarity; production ingress should prefer a KMS/HSM-backed signing operation where available.

The timestamp must be within `PLUMBER_TENANT_IDENTITY_MAX_SKEW_SECONDS` (default 60, maximum 600). Core reserves each tenant/nonce pair using Redis `SET NX PX`, retaining it for the full possible acceptance window plus a small margin. A duplicate assertion returns `401 tenant_identity_invalid`; if the replay-protection store is unavailable, Core returns `503 tenant_identity_backend_unavailable` and does not forward the request.

When signed mode is enabled, legacy `X-Tenant-ID` and `?tenant=` are ignored and the legacy query parameter is removed before forwarding. Core emits the verified tenant upstream as `X-Plumber-Authenticated-Tenant`; inbound tenant identity headers are stripped. When signed mode is disabled, legacy behavior remains for compatibility and should only be used behind a trusted ingress that overwrites tenant hints.

This first version pins a single public key and does not yet support key IDs or overlapping key rotation. Rotate by coordinating ingress signers and Core public-key configuration; do not activate a new private key until all receiving Core nodes trust its matching public key.

## 11. Shared human approvals

When `PLUMBER_REDIS_URL` is configured, approval metadata and decisions are shared across Core replicas. `GET /admin/approvals` lists pending approvals from the fleet; `POST /admin/approvals/{id}` can approve or deny a request even when its waiter is on a different Core node.

Only metadata is stored: approval ID, tenant, tool, rule, an invocation SHA-256 fingerprint and timestamps. The underlying tool arguments, prompt and request body are never written to Redis by the approval registry. Each record/status key has the configured approval TTL, and the shared sorted-set index is pruned.

This is durable coordination, not request replay. If the Core process handling a request restarts, its HTTP connection and invocation are lost. A later approval decision will not re-run the original tool call. Clients should treat interrupted requests as indeterminate and reconcile side effects using their own idempotency keys before retrying. Configure Redis AOF or managed-service persistence/backup to retain approval records through Redis restarts.

## 12. Prometheus metrics

Core exposes Prometheus text exposition at `GET /metrics` on the same listener as the proxy. The initial metrics are deliberately low-cardinality:

- `plumber_http_requests_total`
- `plumber_http_active_requests`
- `plumber_http_responses_total{status_class="2xx|3xx|4xx|5xx|other"}`
- `plumber_http_request_duration_milliseconds` histogram

No tenant IDs, request paths, model names, MCP tool names, prompts or payload fields are emitted as labels. Scrape this endpoint from a private network only; do not expose it on a public ingress.

Example Prometheus scrape configuration:

~~~yaml
scrape_configs:
  - job_name: plumber-core
    metrics_path: /metrics
    static_configs:
      - targets: ["plumber-core:8080"]
~~~

The first exporter establishes the scrape surface and basic request signals. Upstream-specific latency/error metrics, policy-decision counters, Redis health counters, OpenTelemetry tracing and dashboards/alerts remain follow-up work.

## 13. Configuration environment variables

Environment variables override YAML settings:

| Variable | Purpose |
|---|---|
| PLUMBER_ENV | Set production to enforce safety checks |
| PLUMBER_LISTEN | Bind address; use 0.0.0.0:8080 in containers |
| PLUMBER_UPSTREAM_URL | Upstream base URL for this Core node |
| PLUMBER_FAIL_CLOSED | Boolean global enforcement default |
| PLUMBER_RATE_LIMIT_PER_MINUTE | Per-tenant rate cap; shared across replicas with Redis, otherwise process-local; 0 disables |
| PLUMBER_MAX_BODY_BYTES | Request/response body size cap |
| PLUMBER_NODE_ID | Unique node identity; otherwise hostname fallback |
| PLUMBER_AUDIT_PATH | Local JSONL audit path; empty disables file output |
| PLUMBER_REDIS_URL | Optional Redis/Valkey connection URL; use `rediss://` in production |
| PLUMBER_SHARED_STATE_REQUIRED | Refuse startup without Redis/Valkey when `true` |
| PLUMBER_TENANT_IDENTITY_REQUIRED | Require signed Ed25519 tenant assertions; no legacy tenant fallback |
| PLUMBER_TENANT_IDENTITY_PUBLIC_KEY | 32-byte Ed25519 public key as 64 hex characters; keep the matching private key only at trusted ingress |
| PLUMBER_TENANT_IDENTITY_MAX_SKEW_SECONDS | Allowed timestamp skew (1–600 seconds; default 60) |
| PLUMBER_CLOUD_URL | Optional Plumber Cloud base URL |
| PLUMBER_CLOUD_POLL_SECONDS | Policy / telemetry polling interval |
| PLUMBER_CLOUD_NODE_TOKEN | Per-node Cloud token |
| PLUMBER_CLOUD_POLICY_PUBLIC_KEY | Legacy V1 pinned Ed25519 public key as 64 hex characters |
| PLUMBER_CLOUD_POLICY_PUBLIC_KEYS | JSON object mapping V2 publisher key IDs to 32-byte public-key hex values; supports overlapping key rotation |
| PLUMBER_REQUIRE_SIGNED_POLICIES | Reject unsigned/legacy bundles unless an Ed25519 signature verifies against a trusted key |
| PLUMBER_CLOUD_CLIENT_CERT_PEM / PLUMBER_CLOUD_CLIENT_KEY_PEM | mTLS client certificate / key file paths |
| PLUMBER_CLOUD_CA_PEM | Additional Cloud CA certificate path |
| PLUMBER_HITL_TTL_SECONDS | Human-approval timeout |
| PLUMBER_ADMIN_TOKEN | Admin API bearer token |
| PLUMBER_ADMIN_ALLOW_UNAUTHENTICATED | Development-only; forbidden in production |
| PLUMBER_HITL_WEBHOOK_URL | Metadata-only approval webhook |

The Core configuration remains YAML-first for complex rules. Redis uses a small connection pool per Core process and the standalone Redis/Valkey RESP2 endpoint; Redis Cluster redirection/Sentinel discovery and private custom CA roots are not supported by this first adapter. Use a managed primary/cluster-mode-disabled endpoint with a publicly trusted TLS certificate. Invalid booleans/numbers fail startup rather than being silently ignored.

## Architecture references

This architecture follows established control-plane/data-plane separation and Kubernetes-native declarative configuration used by Envoy Gateway and Kong AI Gateway. The data plane remains in the customer network; control-plane connectivity is outbound and can carry configuration and operational metadata without placing customer request payloads in the management plane.

- https://developer.konghq.com/ai-gateway/architecture/
- https://gateway.envoyproxy.io/docs/concepts/
- https://docs.litellm.ai/docs/proxy/prod
- https://docs.docker.com/build/building/best-practices/
- https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_definition_parameters.html
- https://cloud.google.com/run/docs/configuring/healthchecks
- https://learn.microsoft.com/azure/container-apps/health-probes
