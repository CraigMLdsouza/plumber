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
  --set secrets.cloudNodeTokenSecret.name=plumber-core-cloud
~~~

For local-only operation, leave config.cloudUrl empty and omit the Cloud token secret. Use TLS at your ingress / Gateway API implementation. Keep the Service private unless you intend to expose the proxy.

**Replica safety:** global rate limits, stateful rule counters, pending approval metadata and approval decisions use shared Redis/Valkey when `PLUMBER_REDIS_URL` is configured. Set `PLUMBER_SHARED_STATE_REQUIRED=true` to refuse startup without it. Sliding-window enforcement uses an atomic Lua operation; reviewer decisions are also applied atomically and are polled by the Core replica holding the waiter. The admin approval list is shared across replicas. Approval records contain tenant/tool/rule metadata and an invocation hash only—no tool arguments or request bodies are stored. A Core restart terminates the in-flight HTTP request; Plumber never replays an approval-gated operation automatically. Keep Redis persistence enabled (AOF or the managed service's persistence/backup equivalent) if approval metadata and decisions must survive Redis restarts. Audit buffers/files remain node-local. The default rollout strategy remains Recreate; change it only after considering policy-version compatibility and request interruption during upgrades.

## 3. AWS ECS / Fargate

Use deploy/cloud/aws/ecs-task-definition.json as a task-definition starting point. Replace account, region, image version, upstream, and Secrets Manager ARNs. Create the ECS service in private subnets and attach an internal Application Load Balancer. Keep the task role least-privilege.

The sample enables a read-only root filesystem, container health checks, awslogs, and Secrets Manager injection. When Cloud sync is enabled, provide HTTPS PLUMBER_CLOUD_URL and a node-specific PLUMBER_CLOUD_NODE_TOKEN. Add `PLUMBER_REDIS_URL` to the task definition's Secrets Manager injection and set `PLUMBER_SHARED_STATE_REQUIRED=true` for shared counters. Redis-backed approval coordination permits multiple Core tasks when every task uses the same Redis backend. A task restart still interrupts its in-flight approval-gated request; do not automatically retry that invocation.

## 4. Google Cloud Run

Apply deploy/cloud/gcp/cloud-run.yaml after replacing image version, upstream URL, and Secret Manager secret names. Use internal ingress and configure VPC access to reach the upstream. The sample keeps one warm instance and enables instance-based CPU allocation because the optional Cloud sync agent runs in the background. Cloud Run supports startup, liveness, and readiness probes; Plumber exposes /readyz and /livez for them.

~~~bash
gcloud run services replace deploy/cloud/gcp/cloud-run.yaml --region YOUR_REGION
~~~

Cloud Run's local filesystem is ephemeral. Leave the file audit path unset and send metadata telemetry to Plumber Cloud, or integrate an external audit sink. Use a managed standalone Redis/Valkey endpoint (cluster-mode disabled or a compatible primary endpoint) and set `PLUMBER_REDIS_URL` from Secret Manager to share rate limits and stateful counters. Set `PLUMBER_SHARED_STATE_REQUIRED=true` in the container. Keep max instances at 1 while human-approval rules are enabled; approval persistence is not distributed yet.

## 5. Azure Container Apps

Use deploy/cloud/azure/container-app.yaml as a revision template. Create the Container Apps environment and app, add plumber-admin-token and plumber-cloud-node-token as app secrets (prefer Key Vault references with managed identity), then apply the YAML with your image tag and upstream values:

~~~bash
az containerapp secret set -n plumber-core -g YOUR_RESOURCE_GROUP \
  --secrets plumber-admin-token="$PLUMBER_ADMIN_TOKEN" plumber-cloud-node-token="$PLUMBER_CLOUD_NODE_TOKEN" plumber-redis-url="$PLUMBER_REDIS_URL"
az containerapp update -n plumber-core -g YOUR_RESOURCE_GROUP \
  --yaml deploy/cloud/azure/container-app.yaml
~~~

Keep ingress internal and route through your approved internal gateway. The template defines startup, liveness, and readiness probes and pins min/max replicas to 1 by default. Supply a managed standalone Redis/Valkey URL through the `plumber-redis-url` secret and set `PLUMBER_SHARED_STATE_REQUIRED=true` to share counters across nodes. Keep one replica while human-approval rules are enabled because approval state is still process-local. Use an external audit/log sink or Plumber Cloud telemetry; do not rely on ephemeral container storage.

## 6. Python application integration

Install the SDK in the application container independently:

~~~bash
pip install vaiibu-plumber
~~~

Set the Core service URL in the Python application:

~~~bash
PLUMBER_CORE_URL=http://plumber-plumber-core:8080
~~~

The Python runtime passes this base URL to Gemini and Ollama provider clients. A behavior can override it with model.base_url. Configure each Core node's upstream URL to the provider origin it serves (Gemini API origin for Gemini, Ollama origin for Ollama). Each Core process currently has one configured upstream_url, so use provider-specific Core services when an app calls multiple provider origins.

For non-Python clients, point the provider base URL or MCP server URL at the Core Service. Core preserves request path and query and forwards to its configured upstream.

## 7. Production checklist

- Terminate external TLS at an approved ingress/load balancer; keep Core on a private network.
- Overwrite caller-supplied tenant identity at a trusted authentication boundary. X-Tenant-ID and tenant= are not authentication.
- Set PLUMBER_ENV=production. Core refuses to start without PLUMBER_UPSTREAM_URL, rejects unauthenticated admin mode, and requires HTTPS plus a node token when Cloud sync is configured.
- Use PLUMBER_ADMIN_TOKEN from a secret manager.
- When Cloud sync is enabled in production, use HTTPS and a node token. mTLS is available through certificate/key/CA file settings.
- Enable `PLUMBER_REQUIRE_SIGNED_POLICIES=true` after the policy publisher is signing with Ed25519, and pin the publisher's 32-byte public key in `PLUMBER_CLOUD_POLICY_PUBLIC_KEY`. Keep the private signing key in a dedicated secret manager or signing service; never on Core nodes.
- Set resource requests/limits and configure startup, liveness, and readiness probes.
- Keep audit files on durable storage or send metadata-only telemetry to an approved destination. Define retention and rotation.
- Pin images by release version and preferably OCI digest; promote the same image between environments.
- Configure Redis/Valkey for shared global rate limits and stateful rule caps, and set `PLUMBER_SHARED_STATE_REQUIRED=true` so Core refuses an accidental in-memory fallback.
- Keep one replica when `require-approval` rules are enabled; pending approval records are still process-local.
- Load-test with real upstream latency, model payload sizes, provider timeouts, and expected concurrency.

## 9. Authenticated policy bundles

Core can verify Plumber Cloud policy bundles using Ed25519 and a public key pinned in local configuration. This is a publisher-authentication check; TLS protects transport, while the signature allows a node to reject a bundle even if it arrives through an otherwise trusted connection.

1. Configure the publisher to sign the canonical policy payload using an Ed25519 private key.
2. Distribute only the 32-byte public key (64 hexadecimal characters) to Core nodes.
3. Set `PLUMBER_CLOUD_POLICY_PUBLIC_KEY` to that hex key and `PLUMBER_REQUIRE_SIGNED_POLICIES=true`.
4. Keep the private key in the publisher's KMS/HSM/secret manager. Never put it in a data-plane deployment or Docker image.

**Publisher integration status:** Core-side Ed25519 verification is implemented, but the Plumber Cloud publisher's signing/key-management workflow is still a roadmap item. Keep strict mode disabled until the actual publisher emits the Ed25519 signature format below and you have installed its matching public key on every node.

The bundle's `signature` field uses this format:

~~~json
{
  "version": "policy-v7",
  "rules": [],
  "signature": "ed25519:<128 hex characters>"
}
~~~

The signed message is domain-separated with `plumber-policy-bundle:v1\0`, followed by the version and canonical rules JSON, each preceded by an unsigned 64-bit big-endian byte length. Canonical rules JSON uses lexicographically sorted object keys and compact UTF-8 JSON. Core verifies the signature before replacing its live rule snapshot.

For rollout compatibility, strict verification is opt-in in this release. With strict mode disabled and no pinned public key, a legacy SHA-256 bundle digest is still accepted as an integrity check only; it does **not** authenticate the publisher. When a pinned public key is configured, a valid Ed25519 signature is required for every bundle. When strict mode is enabled, unsigned or legacy-digest-only bundles are rejected.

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
| PLUMBER_CLOUD_URL | Optional Plumber Cloud base URL |
| PLUMBER_CLOUD_POLL_SECONDS | Policy / telemetry polling interval |
| PLUMBER_CLOUD_NODE_TOKEN | Per-node Cloud token |
| PLUMBER_CLOUD_POLICY_PUBLIC_KEY | Pinned Ed25519 public key as 64 hex characters |
| PLUMBER_REQUIRE_SIGNED_POLICIES | Reject unsigned/legacy bundles unless pinned Ed25519 verification succeeds |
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
