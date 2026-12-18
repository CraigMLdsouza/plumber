# Integration recipes

Plumber Core is an HTTP governance proxy, not a replacement SDK. Put it between an application and the HTTP APIs it already calls, then change the provider client's base URL to the private Core endpoint. This works with any HTTP client that permits a custom base URL or endpoint. You do not need to rewrite the application's model orchestration.

## 1. Configure upstreams once

Example `plumber.yaml` for a service that uses OpenAI, Anthropic, and an internal tool API:

```yaml
listen: "0.0.0.0:8080"
upstream_url: ""
max_body_bytes: 8388608
fail_closed: true

upstream_routes:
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
    strip_prefix: true

rules:
  - name: block-unbounded-tool-payloads
    action: block
    path_prefix: /internal-tools
    schema:
      type: object
      required: [operation]
      properties:
        operation: { type: string, minLength: 1, maxLength: 80 }
      additionalProperties: false
```

The longest matching path prefix wins. Prefix matching respects path-segment boundaries, and query strings are preserved. With `strip_prefix: true`, Core removes the route prefix before forwarding; `/openai/v1/chat/completions?stream=true` becomes `/v1/chat/completions?stream=true` at the OpenAI origin. With `strip_prefix: false`, the full original path is retained.

Policy rules evaluate the caller-facing path **before** route prefix stripping. In the example, the policy sees `/internal-tools/...`, even though the internal service receives the stripped path.

Destinations are static operator configuration. Incoming headers, query parameters, and JSON fields cannot select a host. If no configured route matches and `upstream_url` is empty, Core returns `404 upstream_route_not_found`. Set `upstream_url` only when you intentionally want a fallback for unmatched paths.

For environment-driven deployments, set `PLUMBER_UPSTREAM_ROUTES` to a JSON array using the same field names. The Docker Compose, Helm, ECS, Cloud Run, and Azure Container Apps examples expose this setting.

## 2. Python: OpenAI SDK

Install the client separately from Plumber:

```bash
python -m pip install vaiibu-plumber openai
```

Configure the SDK to use the OpenAI route on Core:

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="http://127.0.0.1:8080/openai/v1",
)

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Summarize this incident report."}],
)

print(response.choices[0].message.content)
```

Streaming uses the same route:

```python
stream = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Explain the deployment plan."}],
    stream=True,
)

for event in stream:
    delta = event.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

The OpenAI SDK adds its normal `/chat/completions` path to the configured `/openai/v1` base URL. Core strips `/openai` and sends the request to the configured OpenAI origin. The API key remains in the application environment and is forwarded as the provider's normal authorization header; Core does not store it.

## 3. Python: Anthropic SDK

```bash
python -m pip install anthropic
```

```python
import os
from anthropic import Anthropic

client = Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="http://127.0.0.1:8080/anthropic",
)

message = client.messages.create(
    model="claude-3-5-haiku-latest",
    max_tokens=300,
    messages=[{"role": "user", "content": "Summarize this incident report."}],
)

print(message.content[0].text)
```

The client sends its standard `/v1/messages` API path below `/anthropic`; Core strips only the configured route prefix and forwards the original path and query.

## 4. Node.js / TypeScript: OpenAI SDK

```bash
npm install openai
```

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  baseURL: "http://127.0.0.1:8080/openai/v1",
});

const stream = await client.chat.completions.create({
  model: "gpt-4o-mini",
  messages: [{ role: "user", content: "Explain this production alert." }],
  stream: true,
});

for await (const event of stream) {
  const text = event.choices[0]?.delta?.content;
  if (text) process.stdout.write(text);
}
process.stdout.write("\n");
```

No Plumber-specific Node package is required. The official provider SDK continues to handle authentication, serialization, retries, and response parsing; only its base URL changes.

## 5. Any HTTP client: curl, internal services, and custom providers

A plain HTTP client can use the same route:

```bash
curl --fail-with-body \
  http://127.0.0.1:8080/openai/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}'
```

For an internal service, configure a static route such as `/internal-tools` and point your existing REST client at `http://plumber.internal:8080/internal-tools`. For a different model provider, use its origin as `upstream_url`, choose a route prefix, and set that provider SDK's base URL to the corresponding Core path. Keep vendor-specific paths and headers unchanged unless the provider's own SDK requires a different base-path convention.

The same approach works for HTTP-based MCP endpoints when the MCP client supports a configurable server URL. Use a dedicated route prefix and verify the particular server's transport requirements (for example, HTTP streaming) in staging before production.

## 6. Existing Plumber Python behavior runtime

For the built-in Gemini and Ollama behavior providers, set the Core service URL once:

```bash
PLUMBER_CORE_URL=http://plumber-core.internal:8080
```

A behavior may override that default with `model.base_url`. For a multi-upstream deployment, configure the behavior's base URL to the appropriate route prefix on Core, and declare that route in `upstream_routes`. See [the deployment guide](../deploy/README.md#6-python-application-integration).

## 7. Streaming, request limits, and failure behavior

Core forwards upstream response bodies as a stream. Server-sent events (SSE), chunked responses, and streaming model output are delivered incrementally instead of being accumulated in Core memory. Standard HTTP status and response headers are forwarded, excluding hop-by-hop headers.

`max_body_bytes` bounds both the fully buffered incoming request body and the total upstream response body. If an upstream response declares a `Content-Length` above the limit, Core returns `413 Payload Too Large` before forwarding the response. For unknown-length/chunked responses, Core terminates the response stream when the limit is crossed; the caller will observe an incomplete stream. Set a ceiling appropriate to the largest request and response your workflow legitimately handles, and test it with realistic payloads.

Incoming request bodies are still buffered for policy and schema evaluation, so Plumber does not currently act as a streaming-upload proxy. Keep Core on a private network behind your authenticated ingress or service mesh. The ingress should authenticate the caller, inject trusted tenant identity when enabled, and strip client-supplied Plumber identity headers before signing. Provider credentials should come from your normal application secret manager.

## 8. Production rollout checklist

1. Test the route table and each provider endpoint in a staging deployment.
2. Configure provider credentials in the calling application or approved secret manager; do not place them in route URLs or commit them to configuration files.
3. Put Core behind the company's private ingress, service mesh, or internal load balancer. Terminate TLS and authenticate callers there.
4. Configure shared Redis/Valkey when scaling replicas or requiring globally consistent rate limits, stateful caps, approvals, and signed-identity replay protection.
5. Start with non-destructive policy rules, inspect decisions and metrics, then enable blocking and human approval after testing.
6. Set realistic upstream timeouts, request/response size ceilings, provider quotas, and client retry/idempotency behavior. Do not automatically replay side-effecting requests after an interrupted Core connection.
7. Ship audit and operational telemetry to the company's approved durable logging/monitoring system; local JSONL files are node-local and are not a tamper-evident compliance ledger.
