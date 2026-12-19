# Integration guide

Plumber Core is an HTTP governance proxy, not a replacement model SDK or agent framework. Put Core between an application and the HTTP API it already calls, then point the existing client's base URL at a private Core route. Your application can continue to use its provider SDK for authentication, request construction, and response parsing.

This guide covers OpenAI-compatible and Anthropic SDKs, Node.js, generic HTTP, HTTP-based MCP, and the Plumber Python behavior runtime.

## 1. Start Core with fixed upstream routes

Install Plumber:

```bash
python -m pip install vaiibu-plumber
plumber install-core
```

Create `plumber.yaml`:

```yaml
listen: "127.0.0.1:8080"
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
  - name: internal-mcp
    path_prefix: /mcp
    upstream_url: https://mcp.internal.example
    strip_prefix: false

rules:
  - name: tools.require-approval
    action: require-approval
    path_prefix: /mcp
    tool: payments.transfer

  - name: tools.validate-report-export
    action: allow
    path_prefix: /mcp
    tool: reports.export
    schema:
      type: object
      required: [format, report_id]
      properties:
        format:
          type: string
          enum: [csv, json]
        report_id:
          type: string
          minLength: 1
      additionalProperties: false
```

Start Core:

```bash
plumber core --config ./plumber.yaml
```

Check readiness:

```bash
curl -i http://127.0.0.1:8080/readyz
```

The longest matching path prefix wins, and prefixes match on path-segment boundaries. With `strip_prefix: true`, Core removes the configured prefix before forwarding. For example, `/openai/v1/chat/completions?stream=true` is sent upstream as `/v1/chat/completions?stream=true`. With `strip_prefix: false`, Core preserves the full incoming path.

Routes are fixed by operator configuration. Request headers, query parameters, and JSON bodies cannot choose the upstream origin. Rules match the original caller-facing path before any route prefix is stripped.

## 2. Python: OpenAI SDK

Install the official SDK:

```bash
python -m pip install openai
export OPENAI_API_KEY="..."
```

Point the SDK at Core:

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url="http://127.0.0.1:8080/openai/v1",
)

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "user", "content": "Summarize this incident report."}
    ],
)

print(response.choices[0].message.content)
```

The SDK adds its normal `/chat/completions` path below `/openai/v1`. Core strips `/openai` and forwards to the configured OpenAI origin. The provider key remains in the calling application and is forwarded as the standard authorization header. Core does not store the provider key.

### Streaming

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

Core forwards upstream response bodies incrementally, including SSE/chunked responses, subject to `max_body_bytes`.

## 3. Python: Anthropic SDK

Install the SDK:

```bash
python -m pip install anthropic
export ANTHROPIC_API_KEY="..."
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

The Anthropic SDK sends its normal `/v1/messages` path beneath `/anthropic`. Core strips the route prefix and forwards the request to the configured Anthropic origin.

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

No Plumber-specific Node package is required. The provider SDK continues to handle authentication, serialization, response parsing, and its own retry behavior. Only its base URL changes.

## 5. Generic HTTP client

Any HTTP client that supports a configurable URL can use Core:

```bash
curl --fail-with-body \
  http://127.0.0.1:8080/openai/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}]}'
```

For an internal API, define a route such as `/internal-api` with its fixed internal origin and point the existing REST client at `http://plumber.internal:8080/internal-api`.

## 6. HTTP-based MCP clients

Core can inspect JSON-RPC 2.0 MCP `tools/call` messages carried over HTTP. For a tool call, it reads `params.name` and `params.arguments`, applies matching tool/path rules to the arguments, and forwards the request when policy allows it.

Example HTTP JSON-RPC request:

```bash
curl --fail-with-body \
  http://127.0.0.1:8080/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 42,
    "method": "tools/call",
    "params": {
      "name": "reports.export",
      "arguments": {
        "format": "csv",
        "report_id": "monthly-revenue"
      }
    }
  }'
```

Configure the MCP client to use the Core URL for its HTTP transport, and configure the matching `/mcp` route to the actual MCP server. Preserve the MCP server's required transport path and protocol headers.

**Transport boundary:** this integration applies to HTTP-based MCP traffic. Core is not a stdio process wrapper and does not intercept a local stdio MCP connection. It also does not treat every JSON-RPC method as a tool call. Tool rules are applied only to JSON-RPC 2.0 requests with method `tools/call`; other traffic is proxied normally.

Test the exact MCP client/server transport pair in staging, especially when using streaming HTTP or server-sent events.

## 7. Existing Plumber Python behavior runtime

The built-in Gemini and Ollama behavior providers can route their upstream provider calls through Core. Set a default Core URL for the Python process:

```bash
export PLUMBER_CORE_URL="http://127.0.0.1:8080"
```

A behavior-level `model.base_url` overrides this default. For a routed multi-provider setup, configure the behavior's base URL to the relevant route prefix on Core and declare the matching route in `upstream_routes`.

The Python behavior runtime and Core proxy are separate integration paths:

- Use `run_behavior` when Plumber's Python runtime should execute a YAML behavior and validate its structured output.
- Use a provider's normal SDK with a Core base URL when an application already owns model orchestration and wants Core to govern the HTTP request.
- Use both when the system has a Python behavior layer and also needs to govern other HTTP or MCP traffic.

## 8. Request/response handling and error behavior

- Core buffers each incoming request body for deterministic policy evaluation, up to `max_body_bytes`. It is not a streaming-upload proxy.
- Core forwards upstream response bodies incrementally. SSE and chunked responses are not accumulated in full before forwarding.
- A known upstream `Content-Length` larger than the limit is rejected with HTTP 413. If an unknown-length response exceeds the limit after streaming has begun, Core terminates the stream.
- Core's upstream HTTP client currently uses a 30-second timeout. This is fixed in the current implementation and is not configurable through YAML or environment variables.
- Normal upstream response status and eligible headers are forwarded. Core-generated policy blocks, rate-limit errors, and infrastructure errors use the status/body shapes documented in the [Core API reference](CORE_API.md).
- With fail-open enabled, an upstream transport failure is returned as HTTP 200 with `{"error":"upstream_unavailable","fail_open":true}`. A client must inspect the body and must not treat every 2xx response as a completed upstream operation.

## 9. Production rollout checklist

1. Run Core in a private service network behind authenticated ingress or a service mesh.
2. Store provider credentials in your application secret manager. Do not place keys in upstream URLs or commit them to YAML.
3. Verify every route and SDK path in staging with known safe requests.
4. Test schema blocks, rate limits, malformed requests, MCP tool selectors, and approval decisions.
5. Set a realistic request/response size ceiling and account for the fixed 30-second upstream timeout.
6. Use Redis/Valkey and `PLUMBER_SHARED_STATE_REQUIRED=true` for shared limits, stateful counters, and fleet-wide approvals.
7. Export metadata-only operational records and metrics to your approved monitoring/audit systems.
8. Use application-level idempotency and reconciliation for side effects. Core does not automatically retry/replay an interrupted request.
9. Test the actual ingress, DNS, TLS, secret injection, Redis endpoint, and deployment platform before production promotion.

Further reading: [Core policies](CORE_POLICY.md), [Core API](CORE_API.md), [configuration](CONFIGURATION.md), and [production deployment](../deploy/README.md).
