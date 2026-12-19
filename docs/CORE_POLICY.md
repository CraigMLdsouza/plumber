# Plumber Core policy authoring

Plumber Core evaluates operator-defined rules at an HTTP boundary. It can validate JSON request bodies and MCP JSON-RPC `tools/call` arguments, apply per-tenant request caps, pause a matched invocation for human approval, and write metadata-only audit events.

This page describes the current rule engine. It is not a general policy language: selectors and constraints are intentionally bounded and explicit.

## 1. Small working configuration

Create `plumber.yaml`:

```yaml
listen: "127.0.0.1:8080"
upstream_url: "https://api.example.internal"
fail_closed: true
rate_limit_per_minute: 120
max_body_bytes: 1048576
audit_path: "./var/plumber-audit.jsonl"

rules:
  # Validate HTTP JSON bodies for this path family.
  - name: invoices.validate-create
    enabled: true
    action: allow
    path_prefix: /internal/invoices
    schema:
      type: object
      required: [invoice_id, amount, currency]
      properties:
        invoice_id:
          type: string
          minLength: 1
          maxLength: 80
        amount:
          type: number
          minimum: 0
          maximum: 1000000
        currency:
          type: string
          enum: [INR, USD, AUD]
      additionalProperties: false

  # Place every call to the named MCP tool behind human approval.
  - name: payments.approval-required
    enabled: true
    action: require-approval
    path_prefix: /mcp
    tool: payments.transfer

  # Per-tenant cap for the named MCP tool over a one-hour window.
  - name: reports.hourly-cap
    enabled: true
    action: block
    path_prefix: /mcp
    tool: reports.export
    max_requests: 20
    window_seconds: 3600
```

Run Core:

```bash
plumber core --config ./plumber.yaml
```

The example is a starting point. Replace paths, tool names, limits, and schemas with rules approved by the system owner. Do not copy sample payment or invoice limits into production without domain review.

## 2. How rule matching works

A rule may specify:

- `path_prefix`: an absolute request-path prefix matched on complete path segments. `/api` matches `/api` and `/api/v1`, but not `/apix`.
- `tool`: an MCP tool name. Use `"*"` to match any parsed MCP tool call. The rule matches only when the request body is a JSON-RPC 2.0 `tools/call` request and the tool selector matches.
- Both selectors together: the path and tool must both match.
- Neither selector: the rule can match any proxied request.

For MCP calls, Core reads `params.name` and validates `params.arguments`. If `arguments` is missing, it is treated as an empty object. Other MCP JSON-RPC methods are proxied, but are not treated as tool calls for tool-specific rules. Plain HTTP requests are governed as HTTP requests.

Core does not currently select rules based on arbitrary HTTP methods, headers, user-agent strings, model names, or JSON fields. Use path prefixes and parsed MCP tool names for selection.

## 3. Actions and fail-open/fail-closed behavior

### `allow`

This is the default action. It means the rule is an allow/validation rule, not a deny rule.

- If all configured constraints pass, the request continues.
- If a schema or stateful-cap constraint fails and effective `fail_closed` is true, Core returns a policy-block response.
- If a constraint fails and effective `fail_closed` is false, Core records a `flag` outcome and forwards the request.

The effective setting is the rule's `fail_closed` value when present, otherwise the global `fail_closed` value. The global default is true.

### `block`

A block rule blocks a request when one of its configured constraints is violated, regardless of the fail-open setting. A block rule with no `schema` and no `max_requests` constraint blocks every matching request. That makes an unconstrained block rule a deny-by-default guard.

A block rule that has a schema or stateful cap does not block every matching request. It blocks only when that constraint fails.

### `require-approval`

Every matching request is suspended while Core waits for a reviewer decision. The rule does not use its schema or `max_requests` fields as additional constraints. Use one approval rule per protected operation.

Approval is synchronous with the original request: the client connection remains open while Core waits. Approval metadata is stored without request bodies or tool arguments. A Core process restart interrupts the in-flight request. Core does not replay it automatically.

If approval expires, the global `fail_closed` setting determines whether the invocation is denied or allowed to continue. Keep fail-closed enabled for consequential operations.

## 4. JSON Schema subset

A rule's `schema` is validated by Core's built-in JSON Schema subset. Supported keywords:

| Keyword | Supported behavior |
|---|---|
| `type` | `string`, `integer`, `number`, `boolean`, `object`, `array`, `null`; a string or array of types |
| `properties` | Validate named object properties |
| `required` | Require named object properties |
| `items` | Validate each array item |
| `enum` / `const` | Restrict values |
| `minimum` / `maximum` | Inclusive numeric bounds |
| `minLength` / `maxLength` | String length bounds |
| `pattern` | Regular expression matched against strings |
| `minItems` / `maxItems` | Array length bounds |
| `anyOf`, `oneOf`, `allOf` | Schema composition |
| `propertyNames` | Validate object property names |
| `additionalProperties` | Boolean or schema for undeclared properties |
| `$ref` | Local `#/$defs/name` or `#/definitions/name` references in the same schema document |

Unsupported keywords and external references fail closed rather than being silently ignored. The validator is a supported subset, not a claim of full Draft 2020-12 compatibility. If properties are declared and `additionalProperties` is omitted, extra properties are allowed. Set it to `false` when the object must be closed.

Example with a local definition:

```yaml
schema:
  $defs:
    AccountId:
      type: string
      minLength: 8
      maxLength: 48
  type: object
  required: [account_id, amount]
  properties:
    account_id:
      $ref: "#/$defs/AccountId"
    amount:
      type: number
      minimum: 0
  additionalProperties: false
```

For a regular HTTP request the schema applies to the entire parsed JSON body. For an MCP `tools/call`, it applies to `params.arguments`, not to the outer JSON-RPC envelope.

## 5. Rate limits and stateful caps

The global setting:

```yaml
rate_limit_per_minute: 120
```

applies a sliding 60-second request limit per tenant. The default is `0`, which disables this global cap.

A rule-specific `max_requests` is a stateful cap per tenant and rule over `window_seconds`:

```yaml
- name: export.limit
  action: block
  tool: reports.export
  max_requests: 20
  window_seconds: 3600
```

`max_requests` must be greater than zero and `window_seconds` must be greater than zero when used. Shared Redis/Valkey state is required for consistent limits across Core replicas. Without a shared backend, process-local state is not globally coordinated.

## 6. Multi-upstream routing

Routes are static operator configuration. Request paths, headers, query parameters, and JSON bodies cannot choose an upstream host.

```yaml
upstream_url: ""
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
```

The longest matching path prefix wins, and matching respects path-segment boundaries. With `strip_prefix: true`, Core removes the selected route prefix before forwarding. Query strings are preserved. Rules match the original caller-facing path before route prefix stripping.

If no route matches and `upstream_url` is empty, Core returns `404 upstream_route_not_found`. If `upstream_url` is configured, it acts as the fallback for unmatched paths. See [Configuration](CONFIGURATION.md) and [Integrations](INTEGRATIONS.md) for full route examples.

## 7. Safe rollout sequence

1. Start in a private staging network and verify each route with a known harmless request.
2. Begin with schema checks and non-destructive policies. Inspect audit outcomes and application behavior.
3. Test malformed JSON, missing fields, undeclared fields, boundary values, missing MCP arguments, and tool-name mismatches.
4. Test rate-limit behavior with the expected tenant identity.
5. Test approval expiration and denial using a non-side-effecting test tool.
6. Enable production block and approval rules only after the owning team has reviewed the policy and observed the expected decisions.
7. Retain an application-level idempotency key and reconciliation path for side-effecting operations. Core does not replay an interrupted request.

## 8. Important boundaries

- Core buffers request bodies for schema/policy evaluation. It is not a streaming-upload proxy.
- Upstream response bodies are streamed, including SSE/chunked responses, subject to `max_body_bytes`. When an unknown-length response exceeds the limit after streaming has begun, Core terminates the stream.
- A rule with `require-approval` waits on the original request. It is not an asynchronous workflow engine or durable job queue.
- Local audit JSONL files are metadata-only operational records. They are not a tamper-evident ledger.
- Redis/Valkey coordination currently expects a compatible standalone primary endpoint. Redis Cluster/Sentinel discovery is not supported.
- Core's current route selectors are deliberately narrow. It is not a general-purpose OPA/Rego policy engine.

See the [Core API reference](CORE_API.md) for response bodies, administrative approval endpoints, and audit fields.
