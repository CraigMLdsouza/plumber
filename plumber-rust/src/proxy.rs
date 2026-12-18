//! Dual-mode proxy interception + policy evaluation (PRD FR-1 / FR-2),
//! fault isolation via strict body-size limits, upstream timeouts and
//! panic containment, and the metadata-only audit trail.
//!
//! Request flow:
//!   1. extract tenant (`X-Tenant-ID` header, else `?tenant=`)
//!   2. global per-tenant rate cap (sliding minute window)
//!   3. detect MCP `tools/call`; load the live rule snapshot
//!   4. per matching rule: stateful counter + JSON-schema validation
//!      * block rule violation     → 403 (fail-closed) or flag + forward
//!      * require-approval (HITL)  → suspend until decision or TTL expiry
//!   5. forward to upstream (method, path, headers, body preserved)
//!   6. audit metadata event; return upstream status/body untouched
//!
//! Policy-violating payload contents are never written to logs or audit.

use crate::audit::{AuditEvent, AuditLog};
use crate::config::{Config, Rule, RuleAction, UpstreamRoute};
use crate::hitl::{ApprovalRegistry, Decision};
use crate::mcp;
use crate::metrics::{Metrics, RequestGuard};
use crate::state::StateStore;
use crate::tenant_identity::{self, TenantIdentityError};
use axum::{
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::Response,
};
use futures_core::Stream;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::RwLock as TokioRwLock;

/// Non-sensitive credential signals for FR-7 telemetry: counts only,
/// never the keys themselves (SHA-256 fingerprints, kept in memory only).
#[derive(Default)]
pub struct CredentialStats {
    seen: Mutex<HashSet<String>>,
    failures: Mutex<usize>,
}

impl CredentialStats {
    pub fn observe(&self, headers: &HeaderMap) {
        if let Some(v) = headers.get("authorization") {
            let mut h = Sha256::new();
            h.update(v.as_bytes());
            if let Ok(mut s) = self.seen.lock() {
                s.insert(hex::encode(h.finalize()));
            }
        }
    }
    pub fn note_failure(&self) {
        if let Ok(mut f) = self.failures.lock() {
            *f += 1;
        }
    }
    pub fn distinct(&self) -> usize {
        self.seen.lock().map(|s| s.len()).unwrap_or(0)
    }
    pub fn failures(&self) -> usize {
        *self.failures.lock().unwrap_or_else(|p| p.into_inner())
    }
}

pub struct AppState {
    pub cfg: Config,
    pub rules: Arc<TokioRwLock<Vec<Rule>>>,
    pub store: StateStore,
    pub audit: AuditLog,
    pub approvals: Arc<ApprovalRegistry>,
    pub credentials: Arc<CredentialStats>,
    pub metrics: Arc<Metrics>,
    pub http: reqwest::Client,
    // Global rate-cap counters reuse the state store with a synthetic rule id.
}

const RATE_RULE: &str = "__global_rate__";

fn extract_tenant(headers: &HeaderMap, uri: &axum::http::Uri) -> String {
    if let Some(v) = headers.get("x-tenant-id") {
        if let Ok(s) = v.to_str() {
            if !s.trim().is_empty() {
                return s.to_string();
            }
        }
    }
    if let Some(q) = uri.query() {
        for part in q.split('&') {
            if let Some(v) = part.strip_prefix("tenant=") {
                return url::form_urlencoded::parse(v.as_bytes())
                    .next()
                    .map(|(_, val)| val.into_owned())
                    .unwrap_or_else(|| "default".into());
            }
        }
    }
    "default".into()
}

/// Remove the legacy tenant query parameter in signed-identity mode. This
/// prevents an untrusted caller-supplied tenant hint from reaching upstream
/// applications that may still interpret it.
fn strip_tenant_query(uri: &axum::http::Uri) -> axum::http::Uri {
    let Some(query) = uri.query() else {
        return uri.clone();
    };
    let remaining: Vec<&str> = query
        .split('&')
        .filter(|part| {
            let key = part.split('=').next().unwrap_or_default();
            let decoded = url::form_urlencoded::parse(format!("{key}=").as_bytes())
                .next()
                .map(|(name, _)| name.into_owned());
            decoded.as_deref() != Some("tenant")
        })
        .collect();
    let path_and_query = if remaining.is_empty() {
        uri.path().to_string()
    } else {
        format!("{}?{}", uri.path(), remaining.join("&"))
    };
    let mut parts = uri.clone().into_parts();
    if let Ok(value) = path_and_query.parse::<axum::http::uri::PathAndQuery>() {
        parts.path_and_query = Some(value);
        axum::http::Uri::from_parts(parts).unwrap_or_else(|_| uri.clone())
    } else {
        uri.clone()
    }
}

fn audit_event(
    state: &AppState,
    tenant: &str,
    request_id: &str,
    path: &str,
    method: &str,
    tool: &Option<String>,
    outcome: &str,
    rules: Vec<String>,
    reasons: Vec<String>,
    started: Instant,
) {
    state.audit.record(AuditEvent {
        ts: chrono::Utc::now().to_rfc3339(),
        node_id: state.cfg.resolved_node_id(),
        tenant: tenant.to_string(),
        request_id: request_id.to_string(),
        path: path.to_string(),
        method: method.to_string(),
        tool: tool.clone(),
        outcome: outcome.to_string(),
        rules,
        reasons,
        latency_ms: started.elapsed().as_secs_f64() * 1000.0,
    });
}

fn track_response(state: &AppState, response: Response<Body>) -> Response<Body> {
    state.metrics.record_response(response.status());
    response
}

#[allow(clippy::too_many_arguments)]
pub async fn handle_proxy(State(state): State<Arc<AppState>>, req: Request) -> Response<Body> {
    let request_guard = state.metrics.start_request();
    let started = Instant::now();
    let request_id = uuid::Uuid::new_v4().to_string();
    let method = req.method().clone();
    let uri = req.uri().clone();
    let path = uri.path().to_string();
    let headers = req.headers().clone();
    let tenant = if state.cfg.tenant_identity_required {
        let secret = state.cfg.tenant_identity_public_key.as_deref().unwrap_or_default();
        match tenant_identity::authenticate(
            &headers,
            secret,
            state.cfg.tenant_identity_max_skew_seconds,
            &state.store,
        ).await {
            Ok(tenant) => tenant,
            Err(TenantIdentityError::Unauthorized | TenantIdentityError::Replay) => {
                return track_response(&state, json_response(
                    StatusCode::UNAUTHORIZED,
                    r#"{"error":"tenant_identity_invalid"}"#,
                ));
            }
            Err(TenantIdentityError::BackendUnavailable) => {
                tracing::error!("tenant identity replay-protection backend unavailable");
                return track_response(&state, json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    r#"{"error":"tenant_identity_backend_unavailable"}"#,
                ));
            }
        }
    } else {
        extract_tenant(&headers, &uri)
    };
    let uri = if state.cfg.tenant_identity_required {
        strip_tenant_query(&uri)
    } else {
        uri
    };
    state.credentials.observe(&headers);

    // Fault isolation: cap body size before buffering (PRD §4.1).
    let body_bytes = match axum::body::to_bytes(req.into_body(), state.cfg.max_body_bytes).await {
        Ok(b) => b,
        Err(_) => {
            audit_event(&state, &tenant, &request_id, &path, method.as_str(), &None,
                "block", vec!["__body_limit__".into()],
                vec![format!("request body exceeds {} bytes", state.cfg.max_body_bytes)], started);
            return track_response(&state, json_response(StatusCode::PAYLOAD_TOO_LARGE, &format!(
                r#"{{"error":"payload_too_large","limit_bytes":{}}}"#, state.cfg.max_body_bytes)));
        }
    };

    // Global per-tenant rate cap (0 = unlimited), sliding 60s window.
    if state.cfg.rate_limit_per_minute > 0 {
        match state.store
            .check_and_record(&tenant, RATE_RULE, state.cfg.rate_limit_per_minute, Duration::from_secs(60))
            .await
        {
            Ok(true) => {}
            Ok(false) => {
                audit_event(&state, &tenant, &request_id, &path, method.as_str(), &None,
                    "block", vec![RATE_RULE.into()], vec!["per-tenant rate limit exceeded".into()], started);
                return track_response(&state, json_response(StatusCode::TOO_MANY_REQUESTS, r#"{"error":"rate_limited"}"#));
            }
            Err(error) => {
                tracing::error!(%error, "shared state backend unavailable during global rate-limit check");
                audit_event(&state, &tenant, &request_id, &path, method.as_str(), &None,
                    "state-backend-error", vec![RATE_RULE.into()], vec!["shared state backend unavailable".into()], started);
                if state.cfg.fail_closed {
                    return track_response(&state, json_response(StatusCode::SERVICE_UNAVAILABLE, r#"{"error":"policy_state_unavailable"}"#));
                }
            }
        }
    }

    let tool_call = mcp::parse_tool_call(&body_bytes);
    let tool_name: Option<String> = tool_call.as_ref().map(|(n, _)| n.clone());
    let halted = evaluate_rules(&state, &tenant, &path, tool_call.as_ref(), &body_bytes, &request_id, started).await;
    if let Some(resp) = halted {
        return track_response(&state, resp);
    }

    let response = forward(&state, &tenant, &request_id, method, uri, headers, body_bytes, tool_name, started, request_guard).await;
    track_response(&state, response)
}

/// Returns Some(response) when the request must NOT be forwarded.
/// Note: a block rule with no constraints is a deny-by-default guard — every
/// match is blocked (fail-open flags it instead of forwarding silently).
#[allow(clippy::too_many_arguments)]
async fn evaluate_rules(
    state: &AppState,
    tenant: &str,
    path: &str,
    tool_call: Option<&(String, serde_json::Value)>,
    raw_body: &[u8],
    request_id: &str,
    started: Instant,
) -> Option<Response<Body>> {
    let rules = state.rules.read().await.clone(); // snapshot; hot reload swaps future ones
    let mut flagged_rules: Vec<String> = Vec::new();
    let mut flagged_reasons: Vec<String> = Vec::new();

    for rule in rules.iter().filter(|r| r.matches(path, tool_call.map(|(n, _)| n.as_str()))) {
        // Human-in-the-loop: suspend matching invocations (FR-6).
        if rule.action == RuleAction::RequireApproval {
            let tool = tool_call.map(|(n, _)| n.clone()).unwrap_or_default();
            let pending_args = tool_call.as_ref().map(|(_, args)| args);
            let (pending, rx) = match state.approvals.register(tenant, &tool, &rule.name, pending_args).await {
                Ok(registered) => registered,
                Err(error) => {
                    tracing::error!(%error, rule = %rule.name, "could not register human approval");
                    audit_event(state, tenant, request_id, path, "POST",
                        &tool_call.map(|(n, _)| n.clone()), "approval-state-error",
                        vec![rule.name.clone()], vec!["approval state unavailable".into()], started);
                    return Some(json_response(StatusCode::SERVICE_UNAVAILABLE,
                        r#"{"error":"approval_state_unavailable"}"#));
                }
            };
            if let Some(hook) = &state.cfg.hitl_webhook_url {
                let payload = serde_json::json!({
                    "event": "approval.requested",
                    "approval_id": pending.id, "tenant": tenant,
                    "tool": pending.tool, "rule": pending.rule,
                    "expires_at": pending.expires_at,
                });
                let client = state.http.clone();
                let hook = hook.clone();
                tokio::spawn(async move {
                    let _ = client.post(&hook).json(&payload).send().await;
                });
            }
            audit_event(state, tenant, request_id, path, "POST", &tool_call.map(|(n, _)| n.clone()),
                "require-approval", vec![rule.name.clone()], vec![format!("pending {}", pending.id)], started);
            let decision = match state.approvals.wait_for_decision(&pending.id, rx).await {
                Ok(Some(Decision::Approved)) => Some(true),
                Ok(Some(Decision::Denied)) => Some(false),
                Ok(None) => None,
                Err(error) => {
                    tracing::error!(%error, approval_id = %pending.id, "shared approval state unavailable");
                    audit_event(state, tenant, request_id, path, "POST",
                        &tool_call.map(|(n, _)| n.clone()), "approval-state-error",
                        vec![rule.name.clone()], vec!["approval state unavailable".into()], started);
                    return Some(json_response(StatusCode::SERVICE_UNAVAILABLE,
                        r#"{"error":"approval_state_unavailable"}"#));
                }
            };
            match decision {
                Some(true) => {
                    audit_event(state, tenant, request_id, path, "POST", &tool_call.map(|(n, _)| n.clone()),
                        "approved", vec![rule.name.clone()], vec![format!("approval {}", pending.id)], started);
                    continue; // reviewer approved — fall through to forward
                }
                Some(false) => {
                    audit_event(state, tenant, request_id, path, "POST", &tool_call.map(|(n, _)| n.clone()),
                        "denied", vec![rule.name.clone()], vec![format!("approval {} denied", pending.id)], started);
                    return Some(approval_denied_response(tool_call, mcp::request_id(raw_body), "approval_denied"));
                }
                None => {
                    audit_event(state, tenant, request_id, path, "POST", &tool_call.map(|(n, _)| n.clone()),
                        "expired", vec![rule.name.clone()], vec![format!("approval {} expired", pending.id)], started);
                    if state.cfg.fail_closed {
                        return Some(approval_denied_response(tool_call, mcp::request_id(raw_body), "approval_expired"));
                    }
                    // fail-open: expired approval forwards, but is flagged in audit
                }
            }
            continue; // approval rules carry no schema/counter constraints
        }

        let mut violations: Vec<String> = Vec::new();

        // Stateful cumulative cap (FR-2).
        if let Some(limit) = rule.max_requests {
            let window = Duration::from_secs(rule.window_seconds.max(1));
            match state.store.check_and_record(tenant, &rule.name, limit, window).await {
                Ok(true) => {}
                Ok(false) => violations.push(format!(
                    "stateful cap: >{limit} matching requests per tenant per {}s",
                    rule.window_seconds
                )),
                Err(error) => {
                    tracing::error!(%error, rule = %rule.name, "shared state backend unavailable during rule cap check");
                    audit_event(state, tenant, request_id, path, "POST",
                        &tool_call.map(|(n, _)| n.clone()), "state-backend-error",
                        vec![rule.name.clone()], vec!["shared state backend unavailable".into()], started);
                    if rule.action == RuleAction::Block || rule.effective_fail_closed(state.cfg.fail_closed) {
                        return Some(json_response(StatusCode::SERVICE_UNAVAILABLE,
                            r#"{"error":"policy_state_unavailable"}"#));
                    }
                    flagged_rules.push(rule.name.clone());
                    flagged_reasons.push("shared state backend unavailable; rule cap could not be evaluated".into());
                }
            }
        }

        // Stateless JSON-schema validation (FR-2). MCP arguments for tool
        // calls; the parsed JSON body for plain HTTP requests.
        if let Some(schema) = &rule.schema {
            violations.extend(validate_body(schema, tool_call, raw_body));
        }

        if rule.action == RuleAction::Block && !rule.has_constraints() {
            violations.push("block rule with no constraints denies every match".to_string());
        }
        if violations.is_empty() {
            continue;
        }

        let fail_closed = rule.effective_fail_closed(state.cfg.fail_closed);
        if rule.action == RuleAction::Block || (rule.action == RuleAction::Allow && fail_closed) {
            audit_event(state, tenant, request_id, path, "POST", &tool_call.map(|(n, _)| n.clone()),
                "block", vec![rule.name.clone()], violations.clone(), started);
            return Some(policy_denied_response(
                tool_call, mcp::request_id(raw_body), &rule.name, &violations,
            ));
        }
        // Allow-rule + fail-open: flag in audit, forward the request.
        flagged_rules.push(rule.name.clone());
        flagged_reasons.extend(violations);
    }

    if !flagged_rules.is_empty() {
        audit_event(state, tenant, request_id, path, "POST", &tool_call.map(|(n, _)| n.clone()),
            "flag", flagged_rules, flagged_reasons, started);
    }
    None
}

fn validate_body(schema: &serde_json::Value, tool_call: Option<&(String, serde_json::Value)>, raw_body: &[u8]) -> Vec<String> {
    let target = match tool_call {
        Some((_, args)) => args.clone(),
        None => match serde_json::from_slice::<serde_json::Value>(raw_body) {
            Ok(v) => v,
            Err(_) => return vec!["$: request body is not valid JSON".to_string()],
        },
    };
    match crate::schema::validate(schema, &target) {
        Ok(()) => Vec::new(),
        Err(errs) => errs,
    }
}

fn policy_denied_response(
    tool_call: Option<&(String, serde_json::Value)>,
    request_id: serde_json::Value,
    rule: &str,
    reasons: &[String],
) -> Response<Body> {
    match tool_call {
        Some(_) => {
            let body = serde_json::to_string(&mcp::JsonRpcResponse::error(
                request_id,
                -32000,
                format!("plumber policy block [{rule}]: {}", reasons.join("; ")),
            ))
            .unwrap_or_else(|_| "{}".into());
            json_response(StatusCode::FORBIDDEN, &body)
        }
        None => {
            let body = serde_json::json!({"error": "policy_blocked", "rule": rule, "reasons": reasons});
            json_response(StatusCode::FORBIDDEN, &body.to_string())
        }
    }
}

fn approval_denied_response(
    tool_call: Option<&(String, serde_json::Value)>,
    request_id: serde_json::Value,
    msg: &str,
) -> Response<Body> {
    match tool_call {
        Some(_) => {
            let body = serde_json::to_string(&mcp::JsonRpcResponse::error(request_id, -32000, msg)).unwrap_or_else(|_| "{}".into());
            json_response(StatusCode::FORBIDDEN, &body)
        }
        None => json_response(StatusCode::FORBIDDEN, &format!(r#"{{"error":"{msg}"}}"#)),
    }
}

/// Adapts a bounded Tokio channel to a byte stream for Axum's response body.
struct ChannelStream<T> {
    receiver: tokio::sync::mpsc::Receiver<T>,
}

impl<T> Unpin for ChannelStream<T> {}

impl<T> Stream for ChannelStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.receiver.poll_recv(cx)
    }
}

fn forwarded_path_and_query(uri: &axum::http::Uri, route: &UpstreamRoute) -> String {
    let original_path = uri.path();
    let path = if route.strip_prefix {
        let prefix = route.path_prefix.trim_end_matches('/');
        let remainder = if prefix.is_empty() || prefix == "/" {
            original_path
        } else {
            original_path.strip_prefix(prefix).unwrap_or(original_path)
        };
        if remainder.is_empty() { "/" } else if remainder.starts_with('/') { remainder } else { "/" }
    } else {
        original_path
    };
    match uri.query() {
        Some(query) => format!("{path}?{query}"),
        None => path.to_string(),
    }
}

async fn forward(
    state: &AppState,
    tenant: &str,
    request_id: &str,
    method: axum::http::Method,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: axum::body::Bytes,
    tool_name: Option<String>,
    started: Instant,
    request_guard: RequestGuard,
) -> Response<Body> {
    // Longest path-prefix match wins. Destinations come exclusively from the
    // operator's static config; no incoming header/query value can set a host.
    let selected_route = state.cfg.upstream_routes.iter()
        .filter(|route| route.matches(uri.path()))
        .max_by_key(|route| route.path_prefix.trim_end_matches('/').len());

    let (upstream_base, forwarded_path) = match selected_route {
        Some(route) => (route.upstream_url.as_str(), forwarded_path_and_query(&uri, route)),
        None if !state.cfg.upstream_url.trim().is_empty() => (
            state.cfg.upstream_url.as_str(),
            uri.path_and_query().map(|p| p.as_str()).unwrap_or(uri.path()).to_string(),
        ),
        None if state.cfg.upstream_routes.is_empty() => {
            // No upstream configured: local validation mode (CI/CD, schema checks).
            audit_event(state, tenant, request_id, uri.path(), method.as_str(), &tool_name,
                "allow", vec![], vec!["no upstream configured (validation-only mode)".into()], started);
            return json_response(StatusCode::OK, r#"{"proxied":false,"mode":"validation-only"}"#);
        }
        None => {
            audit_event(state, tenant, request_id, uri.path(), method.as_str(), &tool_name,
                "block", vec!["__upstream_route__".into()], vec!["no configured upstream route matched this path".into()], started);
            return json_response(StatusCode::NOT_FOUND, r#"{"error":"upstream_route_not_found"}"#);
        }
    };
    let url = format!("{}{}", upstream_base.trim_end_matches('/'), forwarded_path);
    let mut builder = state.http.request(method.clone(), &url);
    // Hop-by-hop headers must not be forwarded (RFC 7230 §6.1).
    const HOP_BY_HOP: &[&str] = &[
        "host", "content-length", "connection", "keep-alive", "proxy-authenticate",
        "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
    ];
    const TENANT_IDENTITY_HEADERS: &[&str] = &[
        "x-tenant-id",
        "x-plumber-tenant-id",
        "x-plumber-tenant-timestamp",
        "x-plumber-tenant-nonce",
        "x-plumber-tenant-signature",
        "x-plumber-authenticated-tenant",
    ];
    // RFC 7230 §6.1: headers *named by* the Connection header are hop-by-hop
    // as well and must not be forwarded.
    let mut connection_tokens: Vec<String> = Vec::new();
    for v in headers.get_all("connection").iter() {
        if let Ok(s) = v.to_str() {
            connection_tokens.extend(
                s.split(',').map(|t| t.trim().to_ascii_lowercase()).filter(|t| !t.is_empty()),
            );
        }
    }
    for (k, v) in headers.iter() {
        let name = k.as_str().to_ascii_lowercase();
        if HOP_BY_HOP.iter().any(|h| *h == name)
            || connection_tokens.iter().any(|t| *t == name)
            || (state.cfg.tenant_identity_required && TENANT_IDENTITY_HEADERS.contains(&name.as_str()))
        {
            continue;
        }
        builder = builder.header(k, v);
    }
    builder = builder.header("x-plumber-request-id", request_id);
    if state.cfg.tenant_identity_required {
        builder = builder.header("x-plumber-authenticated-tenant", tenant);
    }
    let resp = builder.body(body.to_vec()).send().await;
    match resp {
        Ok(mut up) => {
            let status = up.status();
            // Only count auth/credential failures, not general 4xx/5xx.
            if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
                state.credentials.note_failure();
            }
            // Responses are streamed to the caller; do not buffer an entire
            // model response or SSE stream in Core memory. Enforce the same
            // configured byte ceiling on known and chunked response bodies.
            let limit = state.cfg.max_body_bytes;
            if up.content_length().is_some_and(|length| length > limit as u64) {
                audit_event(state, tenant, request_id, uri.path(), method.as_str(),
                    &tool_name, "block", vec!["__body_exceeded__".into()],
                    vec![format!("upstream response exceeds {limit} bytes")], started);
                return json_response(StatusCode::PAYLOAD_TOO_LARGE,
                    &format!(r#"{{"error":"upstream_response_too_large","limit_bytes":{limit}}}"#));
            }
            let resp_headers = up.headers().clone();
            let mut response_connection_tokens: Vec<String> = Vec::new();
            for value in resp_headers.get_all("connection").iter() {
                if let Ok(value) = value.to_str() {
                    response_connection_tokens.extend(
                        value.split(',').map(|token| token.trim().to_ascii_lowercase())
                            .filter(|token| !token.is_empty()),
                    );
                }
            }
            // A small bounded channel lets the caller apply back-pressure:
            // Core reads only a few chunks ahead and never accumulates the
            // complete response in memory.
            let (sender, receiver) = tokio::sync::mpsc::channel::<
                Result<axum::body::Bytes, std::io::Error>
            >(4);
            tokio::spawn(async move {
                // Keep request activity/latency accounting alive until the
                // response stream completes or the downstream client closes.
                let _request_guard = request_guard;
                let mut total = 0usize;
                loop {
                    let next_chunk = tokio::select! {
                        _ = sender.closed() => {
                            tracing::debug!("downstream client closed; cancelling upstream response read");
                            break;
                        }
                        chunk = up.chunk() => chunk,
                    };
                    match next_chunk {
                        Ok(Some(chunk)) => {
                            let next_total = total.saturating_add(chunk.len());
                            if next_total > limit {
                                tracing::warn!(
                                    limit_bytes = limit,
                                    "upstream response stream exceeded configured body limit; terminating stream"
                                );
                                let error = std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "upstream response exceeded configured body limit",
                                );
                                let _ = sender.send(Err(error)).await;
                                break;
                            }
                            total = next_total;
                            if sender.send(Ok(chunk)).await.is_err() {
                                break; // caller disconnected; cancel upstream read
                            }
                        }
                        Ok(None) => break,
                        Err(error) => {
                            tracing::warn!(%error, "upstream response stream failed");
                            let _ = sender
                                .send(Err(std::io::Error::other("upstream response stream failed")))
                                .await;
                            break;
                        }
                    }
                }
            });
            let response_stream = ChannelStream { receiver };
            audit_event(state, tenant, request_id, uri.path(), method.as_str(), &tool_name,
                "allow", vec![], vec![], started);
            let mut response = Response::new(Body::from_stream(response_stream));
            *response.status_mut() = status;
            for (k, v) in resp_headers.iter() {
                let name = k.as_str().to_ascii_lowercase();
                if HOP_BY_HOP.iter().any(|h| *h == name)
                    || response_connection_tokens.iter().any(|token| token == &name)
                {
                    continue;
                }
                // append preserves repeated headers such as Set-Cookie.
                response.headers_mut().append(k.clone(), v.clone());
            }
            response
        }
        Err(e) => {
            audit_event(state, tenant, request_id, uri.path(), method.as_str(), &tool_name,
                "block", vec!["__upstream__".into()], vec![format!("upstream error: {e}")], started);
            if state.cfg.fail_closed {
                json_response(StatusCode::BAD_GATEWAY, r#"{"error":"upstream_unavailable"}"#)
            } else {
                json_response(StatusCode::OK, r#"{"error":"upstream_unavailable","fail_open":true}"#)
            }
        }
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;

    #[test]
    fn route_prefix_can_be_stripped_without_losing_query() {
        let route = UpstreamRoute {
            name: "openai".into(),
            path_prefix: "/openai".into(),
            upstream_url: "https://api.openai.com".into(),
            strip_prefix: true,
        };
        let uri = "/openai/v1/chat/completions?stream=true&n=2".parse().unwrap();
        assert_eq!(
            forwarded_path_and_query(&uri, &route),
            "/v1/chat/completions?stream=true&n=2"
        );
    }

    #[test]
    fn stripping_exact_prefix_maps_to_root() {
        let route = UpstreamRoute {
            name: "service".into(),
            path_prefix: "/service".into(),
            upstream_url: "https://service.example.test".into(),
            strip_prefix: true,
        };
        let uri = "/service?health=1".parse().unwrap();
        assert_eq!(forwarded_path_and_query(&uri, &route), "/?health=1");
    }

    #[test]
    fn route_without_strip_preserves_original_path_and_query() {
        let route = UpstreamRoute {
            name: "gateway".into(),
            path_prefix: "/gateway".into(),
            upstream_url: "https://gateway.example.test".into(),
            strip_prefix: false,
        };
        let uri = "/gateway/api/v2?x=1".parse().unwrap();
        assert_eq!(forwarded_path_and_query(&uri, &route), "/gateway/api/v2?x=1");
    }
}

pub fn json_response(status: StatusCode, body: &str) -> Response<Body> {
    let mut r = Response::new(Body::from(body.to_string()));
    *r.status_mut() = status;
    r.headers_mut().insert("content-type", "application/json".parse().unwrap());
    r
}
