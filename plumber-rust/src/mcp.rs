//! Native Claude MCP (Model Context Protocol) support helpers (PRD FR-1).
//!
//! MCP traffic is JSON-RPC 2.0. Plumber detects `tools/call` requests,
//! extracts the tool name + arguments, and validates them like any other
//! governed request. Everything else is proxied untouched.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    pub jsonrpc: Option<String>,
    #[serde(default)]
    pub id: Option<Value>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Debug, Serialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
}

impl JsonRpcResponse {
    pub fn error(id: Value, code: i64, message: impl Into<String>) -> Self {
        JsonRpcResponse {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
            }),
        }
    }
}

/// If `body` is an MCP `tools/call`, returns (tool_name, arguments).
/// Non-JSON bodies, non-JSON-RPC-2.0 messages and other methods return None
/// (plain HTTP proxy path). `params.name` must be a string; a missing
/// `arguments` object defaults to `{}` per the MCP spec.
pub fn parse_tool_call(body: &[u8]) -> Option<(String, Value)> {
    let req: JsonRpcRequest = serde_json::from_slice(body).ok()?;
    // Strictly require JSON-RPC 2.0 so we never govern a look-alike payload.
    if req.jsonrpc.as_deref() != Some("2.0") {
        return None;
    }
    if req.method.as_deref() != Some("tools/call") {
        return None;
    }
    let params = req.params?;
    let name = params.get("name")?.as_str()?.to_string();
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or(Value::Object(Default::default()));
    Some((name, args))
}

/// Best-effort JSON-RPC id extraction for error correlation. Returns Null
/// when the body is not a JSON-RPC message or carries no id (notifications).
pub fn request_id(body: &[u8]) -> Value {
    serde_json::from_slice::<JsonRpcRequest>(body)
        .ok()
        .and_then(|r| r.id)
        .unwrap_or(Value::Null)
}

/// True when the body is a JSON-RPC notification (no `id` member).
pub fn is_notification(body: &[u8]) -> bool {
    match serde_json::from_slice::<JsonRpcRequest>(body) {
        Ok(r) => r.id.is_none() && r.method.is_some(),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_tools_call() {
        let body = serde_json::to_vec(&json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "db.query", "arguments": {"sql": "select 1"}}
        }))
        .unwrap();
        let (tool, args) = parse_tool_call(&body).unwrap();
        assert_eq!(tool, "db.query");
        assert_eq!(args["sql"], "select 1");
        assert_eq!(request_id(&body), json!(1));
    }

    #[test]
    fn ignores_other_traffic() {
        assert!(parse_tool_call(b"not json").is_none());
        let ping = serde_json::to_vec(&json!({"jsonrpc": "2.0", "id": 2, "method": "ping"})).unwrap();
        assert!(parse_tool_call(&ping).is_none());
    }

    #[test]
    fn rejects_non_jsonrpc_2_0() {
        let no_version = serde_json::to_vec(&json!({
            "id": 1, "method": "tools/call",
            "params": {"name": "t", "arguments": {}}
        }))
        .unwrap();
        assert!(parse_tool_call(&no_version).is_none());
        let wrong_version = serde_json::to_vec(&json!({
            "jsonrpc": "1.0", "id": 1, "method": "tools/call",
            "params": {"name": "t", "arguments": {}}
        }))
        .unwrap();
        assert!(parse_tool_call(&wrong_version).is_none());
    }

    #[test]
    fn defaults_missing_arguments_to_empty_object() {
        let body = serde_json::to_vec(&json!({
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "t"}
        }))
        .unwrap();
        let (_, args) = parse_tool_call(&body).unwrap();
        assert_eq!(args, json!({}));
    }

    #[test]
    fn preserves_string_and_null_ids() {
        let s = serde_json::to_vec(&json!({"jsonrpc": "2.0", "id": "req-42", "method": "ping"})).unwrap();
        assert_eq!(request_id(&s), json!("req-42"));
        let n = serde_json::to_vec(&json!({"jsonrpc": "2.0", "id": null, "method": "ping"})).unwrap();
        assert_eq!(request_id(&n), json!(null));
    }

    #[test]
    fn detects_notifications() {
        let notif = serde_json::to_vec(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).unwrap();
        assert!(is_notification(&notif));
        let req = serde_json::to_vec(&json!({"jsonrpc": "2.0", "id": 1, "method": "ping"})).unwrap();
        assert!(!is_notification(&req));
        assert!(!is_notification(b"garbage"));
    }

    #[test]
    fn malformed_params_do_not_panic() {
        for body in [
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call"}),
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": "str"}),
            json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": 5}}),
        ] {
            let bytes = serde_json::to_vec(&body).unwrap();
            assert!(parse_tool_call(&bytes).is_none());
        }
    }
}
