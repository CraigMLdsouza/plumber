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
/// Non-JSON bodies and other methods return None (plain HTTP proxy path).
pub fn parse_tool_call(body: &[u8]) -> Option<(String, Value)> {
    let req: JsonRpcRequest = serde_json::from_slice(body).ok()?;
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

pub fn request_id(body: &[u8]) -> Value {
    serde_json::from_slice::<JsonRpcRequest>(body)
        .ok()
        .and_then(|r| r.id)
        .unwrap_or(Value::Null)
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
}
