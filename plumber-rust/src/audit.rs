//! Metadata-only audit events (PRD §4.2 immutable audit trails).
//!
//! Events NEVER contain payloads (prompts, tool arguments, responses) —
//! only timestamps, rule ids, allow/block/flag outcomes, node id, tool names
//! and latency. This module is shared between the local JSONL audit file and
//! the batched telemetry pushed to Plumber Cloud (FR-4), so both carry the
//! identical, payload-free schema.

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEvent {
    pub ts: String, // RFC3339 UTC
    pub node_id: String,
    pub tenant: String,
    pub request_id: String,
    pub path: String,
    pub method: String,
    /// MCP tool name when the request is a JSON-RPC tool call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// allow | block | flag | require-approval | approved | denied | expired
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
    pub latency_ms: f64,
}

#[derive(Clone)]
pub struct AuditLog {
    node_id: String,
    file: Option<std::sync::Arc<Mutex<std::fs::File>>>,
    buffer: std::sync::Arc<Mutex<Vec<AuditEvent>>>,
}

impl AuditLog {
    pub fn new(node_id: String, path: Option<&str>) -> AuditLog {
        let file = path.and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
                .map(|f| std::sync::Arc::new(Mutex::new(f)))
        });
        if path.is_some() && file.is_none() {
            tracing::warn!(path, "could not open audit file; events buffered for cloud only");
        }
        AuditLog {
            node_id,
            file,
            buffer: std::sync::Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn record(&self, mut event: AuditEvent) {
        if event.node_id.is_empty() {
            event.node_id = self.node_id.clone();
        }
        if let Some(file) = &self.file {
            if let Ok(mut f) = file.lock() {
                if let Ok(line) = serde_json::to_string(&event) {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
        if let Ok(mut buf) = self.buffer.lock() {
            buf.push(event);
            if buf.len() > 10_000 {
                buf.drain(..5_000); // bound memory if cloud is unreachable
            }
        }
    }

    /// Drain buffered events for the cloud sync agent (FR-4 telemetry).
    pub fn drain(&self) -> Vec<AuditEvent> {
        match self.buffer.lock() {
            Ok(mut b) => std::mem::take(&mut *b),
            Err(_) => Vec::new(),
        }
    }

    /// Re-queue events that failed to deliver so they are not lost on
    /// transient cloud outages. Bounded to avoid unbounded growth.
    pub fn requeue(&self, mut events: Vec<AuditEvent>) {
        if events.is_empty() {
            return;
        }
        if let Ok(mut buf) = self.buffer.lock() {
            // Prepend the undelivered batch, but cap total buffered size.
            let remaining = 10_000usize.saturating_sub(buf.len());
            if remaining == 0 {
                return;
            }
            if events.len() > remaining {
                // Keep the newest undelivered events.
                let drop = events.len() - remaining;
                events.drain(..drop);
            }
            let mut merged = events;
            merged.append(&mut *buf);
            *buf = merged;
        }
    }
}
