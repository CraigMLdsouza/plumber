//! Metadata-only audit events written as append-only JSONL records and queued
//! for optional control-plane delivery. Local files are not tamper-evident
//! ledgers; production retention/export controls belong to the deployment.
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
    /// Open the configured audit file before accepting traffic. A configured
    /// path that cannot be opened is a startup error, not a silent downgrade.
    pub fn new(node_id: String, path: Option<&str>) -> Result<AuditLog, std::io::Error> {
        let file = path
            .map(|path| {
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map(|file| std::sync::Arc::new(Mutex::new(file)))
            })
            .transpose()?;
        Ok(AuditLog {
            node_id,
            file,
            buffer: std::sync::Arc::new(Mutex::new(Vec::new())),
        })
    }

    pub fn record(&self, mut event: AuditEvent) {
        if event.node_id.is_empty() {
            event.node_id = self.node_id.clone();
        }
        if let Some(file) = &self.file {
            let mut file = file.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            match serde_json::to_string(&event) {
                Ok(line) => {
                    if let Err(error) = writeln!(file, "{line}") {
                        // Never include event contents in an error log.
                        tracing::error!(%error, "audit file write failed; event remains queued for control-plane delivery");
                    }
                }
                Err(error) => tracing::error!(%error, "audit event serialization failed"),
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

    #[cfg(test)]
    mod tests {
        use super::*;

        fn event() -> AuditEvent {
            AuditEvent {
                ts: "2026-12-19T00:00:00Z".into(),
                node_id: String::new(),
                tenant: "tenant-test".into(),
                request_id: "request-test".into(),
                path: "/v1/test".into(),
                method: "POST".into(),
                tool: None,
                outcome: "allow".into(),
                rules: Vec::new(),
                reasons: Vec::new(),
                latency_ms: 1.0,
            }
        }

        #[test]
        fn configured_audit_path_must_open_successfully() {
            let directory = std::env::temp_dir();
            assert!(AuditLog::new("node".into(), Some(directory.to_string_lossy().as_ref())).is_err());
        }

        #[test]
        fn audit_file_receives_payload_free_jsonl() {
            let path = std::env::temp_dir().join(format!("plumber-audit-{}.jsonl", uuid::Uuid::new_v4()));
            let path_text = path.to_string_lossy().to_string();
            let log = AuditLog::new("node-a".into(), Some(&path_text)).unwrap();
            log.record(event());
            let contents = std::fs::read_to_string(&path).unwrap();
            assert_eq!(contents.lines().count(), 1);
            assert!(contents.contains("\"node_id\":\"node-a\""));
            assert!(!contents.contains("prompt"));
            std::fs::remove_file(path).unwrap();
        }
    }
}
