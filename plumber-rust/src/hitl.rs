//! Human-in-the-loop approval engine (PRD FR-6).
//!
//! Matching tool invocations are suspended on a oneshot channel while a
//! pending approval is registered. Reviewers decide via the local admin API
//! (`/admin/approvals/...`, X-Admin-Token) or Plumber Cloud forwards the
//! decision. Undecided approvals expire after the configured TTL (fail-closed
//! = deny) so a hung reviewer can never hang the agent forever.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Approved,
    Denied,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PendingApproval {
    pub id: String,
    pub tenant: String,
    pub tool: String,
    pub rule: String,
    /// SHA-256 of the exact invocation being approved (tool + arguments).
    /// A decision applies only to this fingerprint; a changed payload would
    /// register a new approval instead of reusing an old one.
    pub invocation_hash: String,
    pub created_at: String, // RFC3339
    pub expires_at: String, // RFC3339
}

struct Entry {
    info: PendingApproval,
    tx: oneshot::Sender<Decision>,
}

pub struct ApprovalRegistry {
    ttl: Duration,
    inner: Mutex<HashMap<String, Entry>>,
}

impl ApprovalRegistry {
    pub fn new(ttl_seconds: u64) -> Self {
        ApprovalRegistry {
            ttl: Duration::from_secs(ttl_seconds.max(1)),
            inner: Mutex::new(HashMap::new()),
        }
    }

    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    /// Register a pending approval; returns the receiver the proxy awaits.
    /// Webhook notification is dispatched by the caller (fire-and-forget).
    /// Fingerprint the invocation so the decision is bound to exact arguments.
    fn invoke_fingerprint(tool: &str, args: &serde_json::Value) -> String {
        use sha2::{Digest, Sha256};
        let payload = format!("{}:{}", tool, serde_json::to_string(args).unwrap_or_default());
        let mut hasher = Sha256::new();
        hasher.update(payload.as_bytes());
        hex::encode(hasher.finalize())
    }

    pub fn register(
        &self,
        tenant: &str,
        tool: &str,
        rule: &str,
        args: Option<&serde_json::Value>,
    ) -> (PendingApproval, oneshot::Receiver<Decision>) {
        let now = chrono::Utc::now();
        let inv = Self::invoke_fingerprint(tool, args.unwrap_or(&serde_json::Value::Null));
        let info = PendingApproval {
            id: uuid::Uuid::new_v4().to_string(),
            tenant: tenant.to_string(),
            tool: tool.to_string(),
            rule: rule.to_string(),
            invocation_hash: inv,
            created_at: now.to_rfc3339(),
            expires_at: (now + self.ttl).to_rfc3339(),
        };
        let (tx, rx) = oneshot::channel();
        let entry = Entry {
            info: info.clone(),
            tx,
        };
        if let Ok(mut map) = self.inner.lock() {
            map.insert(info.id.clone(), entry);
        }
        (info, rx)
    }

    pub fn list(&self) -> Vec<PendingApproval> {
        match self.inner.lock() {
            Ok(map) => {
                let mut v: Vec<PendingApproval> = map.values().map(|e| e.info.clone()).collect();
                v.sort_by(|a, b| a.created_at.cmp(&b.created_at));
                v
            }
            Err(_) => Vec::new(),
        }
    }

    /// Deliver a reviewer decision. Returns false if the id is unknown
    /// (already decided or expired).
    pub fn decide(&self, id: &str, decision: Decision) -> bool {
        let entry = match self.inner.lock() {
            Ok(mut map) => map.remove(id),
            Err(_) => None,
        };
        match entry {
            Some(e) => e.tx.send(decision).is_ok(),
            None => false,
        }
    }

    /// Drop expired entries (their receivers observe a closed channel,
    /// which the proxy treats as denied).
    pub fn sweep_expired(&self) {
        let now = chrono::Utc::now();
        if let Ok(mut map) = self.inner.lock() {
            map.retain(|_, e| {
                chrono::DateTime::parse_from_rfc3339(&e.info.expires_at)
                    .map(|exp| exp.with_timezone(&chrono::Utc) > now)
                    .unwrap_or(false)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn decision_is_delivered_once() {
        let reg = ApprovalRegistry::new(30);
        let (pending, mut rx) = reg.register("t1", "db.write", "r1", Some(&json!({"x": 1})));
        assert!(reg.decide(&pending.id, Decision::Approved));
        assert_eq!(rx.try_recv().unwrap(), Decision::Approved);
        // Second decision for the same id must fail (entry removed).
        assert!(!reg.decide(&pending.id, Decision::Denied));
    }

    #[test]
    fn invocation_hash_binds_arguments() {
        let reg = ApprovalRegistry::new(30);
        let (a, _rx_a) = reg.register("t", "tool", "r", Some(&json!({"amount": 1})));
        let (b, _rx_b) = reg.register("t", "tool", "r", Some(&json!({"amount": 2})));
        assert_ne!(a.invocation_hash, b.invocation_hash, "changed args must change fingerprint");
        let (c, _rx_c) = reg.register("t", "tool", "r", Some(&json!({"amount": 1})));
        assert_eq!(a.invocation_hash, c.invocation_hash, "same args must be stable");
    }

    #[test]
    fn expired_entries_are_swept_and_decision_rejected() {
        let reg = ApprovalRegistry::new(1);
        let (pending, _rx) = reg.register("t", "tool", "r", None);
        // Force expiry by rewriting expires_at into the past.
        if let Ok(mut map) = reg.inner.lock() {
            if let Some(e) = map.get_mut(&pending.id) {
                e.info.expires_at = (chrono::Utc::now() - chrono::Duration::seconds(5)).to_rfc3339();
            }
        }
        reg.sweep_expired();
        assert!(reg.list().is_empty(), "expired approval must be swept");
        assert!(!reg.decide(&pending.id, Decision::Approved), "expired id must not decide");
    }

    #[test]
    fn list_is_sorted_by_creation() {
        let reg = ApprovalRegistry::new(30);
        let _a = reg.register("t", "tool-a", "r", None);
        std::thread::sleep(std::time::Duration::from_millis(5));
        let _b = reg.register("t", "tool-b", "r", None);
        let listed = reg.list();
        assert_eq!(listed.len(), 2);
        assert!(listed[0].created_at <= listed[1].created_at);
    }
}
