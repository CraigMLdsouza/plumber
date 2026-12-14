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
    pub fn register(
        &self,
        tenant: &str,
        tool: &str,
        rule: &str,
    ) -> (PendingApproval, oneshot::Receiver<Decision>) {
        let now = chrono::Utc::now();
        let info = PendingApproval {
            id: uuid::Uuid::new_v4().to_string(),
            tenant: tenant.to_string(),
            tool: tool.to_string(),
            rule: rule.to_string(),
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
