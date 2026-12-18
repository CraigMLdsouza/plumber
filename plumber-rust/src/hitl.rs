//! Human-in-the-loop approval engine.
//!
//! Pending approval metadata can be shared through Redis/Valkey. Invocation
//! arguments and request bodies are never persisted. A waiting Core polls the
//! shared decision, so an administrator or Cloud node can decide an approval
//! created on a different Core replica. A process restart still interrupts its
//! in-flight HTTP request; Plumber never replays that request automatically.

use crate::state::StateStore;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Approved,
    Denied,
}

impl Decision {
    fn as_str(self) -> &'static str {
        match self {
            Decision::Approved => "approved",
            Decision::Denied => "denied",
        }
    }

    fn from_str(value: &str) -> Option<Self> {
        match value {
            "approved" => Some(Decision::Approved),
            "denied" => Some(Decision::Denied),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PendingApproval {
    pub id: String,
    pub tenant: String,
    pub tool: String,
    pub rule: String,
    /// SHA-256 fingerprint of tool + canonical arguments. The arguments
    /// themselves are deliberately not persisted in the approval record.
    pub invocation_hash: String,
    pub created_at: String,
    pub expires_at: String,
}

struct Entry {
    info: PendingApproval,
    tx: oneshot::Sender<Decision>,
}

pub struct ApprovalRegistry {
    ttl: Duration,
    store: StateStore,
    inner: Mutex<HashMap<String, Entry>>,
}

impl ApprovalRegistry {
    pub fn new(ttl_seconds: u64, store: StateStore) -> Self {
        Self {
            ttl: Duration::from_secs(ttl_seconds.max(1)),
            store,
            inner: Mutex::new(HashMap::new()),
        }
    }

    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    fn invoke_fingerprint(tool: &str, args: &serde_json::Value) -> String {
        use sha2::{Digest, Sha256};
        let payload = format!("{}:{}", tool, serde_json::to_string(args).unwrap_or_default());
        let mut hasher = Sha256::new();
        hasher.update(payload.as_bytes());
        hex::encode(hasher.finalize())
    }

    /// Persist metadata first, then add the local waiter. A backend error
    /// prevents the protected invocation from proceeding without approval.
    pub async fn register(
        &self,
        tenant: &str,
        tool: &str,
        rule: &str,
        args: Option<&serde_json::Value>,
    ) -> Result<(PendingApproval, oneshot::Receiver<Decision>), String> {
        let now = chrono::Utc::now();
        let info = PendingApproval {
            id: uuid::Uuid::new_v4().to_string(),
            tenant: tenant.to_string(),
            tool: tool.to_string(),
            rule: rule.to_string(),
            invocation_hash: Self::invoke_fingerprint(tool, args.unwrap_or(&serde_json::Value::Null)),
            created_at: now.to_rfc3339(),
            expires_at: (now + chrono::Duration::from_std(self.ttl).unwrap_or_else(|_| chrono::Duration::seconds(1))).to_rfc3339(),
        };

        if self.store.is_shared() {
            self.store.store_pending_approval(&info).await?;
        }

        let (tx, rx) = oneshot::channel();
        let entry = Entry {
            info: info.clone(),
            tx,
        };
        self.inner
            .lock()
            .map_err(|_| "approval registry lock poisoned".to_string())?
            .insert(info.id.clone(), entry);

        Ok((info, rx))
    }

    /// List pending approvals across the fleet when shared state is enabled.
    pub async fn list(&self) -> Result<Vec<PendingApproval>, String> {
        if self.store.is_shared() {
            return self.store.list_pending_approvals().await;
        }
        let mut approvals: Vec<PendingApproval> = self.inner
            .lock()
            .map_err(|_| "approval registry lock poisoned".to_string())?
            .values()
            .map(|entry| entry.info.clone())
            .collect();
        approvals.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        Ok(approvals)
    }

    /// Deliver a reviewer decision exactly once. With Redis, the decision is
    /// durable and visible to the Core instance holding the waiter.
    pub async fn decide(&self, id: &str, decision: Decision) -> Result<bool, String> {
        if self.store.is_shared() {
            let applied = self.store.decide_pending_approval(id, decision.as_str()).await?;
            if applied {
                self.deliver_local(id, decision);
            }
            return Ok(applied);
        }
        Ok(self.deliver_local(id, decision))
    }

    fn deliver_local(&self, id: &str, decision: Decision) -> bool {
        let entry = match self.inner.lock() {
            Ok(mut map) => map.remove(id),
            Err(_) => None,
        };
        match entry {
            Some(entry) => entry.tx.send(decision).is_ok(),
            None => false,
        }
    }

    /// Wait for a decision. In shared mode the waiter polls the shared status
    /// so decisions made through any Core replica are delivered here.
    pub async fn wait_for_decision(
        &self,
        id: &str,
        mut receiver: oneshot::Receiver<Decision>,
    ) -> Result<Option<Decision>, String> {
        if !self.store.is_shared() {
            return Ok(tokio::time::timeout(self.ttl, receiver)
                .await
                .ok()
                .and_then(Result::ok));
        }

        let deadline = tokio::time::Instant::now() + self.ttl;
        loop {
            match self.store.pending_approval_decision(id).await?.as_deref() {
                Some("approved") => {
                    self.remove_local(id);
                    return Ok(Some(Decision::Approved));
                }
                Some("denied") => {
                    self.remove_local(id);
                    return Ok(Some(Decision::Denied));
                }
                Some("pending") => {}
                None => {
                    self.remove_local(id);
                    return Ok(None);
                }
                Some(_) => return Err("approval store returned an invalid decision state".into()),
            }

            let now = tokio::time::Instant::now();
            if now >= deadline {
                self.remove_local(id);
                return Ok(None);
            }
            let remaining = deadline - now;
            tokio::select! {
                result = &mut receiver => {
                    self.remove_local(id);
                    return Ok(result.ok());
                }
                _ = tokio::time::sleep(remaining.min(Duration::from_millis(200))) => {}
            }
        }
    }

    fn remove_local(&self, id: &str) {
        if let Ok(mut map) = self.inner.lock() {
            map.remove(id);
        }
    }

    /// Expired records are removed from the local waiter map and the shared
    /// Redis index. Individual Redis records have their own TTL.
    pub async fn sweep_expired(&self) -> Result<(), String> {
        let now = chrono::Utc::now();
        if let Ok(mut map) = self.inner.lock() {
            map.retain(|_, entry| {
                chrono::DateTime::parse_from_rfc3339(&entry.info.expires_at)
                    .map(|expiry| expiry.with_timezone(&chrono::Utc) > now)
                    .unwrap_or(false)
            });
        } else {
            return Err("approval registry lock poisoned".into());
        }
        if self.store.is_shared() {
            self.store.prune_pending_approvals().await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn decision_is_delivered_once() {
        let reg = ApprovalRegistry::new(30, StateStore::new());
        let (pending, rx) = reg.register("t1", "db.write", "r1", Some(&json!({"x": 1}))).await.unwrap();
        assert!(reg.decide(&pending.id, Decision::Approved).await.unwrap());
        assert_eq!(reg.wait_for_decision(&pending.id, rx).await.unwrap(), Some(Decision::Approved));
        assert!(!reg.decide(&pending.id, Decision::Denied).await.unwrap());
    }

    #[tokio::test]
    async fn invocation_hash_binds_arguments_without_persisting_them() {
        let reg = ApprovalRegistry::new(30, StateStore::new());
        let (a, _rx_a) = reg.register("t", "tool", "r", Some(&json!({"amount": 1}))).await.unwrap();
        let (b, _rx_b) = reg.register("t", "tool", "r", Some(&json!({"amount": 2}))).await.unwrap();
        assert_ne!(a.invocation_hash, b.invocation_hash);
        let (c, _rx_c) = reg.register("t", "tool", "r", Some(&json!({"amount": 1}))).await.unwrap();
        assert_eq!(a.invocation_hash, c.invocation_hash);

        let encoded = serde_json::to_string(&a).unwrap();
        assert!(!encoded.contains("amount"));
        assert!(!encoded.contains("arguments"));
    }

    #[tokio::test]
    async fn list_is_sorted_by_creation() {
        let reg = ApprovalRegistry::new(30, StateStore::new());
        let _a = reg.register("t", "tool-a", "r", None).await.unwrap();
        tokio::time::sleep(Duration::from_millis(5)).await;
        let _b = reg.register("t", "tool-b", "r", None).await.unwrap();
        let listed = reg.list().await.unwrap();
        assert_eq!(listed.len(), 2);
        assert!(listed[0].created_at <= listed[1].created_at);
    }

    #[tokio::test]
    async fn expiry_unblocks_waiter_as_no_decision() {
        let reg = ApprovalRegistry::new(1, StateStore::new());
        let (pending, rx) = reg.register("t", "tool", "r", None).await.unwrap();
        assert_eq!(reg.wait_for_decision(&pending.id, rx).await.unwrap(), None);
    }

    #[tokio::test]
    async fn redis_decision_crosses_registry_instances_without_payload_storage() {
        let redis_url = match std::env::var("PLUMBER_TEST_REDIS_URL") {
            Ok(value) => value,
            Err(_) => return,
        };
        let one_store = StateStore::connect(&redis_url).await.unwrap();
        let two_store = StateStore::connect(&redis_url).await.unwrap();
        let one = ApprovalRegistry::new(30, one_store);
        let two = ApprovalRegistry::new(30, two_store);

        let (pending, receiver) = one.register(
            "tenant-a", "ledger.post", "approval-rule",
            Some(&json!({"amount": 120, "account": "private"})),
        ).await.unwrap();
        let listed = two.list().await.unwrap();
        let shared = listed.iter().find(|item| item.id == pending.id).unwrap();
        assert_eq!(shared.tenant, "tenant-a");
        assert!(!serde_json::to_string(shared).unwrap().contains("private"));

        assert!(two.decide(&pending.id, Decision::Approved).await.unwrap());
        assert_eq!(
            one.wait_for_decision(&pending.id, receiver).await.unwrap(),
            Some(Decision::Approved)
        );
        assert!(!one.decide(&pending.id, Decision::Denied).await.unwrap());
    }
}
