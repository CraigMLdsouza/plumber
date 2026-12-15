//! Outbound control-plane sync agent (PRD FR-4).
//!
//! Optional: when `cloud_url` is unset the node is fully local (Community
//! mode). When set, the node polls for signed policy bundles, applies them
//! to the live rule set with zero-downtime hot reload (swap under RwLock —
//! in-flight requests keep the snapshot they started with), and pushes
//! batched metadata-only telemetry + heartbeats.
//!
//! Transport: HTTPS with optional mTLS (`cloud_client_cert_pem` /
//! `cloud_client_key_pem`, verified against `cloud_ca_pem`). Deliberately
//! outbound-only — Plumber Cloud never dials into a customer VPC, and
//! payloads never leave the node.
//!
//! Bundle signatures: if a bundle carries `signature`, it must be the hex
//! SHA-256 of its canonical policy JSON (integrity check). Full Cosign/
//! Sigstore verification of policy bundles is a follow-up; binary provenance
//! is handled by the release pipeline (`.github/workflows/release.yml`).

use crate::audit::{AuditEvent, AuditLog};
use crate::config::{validate_rules, Config, Rule};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock as TokioRwLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyBundle {
    pub version: String,
    pub rules: Vec<Rule>,
    #[serde(default)]
    pub signature: Option<String>,
}

#[derive(Debug, Serialize)]
struct Heartbeat {
    node_id: String,
    version: String,
    ts: String,
    // Non-sensitive operational signal for the LimeKey upsell hooks (FR-7):
    // how many distinct credential fingerprints this node has seen in the
    // Authorization header. The keys themselves are never sent.
    distinct_upstream_credentials: usize,
    credential_failures: usize,
}

#[derive(Debug, Serialize)]
struct TelemetryBatch {
    node_id: String,
    events: Vec<AuditEvent>,
}

#[derive(Debug, Deserialize)]
struct DecisionsPage {
    #[serde(default)]
    decisions: Vec<RemoteDecision>,
}

#[derive(Debug, Deserialize)]
struct RemoteDecision {
    id: String,
    decision: String, // "approved" | "denied"
}

pub fn verify_bundle(bundle: &PolicyBundle) -> Result<(), String> {
    validate_rules(&bundle.rules)?;
    if let Some(sig) = &bundle.signature {
        let mut hasher = Sha256::new();
        hasher.update(bundle.version.as_bytes());
        let rules_json = serde_json::to_string(&bundle.rules).map_err(|e| e.to_string())?;
        hasher.update(rules_json.as_bytes());
        let expected = hex::encode(hasher.finalize());
        if !sig.eq_ignore_ascii_case(&expected) {
            return Err("policy bundle signature mismatch".into());
        }
    }
    Ok(())
}

fn build_client(cfg: &Config) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .user_agent("plumber-core");
    if let (Some(cert), Some(key)) = (&cfg.cloud_client_cert_pem, &cfg.cloud_client_key_pem) {
        let cert_pem = std::fs::read(cert).map_err(|e| format!("read client cert: {e}"))?;
        let key_pem = std::fs::read(key).map_err(|e| format!("read client key: {e}"))?;
        let identity = reqwest::Identity::from_pem(&[cert_pem, key_pem].concat())
            .map_err(|e| format!("client identity: {e}"))?;
        builder = builder.identity(identity);
    }
    if let Some(ca) = &cfg.cloud_ca_pem {
        let ca_pem = std::fs::read(ca).map_err(|e| format!("read CA: {e}"))?;
        let cert = reqwest::Certificate::from_pem(&ca_pem).map_err(|e| format!("CA cert: {e}"))?;
        builder = builder.add_root_certificate(cert);
    }
    builder.build().map_err(|e| format!("http client: {e}"))
}

/// Spawn the sync loop. Runs until the process exits; failures are logged
/// and retried — the node keeps serving traffic from cached policies while
/// disconnected (PRD availability requirement).
pub fn spawn_sync_agent(
    cfg: Config,
    live_rules: Arc<TokioRwLock<Vec<Rule>>>,
    audit: AuditLog,
    approvals: Arc<crate::hitl::ApprovalRegistry>,
    credential_stats: Arc<crate::proxy::CredentialStats>,
) {
    let Some(cloud_url) = cfg.cloud_url.clone() else {
        tracing::info!("cloud sync disabled — local/community mode");
        return;
    };
    let base = cloud_url.trim_end_matches('/').to_string();
    let client = match build_client(&cfg) {
        Ok(c) => c,
        Err(e) => {
            tracing::error!(error = %e, "cloud sync disabled: invalid TLS configuration");
            return;
        }
    };
    let node_id = cfg.resolved_node_id();
    let token = cfg.cloud_node_token.clone();
    let poll = Duration::from_secs(cfg.cloud_poll_seconds.max(1));
    let mut applied_version = "local".to_string();
    let mut heartbeat_tick = 0u32;

    tokio::spawn(async move {
        loop {
            // 1) Pull policy bundle → hot reload.
            let mut req = client.get(format!("{base}/api/v1/policy-bundle"));
            if let Some(t) = &token {
                req = req.bearer_auth(t);
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    if let Ok(bundle) = resp.json::<PolicyBundle>().await {
                        if bundle.version != applied_version {
                            match verify_bundle(&bundle) {
                                Ok(()) => {
                                    let n = bundle.rules.len();
                                    *live_rules.write().await = bundle.rules;
                                    applied_version = bundle.version.clone();
                                    tracing::info!(version = %applied_version, rules = n, "policy bundle applied (hot reload)");
                                }
                                Err(e) => tracing::warn!(error = %e, "rejecting policy bundle"),
                            }
                        }
                    }
                }
                Ok(resp) => tracing::warn!(status = %resp.status(), "policy pull failed"),
                Err(e) => tracing::warn!(error = %e, "policy pull unreachable — serving from cached policies"),
            }

            // 2) Pull remote HITL decisions (cloud UI → node).
            let mut req = client.get(format!("{base}/api/v1/approvals/decisions"));
            if let Some(t) = &token {
                req = req.bearer_auth(t);
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(page) = resp.json::<DecisionsPage>().await {
                        for d in page.decisions {
                            let decision = if d.decision == "approved" {
                                crate::hitl::Decision::Approved
                            } else {
                                crate::hitl::Decision::Denied
                            };
                            approvals.decide(&d.id, decision);
                        }
                    }
                }
            }

            // 3) Push batched metadata telemetry (never payloads).
            let events = audit.drain();
            if !events.is_empty() {
                let batch = TelemetryBatch {
                    node_id: node_id.clone(),
                    events: events.clone(),
                };
                let mut req = client.post(format!("{base}/api/v1/telemetry")).json(&batch);
                if let Some(t) = &token {
                    req = req.bearer_auth(t);
                }
                let mut delivered = false;
                match req.send().await {
                    Ok(resp) if resp.status().is_success() => {
                        delivered = true;
                    }
                    Ok(resp) => {
                        tracing::warn!(status = %resp.status(), "telemetry push failed (will retry next cycle)");
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "telemetry push failed (will retry next cycle)");
                    }
                }
                if !delivered {
                    audit.requeue(events);
                }
            }

            // 4) Heartbeat every cycle (cheap liveness + FR-7 signals).
            heartbeat_tick += 1;
            if heartbeat_tick % 4 == 1 {
                let hb = Heartbeat {
                    node_id: node_id.clone(),
                    version: applied_version.clone(),
                    ts: chrono::Utc::now().to_rfc3339(),
                    distinct_upstream_credentials: credential_stats.distinct(),
                    credential_failures: credential_stats.failures(),
                };
                let mut req = client.post(format!("{base}/api/v1/heartbeats")).json(&hb);
                if let Some(t) = &token {
                    req = req.bearer_auth(t);
                }
                let _ = req.send().await;
            }

            // 5) Expire stale approvals so receivers unblock as denied.
            approvals.sweep_expired();

            tokio::time::sleep(poll).await;
        }
    });
}
