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
//! Bundle authentication: opt-in Ed25519 verification against a pinned,
//! 32-byte public key. Legacy SHA-256 digests remain available only as a
//! compatibility/integrity check when strict signature enforcement is off;
//! they are not considered proof of publisher identity.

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

/// Create the exact byte sequence signed by the policy publisher. JSON is
/// first converted to serde_json::Value, whose object keys are ordered
/// lexicographically by serde_json's default Map implementation.
fn signing_payload(bundle: &PolicyBundle) -> Result<Vec<u8>, String> {
    let canonical_rules = serde_json::to_vec(
        &serde_json::to_value(&bundle.rules).map_err(|e| e.to_string())?
    ).map_err(|e| e.to_string())?;
    let version = bundle.version.as_bytes();
    let mut payload = b"plumber-policy-bundle:v1\0".to_vec();
    payload.extend_from_slice(&(version.len() as u64).to_be_bytes());
    payload.extend_from_slice(version);
    payload.extend_from_slice(&(canonical_rules.len() as u64).to_be_bytes());
    payload.extend_from_slice(&canonical_rules);
    Ok(payload)
}

/// Validate the rule document and authenticate it when strict mode is enabled
/// or a pinned publisher key is configured. The signature format is
/// `ed25519:<128 lowercase/uppercase hex characters>`.
pub fn verify_bundle(
    bundle: &PolicyBundle,
    pinned_public_key_hex: Option<&str>,
    require_signed: bool,
) -> Result<(), String> {
    validate_rules(&bundle.rules)?;

    if let Some(public_key_hex) = pinned_public_key_hex {
        let public_key = hex::decode(public_key_hex)
            .map_err(|_| "pinned Ed25519 public key is not valid hex".to_string())?;
        if public_key.len() != 32 {
            return Err("pinned Ed25519 public key must be exactly 32 bytes".into());
        }
        let signature = bundle.signature.as_deref()
            .ok_or_else(|| "policy bundle has no Ed25519 signature".to_string())?;
        let signature_hex = signature.strip_prefix("ed25519:")
            .ok_or_else(|| "policy bundle signature must use the ed25519: prefix".to_string())?;
        let signature_bytes = hex::decode(signature_hex)
            .map_err(|_| "policy bundle Ed25519 signature is not valid hex".to_string())?;
        if signature_bytes.len() != 64 {
            return Err("policy bundle Ed25519 signature must be exactly 64 bytes".into());
        }
        let payload = signing_payload(bundle)?;
        ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, public_key)
            .verify(&payload, &signature_bytes)
            .map_err(|_| "policy bundle Ed25519 signature verification failed".to_string())?;
        return Ok(());
    }

    if require_signed {
        return Err("signed policy enforcement is enabled but no pinned public key is configured".into());
    }

    // Legacy compatibility mode: this digest detects accidental changes but
    // is not an authenticity guarantee because it is not signed by a secret.
    if let Some(signature) = &bundle.signature {
        if signature.starts_with("ed25519:") {
            return Err("an Ed25519 policy signature was supplied but no pinned public key is configured".into());
        }
        let mut hasher = Sha256::new();
        hasher.update(bundle.version.as_bytes());
        let rules_json = serde_json::to_string(&bundle.rules).map_err(|e| e.to_string())?;
        hasher.update(rules_json.as_bytes());
        let expected = hex::encode(hasher.finalize());
        if !signature.eq_ignore_ascii_case(&expected) {
            return Err("legacy policy bundle digest mismatch".into());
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


#[cfg(test)]
mod signature_tests {
    use super::*;
    use crate::config::{RuleAction, Rule};
    use ring::signature::{Ed25519KeyPair, KeyPair};

    fn test_bundle() -> PolicyBundle {
        PolicyBundle {
            version: "policy-v7".into(),
            rules: vec![Rule {
                name: "block-admin".into(),
                enabled: true,
                action: RuleAction::Block,
                fail_closed: None,
                path_prefix: Some("/admin".into()),
                tool: None,
                schema: Some(serde_json::json!({
                    "type": "object",
                    "properties": {"role": {"type": "string"}}
                })),
                max_requests: None,
                window_seconds: 60,
            }],
            signature: None,
        }
    }

    fn sign(bundle: &mut PolicyBundle, key_pair: &Ed25519KeyPair) {
        let payload = signing_payload(bundle).unwrap();
        bundle.signature = Some(format!("ed25519:{}", hex::encode(key_pair.sign(&payload).as_ref())));
    }

    fn key_pair() -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&[7u8; 32]).unwrap()
    }

    #[test]
    fn ed25519_signed_bundle_is_accepted_with_pinned_key() {
        let pair = key_pair();
        let mut bundle = test_bundle();
        sign(&mut bundle, &pair);
        let public_key = hex::encode(pair.public_key().as_ref());
        assert!(verify_bundle(&bundle, Some(&public_key), true).is_ok());
    }

    #[test]
    fn tampered_policy_is_rejected_by_ed25519_verification() {
        let pair = key_pair();
        let mut bundle = test_bundle();
        sign(&mut bundle, &pair);
        bundle.rules[0].path_prefix = Some("/public".into());
        let public_key = hex::encode(pair.public_key().as_ref());
        assert!(verify_bundle(&bundle, Some(&public_key), true)
            .unwrap_err().contains("verification failed"));
    }

    #[test]
    fn wrong_publisher_key_is_rejected() {
        let pair = key_pair();
        let mut bundle = test_bundle();
        sign(&mut bundle, &pair);
        let wrong_pair = Ed25519KeyPair::from_seed_unchecked(&[8u8; 32]).unwrap();
        let public_key = hex::encode(wrong_pair.public_key().as_ref());
        assert!(verify_bundle(&bundle, Some(&public_key), true).is_err());
    }

    #[test]
    fn required_signature_rejects_unsigned_bundle() {
        let bundle = test_bundle();
        let pair = key_pair();
        let public_key = hex::encode(pair.public_key().as_ref());
        assert!(verify_bundle(&bundle, Some(&public_key), true)
            .unwrap_err().contains("no Ed25519 signature"));
        assert!(verify_bundle(&bundle, None, true)
            .unwrap_err().contains("no pinned public key"));
    }

    #[test]
    fn legacy_digest_is_accepted_only_in_compatibility_mode() {
        let mut bundle = test_bundle();
        let mut hasher = Sha256::new();
        hasher.update(bundle.version.as_bytes());
        let rules_json = serde_json::to_string(&bundle.rules).unwrap();
        hasher.update(rules_json.as_bytes());
        bundle.signature = Some(hex::encode(hasher.finalize()));
        assert!(verify_bundle(&bundle, None, false).is_ok());
        assert!(verify_bundle(&bundle, None, true).is_err());
        assert!(verify_bundle(&bundle, Some(&"11".repeat(32)), false).is_err());
    }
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
                            match verify_bundle(
                                &bundle,
                                cfg.cloud_policy_public_key.as_deref(),
                                cfg.require_signed_policies,
                            ) {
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
                            if let Err(error) = approvals.decide(&d.id, decision).await {
                                tracing::warn!(%error, approval_id = %d.id, "could not apply remote approval decision");
                            }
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
