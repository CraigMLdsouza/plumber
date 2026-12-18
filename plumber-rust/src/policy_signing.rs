//! Canonical policy-bundle signing and verification shared by Core and the
//! offline policy publisher utility.
//!
//! V1 signatures remain verifiable with the legacy single pinned public key.
//! V2 signatures bind a key ID into the signed message so Core can trust an
//! overlapping key set during rotation without accepting key-ID substitution.

use crate::config::{validate_rules, Rule};
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyBundle {
    pub version: String,
    pub rules: Vec<Rule>,
    /// Signing-key identifier. Present on V2 bundles and covered by signature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_id: Option<String>,
    #[serde(default)]
    pub signature: Option<String>,
}

pub fn valid_key_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub fn signing_payload(bundle: &PolicyBundle) -> Result<Vec<u8>, String> {
    let canonical_rules = serde_json::to_vec(
        &serde_json::to_value(&bundle.rules).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let mut payload = if let Some(key_id) = bundle.key_id.as_deref() {
        if !valid_key_id(key_id) {
            return Err("policy key_id must be 1-64 ASCII letters, digits, '.', '_' or '-'".into());
        }
        let key_id = key_id.as_bytes();
        let mut bytes = b"plumber-policy-bundle:v2\0".to_vec();
        bytes.extend_from_slice(&(key_id.len() as u64).to_be_bytes());
        bytes.extend_from_slice(key_id);
        bytes
    } else {
        b"plumber-policy-bundle:v1\0".to_vec()
    };

    let version = bundle.version.as_bytes();
    payload.extend_from_slice(&(version.len() as u64).to_be_bytes());
    payload.extend_from_slice(version);
    payload.extend_from_slice(&(canonical_rules.len() as u64).to_be_bytes());
    payload.extend_from_slice(&canonical_rules);
    Ok(payload)
}

pub fn sign_bundle(
    bundle: &mut PolicyBundle,
    key_id: &str,
    key_pair: &Ed25519KeyPair,
) -> Result<(), String> {
    validate_rules(&bundle.rules)?;
    if !valid_key_id(key_id) {
        return Err("policy key_id must be 1-64 ASCII letters, digits, '.', '_' or '-'".into());
    }
    bundle.key_id = Some(key_id.to_string());
    let payload = signing_payload(bundle)?;
    bundle.signature = Some(format!(
        "ed25519:{}",
        hex::encode(key_pair.sign(&payload).as_ref())
    ));
    Ok(())
}

fn verify_ed25519(bundle: &PolicyBundle, public_key_hex: &str) -> Result<(), String> {
    let public_key = hex::decode(public_key_hex)
        .map_err(|_| "trusted Ed25519 public key is not valid hex".to_string())?;
    if public_key.len() != 32 {
        return Err("trusted Ed25519 public key must be exactly 32 bytes".into());
    }
    let signature = bundle
        .signature
        .as_deref()
        .ok_or_else(|| "policy bundle has no Ed25519 signature".to_string())?;
    let signature_hex = signature
        .strip_prefix("ed25519:")
        .ok_or_else(|| "policy bundle signature must use the ed25519: prefix".to_string())?;
    let signature_bytes = hex::decode(signature_hex)
        .map_err(|_| "policy bundle Ed25519 signature is not valid hex".to_string())?;
    if signature_bytes.len() != 64 {
        return Err("policy bundle Ed25519 signature must be exactly 64 bytes".into());
    }
    let payload = signing_payload(bundle)?;
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, public_key)
        .verify(&payload, &signature_bytes)
        .map_err(|_| "policy bundle Ed25519 signature verification failed".to_string())
}

pub fn verify_bundle(
    bundle: &PolicyBundle,
    pinned_public_key_hex: Option<&str>,
    trusted_keys: &HashMap<String, String>,
    require_signed: bool,
) -> Result<(), String> {
    validate_rules(&bundle.rules)?;

    if let Some(key_id) = bundle.key_id.as_deref() {
        if !valid_key_id(key_id) {
            return Err("policy bundle key_id is malformed".into());
        }
        let public_key = trusted_keys
            .get(key_id)
            .ok_or_else(|| format!("policy bundle uses untrusted signing key_id '{key_id}'"))?;
        return verify_ed25519(bundle, public_key);
    }

    if let Some(public_key) = pinned_public_key_hex {
        return verify_ed25519(bundle, public_key);
    }

    if require_signed || !trusted_keys.is_empty() {
        return Err(
            "signed policy enforcement requires a key_id and a matching trusted Ed25519 public key"
                .into(),
        );
    }

    if let Some(signature) = &bundle.signature {
        if signature.starts_with("ed25519:") {
            return Err(
                "an Ed25519 policy signature was supplied but no trusted public key is configured"
                    .into(),
            );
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuleAction;

    fn bundle() -> PolicyBundle {
        PolicyBundle {
            version: "policy-v8".into(),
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
            key_id: None,
            signature: None,
        }
    }

    fn pair(seed: u8) -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap()
    }

    #[test]
    fn v2_signed_bundle_verifies_from_keyring() {
        let old = pair(7);
        let mut document = bundle();
        sign_bundle(&mut document, "publisher-2026", &old).unwrap();
        let keys = HashMap::from([(
            "publisher-2026".to_string(),
            hex::encode(old.public_key().as_ref()),
        )]);
        assert!(verify_bundle(&document, None, &keys, true).is_ok());
    }

    #[test]
    fn overlapping_keyring_supports_rotation_then_revocation() {
        let old = pair(7);
        let new = pair(8);
        let mut old_bundle = bundle();
        sign_bundle(&mut old_bundle, "publisher-2026", &old).unwrap();
        let mut new_bundle = bundle();
        sign_bundle(&mut new_bundle, "publisher-2027", &new).unwrap();

        let overlap = HashMap::from([
            ("publisher-2026".to_string(), hex::encode(old.public_key().as_ref())),
            ("publisher-2027".to_string(), hex::encode(new.public_key().as_ref())),
        ]);
        assert!(verify_bundle(&old_bundle, None, &overlap, true).is_ok());
        assert!(verify_bundle(&new_bundle, None, &overlap, true).is_ok());

        let after_revocation = HashMap::from([(
            "publisher-2027".to_string(),
            hex::encode(new.public_key().as_ref()),
        )]);
        assert!(verify_bundle(&old_bundle, None, &after_revocation, true).is_err());
        assert!(verify_bundle(&new_bundle, None, &after_revocation, true).is_ok());
    }

    #[test]
    fn v2_signature_binds_the_key_id() {
        let signer = pair(7);
        let other = pair(8);
        let mut document = bundle();
        sign_bundle(&mut document, "publisher-a", &signer).unwrap();
        document.key_id = Some("publisher-b".into());
        let keys = HashMap::from([(
            "publisher-b".to_string(),
            hex::encode(other.public_key().as_ref()),
        )]);
        assert!(verify_bundle(&document, None, &keys, true)
            .unwrap_err()
            .contains("verification failed"));
    }

    #[test]
    fn keyring_rejects_unsigned_or_v1_bundle_without_legacy_pin() {
        let document = bundle();
        let keys = HashMap::from([("active".to_string(), "11".repeat(32))]);
        assert!(verify_bundle(&document, None, &keys, false).is_err());
        assert!(verify_bundle(&document, None, &HashMap::new(), true).is_err());
    }

    #[test]
    fn v1_bundle_remains_verifiable_with_single_pinned_key() {
        let signer = pair(7);
        let mut document = bundle();
        let payload = signing_payload(&document).unwrap();
        document.signature = Some(format!(
            "ed25519:{}",
            hex::encode(signer.sign(&payload).as_ref())
        ));
        let public_key = hex::encode(signer.public_key().as_ref());
        assert!(verify_bundle(&document, Some(&public_key), &HashMap::new(), true).is_ok());
    }

    #[test]
    fn legacy_digest_is_accepted_only_without_strict_or_keyring_mode() {
        let mut document = bundle();
        let mut hasher = Sha256::new();
        hasher.update(document.version.as_bytes());
        let rules_json = serde_json::to_string(&document.rules).unwrap();
        hasher.update(rules_json.as_bytes());
        document.signature = Some(hex::encode(hasher.finalize()));
        assert!(verify_bundle(&document, None, &HashMap::new(), false).is_ok());
        assert!(verify_bundle(&document, None, &HashMap::new(), true).is_err());
        assert!(verify_bundle(
            &document,
            None,
            &HashMap::from([("active".to_string(), "11".repeat(32))]),
            false
        ).is_err());
    }

    #[test]
    fn key_ids_are_bounded_and_config_safe() {
        assert!(valid_key_id("publisher_2027.01"));
        assert!(!valid_key_id(""));
        assert!(!valid_key_id("../publisher"));
        assert!(!valid_key_id(&"a".repeat(65)));
    }
}
