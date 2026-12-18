//! Signed tenant identity for trusted multi-tenant ingress.
//!
//! The ingress signs a short-lived tenant assertion with Ed25519. Core stores
//! only the pinned public key; the private signing key remains at the trusted
//! ingress. Core verifies the signature and reserves the nonce in shared state
//! before using the tenant for policy enforcement.

use crate::state::StateStore;
use axum::http::HeaderMap;
use std::time::Duration;

const TENANT_HEADER: &str = "x-plumber-tenant-id";
const TIMESTAMP_HEADER: &str = "x-plumber-tenant-timestamp";
const NONCE_HEADER: &str = "x-plumber-tenant-nonce";
const SIGNATURE_HEADER: &str = "x-plumber-tenant-signature";

#[derive(Debug, PartialEq, Eq)]
pub enum TenantIdentityError {
    Unauthorized,
    Replay,
    BackendUnavailable,
}

fn canonical_message(tenant: &str, timestamp: i64, nonce: &str) -> Vec<u8> {
    let tenant_bytes = tenant.as_bytes();
    let nonce_bytes = nonce.as_bytes();
    let mut message = b"plumber-tenant-identity:v1\0".to_vec();
    message.extend_from_slice(&(tenant_bytes.len() as u64).to_be_bytes());
    message.extend_from_slice(tenant_bytes);
    message.extend_from_slice(&timestamp.to_be_bytes());
    message.extend_from_slice(&(nonce_bytes.len() as u64).to_be_bytes());
    message.extend_from_slice(nonce_bytes);
    message
}

fn valid_tenant_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':')
        })
}

fn valid_nonce(value: &str) -> bool {
    (16..=128).contains(&value.len())
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')
        })
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Result<&'a str, TenantIdentityError> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .ok_or(TenantIdentityError::Unauthorized)
}

pub async fn authenticate(
    headers: &HeaderMap,
    pinned_public_key_hex: &str,
    max_skew_seconds: u64,
    store: &StateStore,
) -> Result<String, TenantIdentityError> {
    let tenant = header(headers, TENANT_HEADER)?;
    let timestamp_text = header(headers, TIMESTAMP_HEADER)?;
    let nonce = header(headers, NONCE_HEADER)?;
    let signature_hex = header(headers, SIGNATURE_HEADER)?;

    if !valid_tenant_id(tenant) || !valid_nonce(nonce) {
        return Err(TenantIdentityError::Unauthorized);
    }

    let timestamp = timestamp_text
        .parse::<i64>()
        .map_err(|_| TenantIdentityError::Unauthorized)?;
    let now = chrono::Utc::now().timestamp();
    if timestamp <= 0 || now.abs_diff(timestamp) > max_skew_seconds {
        return Err(TenantIdentityError::Unauthorized);
    }

    let public_key = hex::decode(pinned_public_key_hex)
        .map_err(|_| TenantIdentityError::Unauthorized)?;
    if public_key.len() != 32 {
        return Err(TenantIdentityError::Unauthorized);
    }
    let signature = hex::decode(signature_hex)
        .map_err(|_| TenantIdentityError::Unauthorized)?;
    if signature.len() != 64 {
        return Err(TenantIdentityError::Unauthorized);
    }

    let message = canonical_message(tenant, timestamp, nonce);
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, public_key)
        .verify(&message, &signature)
        .map_err(|_| TenantIdentityError::Unauthorized)?;

    // A token can be accepted from (issued_at - skew) through
    // (issued_at + skew). Retain the nonce for that full window plus margin.
    let ttl = Duration::from_secs(max_skew_seconds.saturating_mul(2).saturating_add(5));
    match store.remember_tenant_nonce(tenant, nonce, ttl).await {
        Ok(true) => Ok(tenant.to_string()),
        Ok(false) => Err(TenantIdentityError::Replay),
        Err(_) => Err(TenantIdentityError::BackendUnavailable),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use std::time::Duration;

    fn key_pair(seed: u8) -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap()
    }

    fn signed_headers(pair: &Ed25519KeyPair, tenant: &str, timestamp: i64, nonce: &str) -> HeaderMap {
        let signature = pair.sign(&canonical_message(tenant, timestamp, nonce));
        let mut headers = HeaderMap::new();
        headers.insert(TENANT_HEADER, HeaderValue::from_str(tenant).unwrap());
        headers.insert(TIMESTAMP_HEADER, HeaderValue::from_str(&timestamp.to_string()).unwrap());
        headers.insert(NONCE_HEADER, HeaderValue::from_str(nonce).unwrap());
        headers.insert(SIGNATURE_HEADER, HeaderValue::from_str(&hex::encode(signature.as_ref())).unwrap());
        headers
    }

    fn public_key(pair: &Ed25519KeyPair) -> String {
        hex::encode(pair.public_key().as_ref())
    }

    #[tokio::test]
    async fn accepts_valid_signed_identity_once() {
        let pair = key_pair(7);
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let headers = signed_headers(&pair, "tenant-acme", chrono::Utc::now().timestamp(), &nonce);
        let store = StateStore::new();
        let public = public_key(&pair);
        assert_eq!(
            authenticate(&headers, &public, 60, &store).await.unwrap(),
            "tenant-acme"
        );
        assert_eq!(
            authenticate(&headers, &public, 60, &store).await.unwrap_err(),
            TenantIdentityError::Replay
        );
    }

    #[tokio::test]
    async fn rejects_tampered_signature_and_wrong_publisher_key() {
        let pair = key_pair(7);
        let wrong_pair = key_pair(8);
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let mut headers = signed_headers(
            &pair,
            "tenant-acme",
            chrono::Utc::now().timestamp(),
            &nonce,
        );
        headers.insert(SIGNATURE_HEADER, HeaderValue::from_static("00"));
        assert_eq!(
            authenticate(&headers, &public_key(&pair), 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );

        let headers = signed_headers(
            &pair,
            "tenant-acme",
            chrono::Utc::now().timestamp(),
            &format!("nonce-{}", uuid::Uuid::new_v4()),
        );
        assert_eq!(
            authenticate(&headers, &public_key(&wrong_pair), 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
    }

    #[tokio::test]
    async fn rejects_expired_and_malformed_assertions() {
        let pair = key_pair(7);
        let public = public_key(&pair);
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let stale = signed_headers(&pair, "tenant-acme", chrono::Utc::now().timestamp() - 120, &nonce);
        assert_eq!(
            authenticate(&stale, &public, 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
        let invalid_tenant = signed_headers(
            &pair,
            "tenant with spaces",
            chrono::Utc::now().timestamp(),
            &format!("nonce-{}", uuid::Uuid::new_v4()),
        );
        assert_eq!(
            authenticate(&invalid_tenant, &public, 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
    }

    #[tokio::test]
    async fn ignores_untrusted_legacy_tenant_header_when_signed_mode_is_used() {
        let pair = key_pair(7);
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let mut headers = signed_headers(
            &pair,
            "tenant-authenticated",
            chrono::Utc::now().timestamp(),
            &nonce,
        );
        headers.insert("x-tenant-id", HeaderValue::from_static("tenant-spoofed"));
        assert_eq!(
            authenticate(&headers, &public_key(&pair), 60, &StateStore::new()).await.unwrap(),
            "tenant-authenticated"
        );
    }

    #[tokio::test]
    async fn nonce_expires_after_validity_window() {
        let pair = key_pair(7);
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let headers = signed_headers(
            &pair,
            "tenant-acme",
            chrono::Utc::now().timestamp(),
            &nonce,
        );
        let public = public_key(&pair);
        let store = StateStore::new();
        assert!(authenticate(&headers, &public, 1, &store).await.is_ok());
        assert_eq!(
            authenticate(&headers, &public, 1, &store).await.unwrap_err(),
            TenantIdentityError::Replay
        );
        tokio::time::sleep(Duration::from_secs(8)).await;
        // The timestamp itself is stale now, so the same assertion remains rejected.
        assert_eq!(
            authenticate(&headers, &public, 1, &store).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
    }
}
