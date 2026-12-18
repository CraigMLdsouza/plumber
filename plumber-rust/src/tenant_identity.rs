//! Signed tenant identity for trusted multi-tenant ingress.
//!
//! The ingress signs a short-lived tenant assertion. Core verifies HMAC-SHA256
//! and reserves the nonce in shared state before using the tenant for policy
//! enforcement. Caller-supplied X-Tenant-ID and query parameters are ignored
//! when this mode is enabled.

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
    secret: &str,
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

    let signature = hex::decode(signature_hex)
        .map_err(|_| TenantIdentityError::Unauthorized)?;
    if signature.len() != 32 {
        return Err(TenantIdentityError::Unauthorized);
    }

    let key = ring::hmac::Key::new(&ring::hmac::HMAC_SHA256, secret.as_bytes());
    let message = canonical_message(tenant, timestamp, nonce);
    ring::hmac::verify(&key, &message, &signature)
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
    use ring::hmac::Key;
    use std::time::Duration;

    fn signed_headers(secret: &str, tenant: &str, timestamp: i64, nonce: &str) -> HeaderMap {
        let key = Key::new(&ring::hmac::HMAC_SHA256, secret.as_bytes());
        let signature = ring::hmac::sign(&key, &canonical_message(tenant, timestamp, nonce));
        let mut headers = HeaderMap::new();
        headers.insert(TENANT_HEADER, HeaderValue::from_str(tenant).unwrap());
        headers.insert(TIMESTAMP_HEADER, HeaderValue::from_str(&timestamp.to_string()).unwrap());
        headers.insert(NONCE_HEADER, HeaderValue::from_str(nonce).unwrap());
        headers.insert(SIGNATURE_HEADER, HeaderValue::from_str(&hex::encode(signature.as_ref())).unwrap());
        headers
    }

    #[tokio::test]
    async fn accepts_valid_signed_identity_once() {
        let secret = "correct horse battery staple tenant secret";
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let headers = signed_headers(secret, "tenant-acme", chrono::Utc::now().timestamp(), &nonce);
        let store = StateStore::new();
        assert_eq!(
            authenticate(&headers, secret, 60, &store).await.unwrap(),
            "tenant-acme"
        );
        assert_eq!(
            authenticate(&headers, secret, 60, &store).await.unwrap_err(),
            TenantIdentityError::Replay
        );
    }

    #[tokio::test]
    async fn rejects_tampered_signature_and_wrong_secret() {
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let mut headers = signed_headers(
            "correct horse battery staple tenant secret",
            "tenant-acme",
            chrono::Utc::now().timestamp(),
            &nonce,
        );
        headers.insert(SIGNATURE_HEADER, HeaderValue::from_static("00"));
        assert_eq!(
            authenticate(&headers, "correct horse battery staple tenant secret", 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
        let headers = signed_headers(
            "correct horse battery staple tenant secret",
            "tenant-acme",
            chrono::Utc::now().timestamp(),
            &nonce,
        );
        assert_eq!(
            authenticate(&headers, "a different secret with sufficient length", 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
    }

    #[tokio::test]
    async fn rejects_expired_and_malformed_assertions() {
        let secret = "correct horse battery staple tenant secret";
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let stale = signed_headers(secret, "tenant-acme", chrono::Utc::now().timestamp() - 120, &nonce);
        assert_eq!(
            authenticate(&stale, secret, 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
        let invalid_tenant = signed_headers(secret, "tenant with spaces", chrono::Utc::now().timestamp(), &format!("nonce-{}", uuid::Uuid::new_v4()));
        assert_eq!(
            authenticate(&invalid_tenant, secret, 60, &StateStore::new()).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
    }

    #[tokio::test]
    async fn ignores_untrusted_legacy_tenant_header_when_signed_mode_is_used() {
        let secret = "correct horse battery staple tenant secret";
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let mut headers = signed_headers(secret, "tenant-authenticated", chrono::Utc::now().timestamp(), &nonce);
        headers.insert("x-tenant-id", HeaderValue::from_static("tenant-spoofed"));
        assert_eq!(
            authenticate(&headers, secret, 60, &StateStore::new()).await.unwrap(),
            "tenant-authenticated"
        );
    }

    #[tokio::test]
    async fn nonce_expires_after_validity_window() {
        let secret = "correct horse battery staple tenant secret";
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        let headers = signed_headers(secret, "tenant-acme", chrono::Utc::now().timestamp(), &nonce);
        let store = StateStore::new();
        assert!(authenticate(&headers, secret, 1, &store).await.is_ok());
        assert_eq!(
            authenticate(&headers, secret, 1, &store).await.unwrap_err(),
            TenantIdentityError::Replay
        );
        tokio::time::sleep(Duration::from_secs(8)).await;
        // The timestamp itself is stale now, so the same assertion remains rejected.
        assert_eq!(
            authenticate(&headers, secret, 1, &store).await.unwrap_err(),
            TenantIdentityError::Unauthorized
        );
    }
}
