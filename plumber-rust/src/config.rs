//! Plumber Core configuration (YAML file + CLI overrides).
//!
//! Zero-friction by design (PRD §4.1): no license check, no API key, no
//! phone-home. Everything is driven by this local config file.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub fn default_true() -> bool {
    true
}
pub fn default_window() -> u64 {
    60
}
pub fn default_listen() -> String {
    "127.0.0.1:8080".to_string()
}
pub fn default_poll() -> u64 {
    15
}
pub fn default_hitl_ttl() -> u64 {
    300
}
pub fn default_tenant_identity_skew() -> u64 {
    60
}
pub fn default_max_body() -> usize {
    1_048_576
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Bind address, e.g. "0.0.0.0:8080".
    #[serde(default = "default_listen")]
    pub listen: String,
    /// Default upstream base URL. Used when no explicit route matches.
    #[serde(default)]
    pub upstream_url: String,
    /// Explicit path-prefix routes for multi-provider / multi-service deployments.
    /// A route's destination is static configuration; request data never selects a host.
    #[serde(default)]
    pub upstream_routes: Vec<UpstreamRoute>,
    /// Global default when a rule does not set its own fail_closed.
    #[serde(default = "default_true")]
    pub fail_closed: bool,
    /// Global per-tenant request cap per minute. 0 = unlimited.
    #[serde(default)]
    pub rate_limit_per_minute: usize,
    /// Reject request bodies larger than this (fault isolation, PRD §4.1).
    #[serde(default = "default_max_body")]
    pub max_body_bytes: usize,
    /// Node identity used in audit events / cloud heartbeats.
    #[serde(default)]
    pub node_id: String,
    /// Where to append metadata-only audit events (JSON lines).
    #[serde(default)]
    pub audit_path: Option<String>,
    /// Plumber Cloud base URL. None = fully local/community mode.
    #[serde(default)]
    pub cloud_url: Option<String>,
    /// Pinned Ed25519 public key (32-byte hex) used to authenticate policy bundles.
    #[serde(default)]
    pub cloud_policy_public_key: Option<String>,
    /// Trusted Ed25519 public keys keyed by publisher key ID (JSON or YAML map).
    /// Multiple entries permit a staged rotation with old and new keys trusted at once.
    #[serde(default)]
    pub cloud_policy_public_keys: HashMap<String, String>,
    /// Reject unsigned or non-Ed25519 policy bundles from Plumber Cloud.
    #[serde(default)]
    pub require_signed_policies: bool,
    /// Redis/Valkey URL for shared rate-limit and stateful-rule coordination.
    /// Use rediss:// in production so credentials and counters are encrypted in transit.
    #[serde(default)]
    pub redis_url: Option<String>,
    /// Refuse startup unless a shared state backend is configured. Set this on
    /// multi-replica production fleets that depend on shared enforcement state.
    #[serde(default)]
    pub shared_state_required: bool,
    /// Require Ed25519-signed tenant identity assertions instead of trusting
    /// caller-supplied X-Tenant-ID or ?tenant= values.
    #[serde(default)]
    pub tenant_identity_required: bool,
    /// Pinned Ed25519 public key (32-byte hex) used to verify signed tenant assertions.
    /// The corresponding private signing key stays at the trusted ingress.
    #[serde(default)]
    pub tenant_identity_public_key: Option<String>,
    /// Maximum age/future skew accepted for a signed tenant identity.
    #[serde(default = "default_tenant_identity_skew")]
    pub tenant_identity_max_skew_seconds: u64,
    #[serde(default = "default_poll")]
    pub cloud_poll_seconds: u64,
    /// Bearer token issued by Plumber Cloud for this node (sync agent).
    #[serde(default)]
    pub cloud_node_token: Option<String>,
    /// Optional mTLS client certificate PEM *file* path for the sync agent.
    #[serde(default)]
    pub cloud_client_cert_pem: Option<String>,
    /// Optional mTLS client key PEM *file* path for the sync agent.
    #[serde(default)]
    pub cloud_client_key_pem: Option<String>,
    /// Optional CA PEM *file* path to verify the cloud endpoint.
    #[serde(default)]
    pub cloud_ca_pem: Option<String>,
    /// How long human-in-the-loop approvals stay pending.
    #[serde(default = "default_hitl_ttl")]
    pub hitl_ttl_seconds: u64,
    /// Bearer token required by `/admin/*` routes.
    ///
    /// * `Some(token)`  — admin API enabled; requests must send `X-Admin-Token`.
    /// * `None`         — admin API disabled (403) unless explicitly opted out
    ///                    of auth for local development with `admin_allow_unauthenticated`.
    ///
    /// Prefer the `PLUMBER_ADMIN_TOKEN` environment variable over the config file.
    #[serde(default)]
    pub admin_token: Option<String>,
    /// Development escape hatch: expose `/admin/*` without a token.
    /// Intended ONLY for local development; logs a loud warning at startup.
    #[serde(default)]
    pub admin_allow_unauthenticated: bool,
    /// Webhook notified (metadata only, never payloads) on approval requests.
    #[serde(default)]
    pub hitl_webhook_url: Option<String>,
    #[serde(default)]
    pub rules: Vec<Rule>,
}

/// A statically configured upstream selected by the incoming request path.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UpstreamRoute {
    /// Unique operator-defined route identifier.
    pub name: String,
    /// Absolute path prefix, matched on path-segment boundaries.
    pub path_prefix: String,
    /// HTTP(S) origin or base path to which matching requests are forwarded.
    pub upstream_url: String,
    /// Remove path_prefix before forwarding (useful for /openai/v1 -> /v1).
    #[serde(default)]
    pub strip_prefix: bool,
}

impl UpstreamRoute {
    pub fn matches(&self, path: &str) -> bool {
        let prefix = self.path_prefix.trim_end_matches('/');
        if prefix.is_empty() || prefix == "/" {
            return path.starts_with('/');
        }
        path == prefix
            || path
                .strip_prefix(prefix)
                .is_some_and(|remaining| remaining.starts_with('/'))
    }
}

/// Validate the explicit route table before the server starts.
pub fn validate_upstream_routes(routes: &[UpstreamRoute]) -> Result<(), String> {
    let mut names = HashSet::new();
    let mut prefixes = HashSet::new();
    for route in routes {
        if route.name.trim().is_empty() || !names.insert(route.name.as_str()) {
            return Err(format!("upstream route name must be non-empty and unique: '{}'", route.name));
        }
        let prefix = route.path_prefix.trim_end_matches('/');
        let prefix = if prefix.is_empty() { "/" } else { prefix };
        if !prefix.starts_with('/') || prefix.contains('?') || prefix.contains('#') || prefix.contains(char::is_whitespace) {
            return Err(format!("upstream route '{}' path_prefix must be an absolute path without query, fragment or whitespace", route.name));
        }
        if !prefixes.insert(prefix) {
            return Err(format!("duplicate upstream route path_prefix '{}'", prefix));
        }
        let parsed = url::Url::parse(&route.upstream_url)
            .map_err(|_| format!("upstream route '{}' has an invalid upstream_url", route.name))?;
        if !matches!(parsed.scheme(), "http" | "https")
            || parsed.host_str().is_none()
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
        {
            return Err(format!("upstream route '{}' upstream_url must be an http(s) URL with a host and no embedded credentials, query or fragment", route.name));
        }
    }
    Ok(())
}

impl Default for Config {
    fn default() -> Self {
        Config {
            listen: default_listen(),
            upstream_url: String::new(),
            upstream_routes: Vec::new(),
            fail_closed: true,
            rate_limit_per_minute: 0,
            max_body_bytes: default_max_body(),
            node_id: String::new(),
            audit_path: None,
            cloud_url: None,
            cloud_policy_public_key: None,
            cloud_policy_public_keys: HashMap::new(),
            require_signed_policies: false,
            redis_url: None,
            shared_state_required: false,
            tenant_identity_required: false,
            tenant_identity_public_key: None,
            tenant_identity_max_skew_seconds: default_tenant_identity_skew(),
            cloud_poll_seconds: default_poll(),
            cloud_node_token: None,
            cloud_client_cert_pem: None,
            cloud_client_key_pem: None,
            cloud_ca_pem: None,
            hitl_ttl_seconds: default_hitl_ttl(),
            admin_token: None,
            admin_allow_unauthenticated: false,
            hitl_webhook_url: None,
            rules: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuleAction {
    #[default]
    Allow,
    Block,
    RequireApproval,
}

impl RuleAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            RuleAction::Allow => "allow",
            RuleAction::Block => "block",
            RuleAction::RequireApproval => "require-approval",
        }
    }
}

/// One policy rule. A rule *matches* when its optional `path_prefix` and
/// optional MCP `tool` selectors both match the request. On a match its
/// constraints (JSON schema and/or stateful `max_requests`) are evaluated:
///
/// * `allow`             — violation blocks only if fail-closed, else flagged.
/// * `block`             — violation blocks (fail-open flags instead). A block
///                         rule with no constraints blocks every match.
/// * `require-approval`  — every match is paused for human-in-the-loop (§FR-6).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Rule {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub action: RuleAction,
    /// Per-rule override of the global fail-open/fail-closed mode (FR-2).
    #[serde(default)]
    pub fail_closed: Option<bool>,
    #[serde(default)]
    pub path_prefix: Option<String>,
    /// MCP tool name to match ("*" = any tool). None = any request.
    #[serde(default)]
    pub tool: Option<String>,
    /// JSON Schema (supported subset, see schema.rs) applied to MCP tool
    /// arguments, or to the whole JSON body for plain HTTP requests.
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
    /// Stateful cap: max matching requests per tenant per window (FR-2).
    #[serde(default)]
    pub max_requests: Option<usize>,
    #[serde(default = "default_window")]
    pub window_seconds: u64,
}

impl Rule {
    pub fn matches(&self, path: &str, tool: Option<&str>) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(prefix) = &self.path_prefix {
            let prefix = prefix.trim_end_matches('/');
            let matches = prefix.is_empty()
                || prefix == "/"
                || path == prefix
                || path.strip_prefix(prefix).is_some_and(|remaining| remaining.starts_with('/'));
            if !matches {
                return false;
            }
        }
        if let Some(wanted) = &self.tool {
            match tool {
                Some(actual) if wanted == "*" || wanted == actual => {}
                _ => return false,
            }
        }
        true
    }

    pub fn has_constraints(&self) -> bool {
        self.schema.is_some() || self.max_requests.is_some()
    }

    pub fn effective_fail_closed(&self, global: bool) -> bool {
        self.fail_closed.unwrap_or(global)
    }
}

/// Validate a rule set (local config and cloud-pushed bundles alike).
#[allow(clippy::too_many_arguments)]
pub fn validate_rules(rules: &[Rule]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for rule in rules {
        if rule.name.trim().is_empty() {
            return Err("rule name must not be empty".into());
        }
        if !seen.insert(rule.name.clone()) {
            return Err(format!("duplicate rule name '{}'", rule.name));
        }
        if let Some(limit) = rule.max_requests {
            if limit == 0 {
                return Err(format!(
                    "rule '{}': max_requests must be > 0 (omit it for no cap)",
                    rule.name
                ));
            }
            if rule.window_seconds == 0 {
                return Err(format!(
                    "rule '{}': window_seconds must be > 0 when max_requests is set",
                    rule.name
                ));
            }
        }
        if let Some(schema) = &rule.schema {
            if !schema.is_object() {
                return Err(format!("rule '{}': schema must be a JSON object", rule.name));
            }
        }
    }
    Ok(())
}


fn non_empty_environment_value(value: &str) -> Option<String> {
    if value.trim().is_empty() {
        None
    } else {
        Some(value.to_string())
    }
}

fn parse_environment_value<T>(
    vars: &HashMap<String, String>,
    key: &str,
) -> Result<Option<T>, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    vars.get(key)
        .map(|value| {
            value
                .parse::<T>()
                .map_err(|error| format!("{key} has invalid value '{value}': {error}"))
        })
        .transpose()
}

impl Config {
    pub fn load(path: &Path) -> Result<Config, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        // Validate after environment overrides so orchestrators can inject secrets.
        let cfg: Config = serde_yaml::from_str(&text)?;
        Ok(cfg)
    }


    /// Apply cloud-native environment overrides. Environment values take
    /// precedence over YAML so secrets and platform-specific settings can be
    /// injected by Docker, Kubernetes, ECS, Cloud Run, or Container Apps.
    pub fn apply_environment(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let vars: HashMap<String, String> = std::env::vars().collect();
        self.apply_environment_map(&vars).map_err(|message| -> Box<dyn std::error::Error> {
            Box::new(std::io::Error::new(std::io::ErrorKind::InvalidInput, message))
        })?;
        Ok(())
    }

    fn apply_environment_map(&mut self, vars: &HashMap<String, String>) -> Result<(), String> {
        if let Some(value) = vars.get("PLUMBER_LISTEN") {
            self.listen = value.clone();
        }
        if let Some(value) = vars.get("PLUMBER_UPSTREAM_URL") {
            self.upstream_url = value.clone();
        }
        if let Some(value) = vars.get("PLUMBER_UPSTREAM_ROUTES") {
            self.upstream_routes = if value.trim().is_empty() {
                Vec::new()
            } else {
                serde_json::from_str::<Vec<UpstreamRoute>>(value)
                    .map_err(|e| format!("PLUMBER_UPSTREAM_ROUTES must be a JSON array of static upstream route objects: {e}"))?
            };
        }
        if let Some(value) = parse_environment_value::<bool>(vars, "PLUMBER_FAIL_CLOSED")? {
            self.fail_closed = value;
        }
        if let Some(value) = parse_environment_value::<usize>(vars, "PLUMBER_RATE_LIMIT_PER_MINUTE")? {
            self.rate_limit_per_minute = value;
        }
        if let Some(value) = parse_environment_value::<usize>(vars, "PLUMBER_MAX_BODY_BYTES")? {
            self.max_body_bytes = value;
        }
        if let Some(value) = vars.get("PLUMBER_NODE_ID") {
            self.node_id = value.clone();
        }
        if let Some(value) = vars.get("PLUMBER_AUDIT_PATH") {
            self.audit_path = non_empty_environment_value(value);
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_URL") {
            self.cloud_url = non_empty_environment_value(value);
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_POLICY_PUBLIC_KEY") {
            self.cloud_policy_public_key = non_empty_environment_value(value);
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_POLICY_PUBLIC_KEYS") {
            if value.trim().is_empty() {
                self.cloud_policy_public_keys.clear();
            } else {
                self.cloud_policy_public_keys = serde_json::from_str::<HashMap<String, String>>(value)
                    .map_err(|e| format!("PLUMBER_CLOUD_POLICY_PUBLIC_KEYS must be a JSON object mapping key IDs to 32-byte public-key hex strings: {e}"))?;
            }
        }
        if let Some(value) = parse_environment_value::<bool>(vars, "PLUMBER_REQUIRE_SIGNED_POLICIES")? {
            self.require_signed_policies = value;
        }
        if let Some(value) = vars.get("PLUMBER_REDIS_URL") {
            self.redis_url = non_empty_environment_value(value);
        }
        if let Some(value) = parse_environment_value::<bool>(vars, "PLUMBER_SHARED_STATE_REQUIRED")? {
            self.shared_state_required = value;
        }
        if let Some(value) = parse_environment_value::<bool>(vars, "PLUMBER_TENANT_IDENTITY_REQUIRED")? {
            self.tenant_identity_required = value;
        }
        if let Some(value) = vars.get("PLUMBER_TENANT_IDENTITY_PUBLIC_KEY") {
            self.tenant_identity_public_key = non_empty_environment_value(value);
        }
        if let Some(value) = parse_environment_value::<u64>(vars, "PLUMBER_TENANT_IDENTITY_MAX_SKEW_SECONDS")? {
            self.tenant_identity_max_skew_seconds = value;
        }
        if let Some(value) = parse_environment_value::<u64>(vars, "PLUMBER_CLOUD_POLL_SECONDS")? {
            self.cloud_poll_seconds = value;
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_NODE_TOKEN") {
            self.cloud_node_token = non_empty_environment_value(value);
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_CLIENT_CERT_PEM") {
            self.cloud_client_cert_pem = non_empty_environment_value(value);
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_CLIENT_KEY_PEM") {
            self.cloud_client_key_pem = non_empty_environment_value(value);
        }
        if let Some(value) = vars.get("PLUMBER_CLOUD_CA_PEM") {
            self.cloud_ca_pem = non_empty_environment_value(value);
        }
        if let Some(value) = parse_environment_value::<u64>(vars, "PLUMBER_HITL_TTL_SECONDS")? {
            self.hitl_ttl_seconds = value;
        }
        if let Some(value) = vars.get("PLUMBER_ADMIN_TOKEN") {
            self.admin_token = non_empty_environment_value(value);
        }
        if let Some(value) = parse_environment_value::<bool>(vars, "PLUMBER_ADMIN_ALLOW_UNAUTHENTICATED")? {
            self.admin_allow_unauthenticated = value;
        }
        if let Some(value) = vars.get("PLUMBER_HITL_WEBHOOK_URL") {
            self.hitl_webhook_url = non_empty_environment_value(value);
        }

        let production = vars.get("PLUMBER_ENV").is_some_and(|value| {
            value.eq_ignore_ascii_case("prod") || value.eq_ignore_ascii_case("production")
        });
        if production && self.admin_allow_unauthenticated {
            return Err(
                "PLUMBER_ADMIN_ALLOW_UNAUTHENTICATED cannot be enabled in production".into()
            );
        }
        if production {
            if self.shared_state_required && self.redis_url.is_none() {
                return Err("PLUMBER_REDIS_URL is required when PLUMBER_SHARED_STATE_REQUIRED=true".into());
            }
            if self.tenant_identity_required {
                if self.tenant_identity_public_key.is_none() {
                    return Err("PLUMBER_TENANT_IDENTITY_PUBLIC_KEY is required when signed tenant identity is enabled".into());
                }
                if self.redis_url.is_none() || !self.shared_state_required {
                    return Err("signed tenant identity in production requires Redis and PLUMBER_SHARED_STATE_REQUIRED=true for fleet-wide replay protection".into());
                }
            }
            if self.upstream_url.trim().is_empty() && self.upstream_routes.is_empty() {
                return Err("PLUMBER_UPSTREAM_URL or PLUMBER_UPSTREAM_ROUTES is required in production".into());
            }
            if let Some(url) = &self.cloud_url {
                if self.require_signed_policies
                    && self.cloud_policy_public_key.is_none()
                    && self.cloud_policy_public_keys.is_empty()
                {
                    return Err("PLUMBER_CLOUD_POLICY_PUBLIC_KEY or PLUMBER_CLOUD_POLICY_PUBLIC_KEYS is required when PLUMBER_REQUIRE_SIGNED_POLICIES=true".into());
                }
                if !url.to_ascii_lowercase().starts_with("https://") {
                    return Err("PLUMBER_CLOUD_URL must use HTTPS in production".into());
                }
                if self.cloud_node_token.as_deref().unwrap_or_default().trim().is_empty() {
                    return Err("PLUMBER_CLOUD_NODE_TOKEN is required when Plumber Cloud is enabled in production".into());
                }
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
        validate_rules(&self.rules).map_err(Box::<dyn std::error::Error>::from)?;
        validate_upstream_routes(&self.upstream_routes)
            .map_err(Box::<dyn std::error::Error>::from)?;
        if self.listen.parse::<std::net::SocketAddr>().is_err() {
            return Err(format!("listen '{}' is not a valid host:port", self.listen).into());
        }
        // Fail closed on a half-configured TLS setup rather than silently
        // falling back to plaintext.
        if self.cloud_client_cert_pem.is_some() != self.cloud_client_key_pem.is_some() {
            return Err(
                "cloud_client_cert_pem and cloud_client_key_pem must be set together".into(),
            );
        }
        if self.max_body_bytes == 0 {
            return Err("max_body_bytes must be > 0".into());
        }
        if self.tenant_identity_required && self.tenant_identity_public_key.is_none() {
            return Err("PLUMBER_TENANT_IDENTITY_PUBLIC_KEY is required when signed tenant identity is enabled".into());
        }
        if let Some(public_key) = &self.tenant_identity_public_key {
            let decoded = hex::decode(public_key)
                .map_err(|_| "PLUMBER_TENANT_IDENTITY_PUBLIC_KEY must be a 32-byte hex Ed25519 public key")?;
            if decoded.len() != 32 {
                return Err("PLUMBER_TENANT_IDENTITY_PUBLIC_KEY must be a 32-byte hex Ed25519 public key".into());
            }
        }
        if self.tenant_identity_max_skew_seconds == 0 || self.tenant_identity_max_skew_seconds > 600 {
            return Err("tenant_identity_max_skew_seconds must be between 1 and 600".into());
        }
        if let Some(public_key) = &self.cloud_policy_public_key {
            let bytes = hex::decode(public_key)
                .map_err(|_| "PLUMBER_CLOUD_POLICY_PUBLIC_KEY must be a 32-byte hex Ed25519 public key")?;
            if bytes.len() != 32 {
                return Err("PLUMBER_CLOUD_POLICY_PUBLIC_KEY must be a 32-byte hex Ed25519 public key".into());
            }
        }
        for (key_id, public_key) in &self.cloud_policy_public_keys {
            let valid_id = !key_id.is_empty()
                && key_id.len() <= 64
                && key_id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
            if !valid_id {
                return Err(format!("policy signing key ID '{key_id}' must be 1-64 ASCII letters, digits, '.', '_' or '-'").into());
            }
            let bytes = hex::decode(public_key)
                .map_err(|_| format!("policy signing key '{key_id}' must be a 32-byte hex Ed25519 public key"))?;
            if bytes.len() != 32 {
                return Err(format!("policy signing key '{key_id}' must be a 32-byte hex Ed25519 public key").into());
            }
        }
        if self.require_signed_policies
            && self.cloud_policy_public_key.is_none()
            && self.cloud_policy_public_keys.is_empty()
        {
            return Err("PLUMBER_CLOUD_POLICY_PUBLIC_KEY or PLUMBER_CLOUD_POLICY_PUBLIC_KEYS is required when signed policies are required".into());
        }
        if let Some(redis_url) = &self.redis_url {
            let parsed = url::Url::parse(redis_url)
                .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "PLUMBER_REDIS_URL must be a valid redis:// or rediss:// URL"))?;
            if !matches!(parsed.scheme(), "redis" | "rediss") || parsed.host_str().is_none() {
                return Err("PLUMBER_REDIS_URL must use redis:// or rediss:// and include a host".into());
            }
        }
        Ok(())
    }

    /// Admin token, with `PLUMBER_ADMIN_TOKEN` taking precedence over the file.
    pub fn resolved_admin_token(&self) -> Option<String> {
        if let Ok(v) = std::env::var("PLUMBER_ADMIN_TOKEN") {
            if !v.trim().is_empty() {
                return Some(v);
            }
        }
        self.admin_token.clone().filter(|t| !t.trim().is_empty())
    }

    pub fn resolved_node_id(&self) -> String {
        if let Ok(v) = std::env::var("PLUMBER_NODE_ID") {
            if !v.trim().is_empty() {
                return v;
            }
        }
        if !self.node_id.trim().is_empty() {
            return self.node_id.clone();
        }
        if let Ok(hostname) = std::env::var("HOSTNAME") {
            if !hostname.trim().is_empty() {
                return hostname;
            }
        }
        "plumber-node-1".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(name: &str) -> Rule {
        Rule {
            name: name.into(),
            enabled: true,
            action: RuleAction::Block,
            fail_closed: None,
            path_prefix: None,
            tool: None,
            schema: None,
            max_requests: None,
            window_seconds: 60,
        }
    }

    #[test]
    fn rule_path_prefix_matches_complete_segments_only() {
        let mut r = rule("api");
        r.path_prefix = Some("/api/".into());
        assert!(r.matches("/api", None));
        assert!(r.matches("/api/v1/chat", None));
        assert!(!r.matches("/apix/v1/chat", None));
    }

    #[test]
    fn duplicate_rule_names_rejected() {
        let err = validate_rules(&[rule("a"), rule("a")]).unwrap_err();
        assert!(err.contains("duplicate"));
    }

    #[test]
    fn empty_rule_name_rejected() {
        assert!(validate_rules(&[rule("  ")]).is_err());
    }

    #[test]
    fn zero_max_requests_rejected() {
        let mut r = rule("a");
        r.max_requests = Some(0);
        assert!(validate_rules(&[r]).is_err());
    }

    #[test]
    fn zero_window_with_cap_rejected() {
        let mut r = rule("a");
        r.max_requests = Some(5);
        r.window_seconds = 0;
        assert!(validate_rules(&[r]).is_err());
    }

    #[test]
    fn non_object_schema_rejected() {
        let mut r = rule("a");
        r.schema = Some(serde_json::json!("not-an-object"));
        assert!(validate_rules(&[r]).is_err());
    }

    #[test]
    fn valid_rules_pass() {
        let mut r = rule("a");
        r.max_requests = Some(5);
        r.schema = Some(serde_json::json!({"type": "object"}));
        assert!(validate_rules(&[r]).is_ok());
    }

    #[test]
    fn upstream_routes_match_path_segments_and_root() {
        let route = UpstreamRoute {
            name: "openai".into(),
            path_prefix: "/openai/".into(),
            upstream_url: "https://api.openai.com".into(),
            strip_prefix: true,
        };
        assert!(route.matches("/openai/v1/chat/completions"));
        assert!(route.matches("/openai"));
        assert!(!route.matches("/openaiish/v1"));
        let root = UpstreamRoute { path_prefix: "/".into(), ..route };
        assert!(root.matches("/anything"));
    }

    #[test]
    fn upstream_routes_validate_and_reject_ambiguous_or_unsafe_targets() {
        let route = UpstreamRoute {
            name: "openai".into(),
            path_prefix: "/openai".into(),
            upstream_url: "https://api.openai.com".into(),
            strip_prefix: true,
        };
        assert!(validate_upstream_routes(&[route.clone()]).is_ok());
        assert!(validate_upstream_routes(&[route.clone(), UpstreamRoute { name: "other".into(), ..route.clone() }]).is_err());
        assert!(validate_upstream_routes(&[UpstreamRoute { upstream_url: "http://user:pass@example.com".into(), ..route.clone() }]).is_err());
        assert!(validate_upstream_routes(&[UpstreamRoute { path_prefix: "openai".into(), ..route }]).is_err());
    }

    #[test]
    fn upstream_routes_environment_is_parsed() {
        let mut cfg = Config::default();
        let routes = serde_json::json!([{
            "name": "openai",
            "path_prefix": "/openai",
            "upstream_url": "https://api.openai.com",
            "strip_prefix": true
        }]);
        let vars = HashMap::from([
            ("PLUMBER_UPSTREAM_ROUTES".to_string(), routes.to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.upstream_routes.len(), 1);
        assert!(cfg.upstream_routes[0].strip_prefix);
    }

    #[test]
    fn config_rejects_unpaired_tls_material() {
        let cfg = Config {
            cloud_client_cert_pem: Some("cert.pem".into()),
            cloud_client_key_pem: None,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_rejects_invalid_listen() {
        let cfg = Config { listen: "not-a-socket".into(), ..Config::default() };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_rejects_zero_body_limit() {
        let cfg = Config { max_body_bytes: 0, ..Config::default() };
        assert!(cfg.validate().is_err());
    }


    #[test]
    fn environment_overrides_yaml_and_parses_typed_values() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_LISTEN".to_string(), "0.0.0.0:8080".to_string()),
            ("PLUMBER_UPSTREAM_URL".to_string(), "https://api.example.test".to_string()),
            ("PLUMBER_FAIL_CLOSED".to_string(), "false".to_string()),
            ("PLUMBER_RATE_LIMIT_PER_MINUTE".to_string(), "120".to_string()),
            ("PLUMBER_NODE_ID".to_string(), "node-a".to_string()),
            ("PLUMBER_CLOUD_URL".to_string(), "https://cloud.example.test".to_string()),
            ("PLUMBER_CLOUD_NODE_TOKEN".to_string(), "test-token".to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
        assert_eq!(cfg.listen, "0.0.0.0:8080");
        assert_eq!(cfg.upstream_url, "https://api.example.test");
        assert!(!cfg.fail_closed);
        assert_eq!(cfg.rate_limit_per_minute, 120);
        assert_eq!(cfg.node_id, "node-a");
        assert_eq!(cfg.cloud_url.as_deref(), Some("https://cloud.example.test"));
        assert_eq!(cfg.cloud_node_token.as_deref(), Some("test-token"));
    }

    #[test]
    fn invalid_environment_values_fail_closed() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_RATE_LIMIT_PER_MINUTE".to_string(), "many".to_string()),
        ]);
        assert!(cfg.apply_environment_map(&vars).unwrap_err().contains("PLUMBER_RATE_LIMIT_PER_MINUTE"));
    }

    #[test]
    fn production_requires_an_upstream_url() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_ENV".to_string(), "production".to_string()),
        ]);
        assert!(cfg.apply_environment_map(&vars).unwrap_err().contains("PLUMBER_UPSTREAM_URL"));
    }


    #[test]
    fn shared_state_required_needs_redis_url() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_ENV".to_string(), "production".to_string()),
            ("PLUMBER_UPSTREAM_URL".to_string(), "https://api.example.test".to_string()),
            ("PLUMBER_SHARED_STATE_REQUIRED".to_string(), "true".to_string()),
        ]);
        assert!(cfg.apply_environment_map(&vars).unwrap_err().contains("PLUMBER_REDIS_URL"));
    }

    #[test]
    fn redis_url_is_parsed_and_shared_state_flag_overrides() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_REDIS_URL".to_string(), "rediss://user:pass@redis.example.test:6380/0".to_string()),
            ("PLUMBER_SHARED_STATE_REQUIRED".to_string(), "true".to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.redis_url.as_deref(), Some("rediss://user:pass@redis.example.test:6380/0"));
        assert!(cfg.shared_state_required);
    }

    #[test]
    fn invalid_redis_url_is_rejected() {
        let cfg = Config {
            redis_url: Some("http://not-redis.example.test".into()),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }


    #[test]
    fn signed_policy_config_requires_a_valid_pinned_public_key() {
        let mut cfg = Config::default();
        cfg.require_signed_policies = true;
        assert!(cfg.validate().unwrap_err().to_string().contains("PLUMBER_CLOUD_POLICY_PUBLIC_KEY"));

        cfg.cloud_policy_public_key = Some("abcd".into());
        assert!(cfg.validate().is_err());

        cfg.cloud_policy_public_key = Some("11".repeat(32));
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn signed_policy_environment_overrides_are_typed() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_CLOUD_POLICY_PUBLIC_KEY".to_string(), "22".repeat(32)),
            ("PLUMBER_REQUIRE_SIGNED_POLICIES".to_string(), "true".to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
        cfg.validate().unwrap();
        assert!(cfg.require_signed_policies);
        assert_eq!(cfg.cloud_policy_public_key.as_deref(), Some("2222222222222222222222222222222222222222222222222222222222222222"));
    }


    #[test]
    fn signed_policy_keyring_validates_key_ids_and_public_keys() {
        let mut cfg = Config::default();
        cfg.require_signed_policies = true;
        cfg.cloud_policy_public_keys = HashMap::from([
            ("publisher-2026".to_string(), "11".repeat(32)),
            ("publisher-2027".to_string(), "22".repeat(32)),
        ]);
        assert!(cfg.validate().is_ok());

        cfg.cloud_policy_public_keys.insert("../bad".to_string(), "11".repeat(32));
        assert!(cfg.validate().is_err());
        cfg.cloud_policy_public_keys.remove("../bad");
        cfg.cloud_policy_public_keys.insert("bad-key".to_string(), "abcd".to_string());
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn signed_policy_keyring_environment_is_parsed() {
        let mut cfg = Config::default();
        let json = r#"{"publisher-a":"1111111111111111111111111111111111111111111111111111111111111111","publisher-b":"2222222222222222222222222222222222222222222222222222222222222222"}"#;
        let vars = HashMap::from([
            ("PLUMBER_CLOUD_POLICY_PUBLIC_KEYS".to_string(), json.to_string()),
            ("PLUMBER_REQUIRE_SIGNED_POLICIES".to_string(), "true".to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.cloud_policy_public_keys.len(), 2);
        assert!(cfg.require_signed_policies);
    }

    #[test]
    fn tenant_identity_requires_a_valid_pinned_public_key() {
        let mut cfg = Config::default();
        cfg.tenant_identity_required = true;
        assert!(cfg.validate().unwrap_err().to_string().contains("PLUMBER_TENANT_IDENTITY_PUBLIC_KEY"));

        cfg.tenant_identity_public_key = Some("abcd".into());
        assert!(cfg.validate().unwrap_err().to_string().contains("32-byte hex"));

        cfg.tenant_identity_public_key = Some("11".repeat(32));
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn production_tenant_identity_requires_shared_redis() {
        let mut cfg = Config::default();
        cfg.tenant_identity_required = true;
        cfg.tenant_identity_public_key = Some("11".repeat(32));
        let vars = HashMap::from([
            ("PLUMBER_ENV".to_string(), "production".to_string()),
            ("PLUMBER_UPSTREAM_URL".to_string(), "https://api.example.test".to_string()),
        ]);
        assert!(cfg.apply_environment_map(&vars).unwrap_err().contains("requires Redis"));

        let vars = HashMap::from([
            ("PLUMBER_ENV".to_string(), "production".to_string()),
            ("PLUMBER_UPSTREAM_URL".to_string(), "https://api.example.test".to_string()),
            ("PLUMBER_REDIS_URL".to_string(), "rediss://redis.example.test".to_string()),
            ("PLUMBER_SHARED_STATE_REQUIRED".to_string(), "true".to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
    }

    #[test]
    fn tenant_identity_environment_overrides_are_typed() {
        let mut cfg = Config::default();
        let vars = HashMap::from([
            ("PLUMBER_TENANT_IDENTITY_REQUIRED".to_string(), "true".to_string()),
            ("PLUMBER_TENANT_IDENTITY_PUBLIC_KEY".to_string(), "22".repeat(32)),
            ("PLUMBER_TENANT_IDENTITY_MAX_SKEW_SECONDS".to_string(), "90".to_string()),
        ]);
        cfg.apply_environment_map(&vars).unwrap();
        cfg.validate().unwrap();
        assert!(cfg.tenant_identity_required);
        assert_eq!(cfg.tenant_identity_max_skew_seconds, 90);
    }

    #[test]
    fn production_rejects_unauthenticated_admin_and_insecure_cloud() {
        let mut cfg = Config::default();
        let open_admin = HashMap::from([
            ("PLUMBER_ENV".to_string(), "production".to_string()),
            ("PLUMBER_UPSTREAM_URL".to_string(), "https://api.example.test".to_string()),
            ("PLUMBER_ADMIN_ALLOW_UNAUTHENTICATED".to_string(), "true".to_string()),
        ]);
        assert!(cfg.apply_environment_map(&open_admin).unwrap_err().contains("cannot be enabled"));

        let mut cfg = Config::default();
        let insecure_cloud = HashMap::from([
            ("PLUMBER_ENV".to_string(), "production".to_string()),
            ("PLUMBER_UPSTREAM_URL".to_string(), "https://api.example.test".to_string()),
            ("PLUMBER_CLOUD_URL".to_string(), "http://cloud.example.test".to_string()),
            ("PLUMBER_CLOUD_NODE_TOKEN".to_string(), "token".to_string()),
        ]);
        assert!(cfg.apply_environment_map(&insecure_cloud).unwrap_err().contains("HTTPS"));
    }

    #[test]
    fn default_config_is_valid() {
        assert!(Config::default().validate().is_ok());
    }
}
