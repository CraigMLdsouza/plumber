//! Plumber Core configuration (YAML file + CLI overrides).
//!
//! Zero-friction by design (PRD §4.1): no license check, no API key, no
//! phone-home. Everything is driven by this local config file.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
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
pub fn default_max_body() -> usize {
    1_048_576
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    /// Bind address, e.g. "0.0.0.0:8080".
    #[serde(default = "default_listen")]
    pub listen: String,
    /// Base URL of the upstream LLM / MCP endpoint to proxy to.
    #[serde(default)]
    pub upstream_url: String,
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

impl Default for Config {
    fn default() -> Self {
        Config {
            listen: default_listen(),
            upstream_url: String::new(),
            fail_closed: true,
            rate_limit_per_minute: 0,
            max_body_bytes: default_max_body(),
            node_id: String::new(),
            audit_path: None,
            cloud_url: None,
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
            if !path.starts_with(prefix.as_str()) {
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

impl Config {
    pub fn load(path: &Path) -> Result<Config, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        let cfg: Config = serde_yaml::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), Box<dyn std::error::Error>> {
        validate_rules(&self.rules).map_err(Box::<dyn std::error::Error>::from)?;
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
    fn default_config_is_valid() {
        assert!(Config::default().validate().is_ok());
    }
}
