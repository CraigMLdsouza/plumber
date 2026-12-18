//! Plumber Core — out-of-process AI / MCP governance proxy (Vaiibu).
//!
//! Community tier: single static binary, zero keys, zero registration.
//! Governance happens out-of-process so a malformed agent payload can never
//! crash or starve the host application (PRD §4.1 fault isolation).

mod audit;
mod cloud;
mod config;
mod hitl;
mod mcp;
mod metrics;
mod proxy;
mod policy_signing;
mod schema;
mod state;
mod tenant_identity;

use clap::Parser;
use config::Config;
use std::sync::Arc;
use tokio::sync::RwLock as TokioRwLock;

#[derive(Parser, Debug)]
#[command(name = "plumber-core", version, about = "Plumber Core — AI/MCP governance proxy")]
struct Cli {
    /// Path to YAML config file.
    #[arg(long, default_value = "config.yaml")]
    config: String,
    /// Override listen address (host:port).
    #[arg(long)]
    listen: Option<String>,
    /// Override upstream LLM/MCP base URL.
    #[arg(long)]
    upstream: Option<String>,
    /// Fail-open instead of fail-closed (overrides config).
    #[arg(long)]
    fail_open: bool,
    /// Print effective config and exit.
    #[arg(long)]
    print_config: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = Config::load(std::path::Path::new(&cli.config))?;
    cfg.apply_environment()?;
    if let Some(listen) = cli.listen {
        cfg.listen = listen;
    }
    if let Some(upstream) = cli.upstream {
        cfg.upstream_url = upstream;
    }
    if cli.fail_open {
        cfg.fail_closed = false;
    }
    cfg.validate()?;

    if cli.print_config {
        let yaml = serde_yaml::to_string(&serde_json::json!({
            "listen": cfg.listen,
            "upstream_url": cfg.upstream_url,
            "upstream_routes": cfg.upstream_routes.iter().map(|route| serde_json::json!({
                "name": route.name,
                "path_prefix": route.path_prefix,
                "strip_prefix": route.strip_prefix,
            })).collect::<Vec<_>>(),
            "fail_closed": cfg.fail_closed,
            "shared_state_backend": if cfg.redis_url.is_some() { "redis" } else { "in-memory" },
            "shared_state_required": cfg.shared_state_required,
            "tenant_identity_required": cfg.tenant_identity_required,
            "tenant_identity_max_skew_seconds": cfg.tenant_identity_max_skew_seconds,
            "policy_signing_trusted_key_count": cfg.cloud_policy_public_keys.len(),
            "rules": cfg.rules.len(),
        }))?;
        println!("{yaml}");
        return Ok(());
    }

    let node_id = cfg.resolved_node_id();
    let audit = audit::AuditLog::new(node_id.clone(), cfg.audit_path.as_deref())?;

    if cfg.shared_state_required && cfg.redis_url.is_none() {
        return Err(std::io::Error::other(
            "shared state is required but PLUMBER_REDIS_URL is not configured",
        ).into());
    }
    let store = match cfg.redis_url.as_deref() {
        Some(redis_url) => state::StateStore::connect(redis_url)
            .await
            .map_err(std::io::Error::other)?,
        None => state::StateStore::new(),
    };
    let approvals = Arc::new(hitl::ApprovalRegistry::new(cfg.hitl_ttl_seconds, store.clone()));
    let credentials = Arc::new(proxy::CredentialStats::default());
    let metrics = Arc::new(metrics::Metrics::default());
    let rules = Arc::new(TokioRwLock::new(cfg.rules.clone()));

    // Always sweep expired HITL approvals, even in local-only mode (no cloud sync).
    {
        let approvals = approvals.clone();
        let sweep_every = std::time::Duration::from_secs(cfg.hitl_ttl_seconds.max(1));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(sweep_every).await;
                if let Err(error) = approvals.sweep_expired().await {
                    tracing::warn!(%error, "approval expiry sweep failed");
                }
            }
        });
    }

    cloud::spawn_sync_agent(
        cfg.clone(),
        rules.clone(),
        audit.clone(),
        approvals.clone(),
        credentials.clone(),
    );

    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .pool_max_idle_per_host(256)
        .build()?;

    let state = Arc::new(proxy::AppState {
        cfg: cfg.clone(),
        rules: rules.clone(),
        store,
        audit: audit.clone(),
        approvals: approvals.clone(),
        credentials: credentials.clone(),
        metrics: metrics.clone(),
        http,
    });

    // Admin API posture, resolved once at startup.
    let admin_token = cfg.resolved_admin_token();
    let admin_open = cfg.admin_allow_unauthenticated;
    if admin_token.is_none() && !admin_open {
        tracing::warn!(
            "admin API disabled: set admin_token / PLUMBER_ADMIN_TOKEN \
             (or admin_allow_unauthenticated for local development)"
        );
    } else if admin_open && admin_token.is_none() {
        tracing::warn!(
            "SECURITY: admin API is UNAUTHENTICATED (admin_allow_unauthenticated=true) \
             — never use this in production"
        );
    }

    // NOTE: the catch-all proxy route is registered LAST so the specific
    // /healthz and /admin routes take precedence (axum matches in reverse
    // registration order for overlapping patterns).
    let app = axum::Router::new()
        .route("/healthz", axum::routing::get(|| async { axum::http::StatusCode::NO_CONTENT }))
        .route("/livez", axum::routing::get(|| async { axum::http::StatusCode::NO_CONTENT }))
        .route("/readyz", axum::routing::get(readiness))
        .route("/metrics", axum::routing::get(metrics_export))
        .route("/admin/approvals", axum::routing::get(admin_list_approvals))
        .route(
            "/admin/approvals/{id}",
            axum::routing::post(admin_decide_approval),
        )
        .route("/", axum::routing::any(proxy::handle_proxy))
        .route("/{*path}", axum::routing::any(proxy::handle_proxy))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&cfg.listen).await?;
    tracing::info!(
        listen = %cfg.listen,
        node_id = %node_id,
        rules = cfg.rules.len(),
        upstream = %cfg.upstream_url,
        fail_closed = cfg.fail_closed,
        shared_state = if cfg.redis_url.is_some() { "redis" } else { "in-memory" },
        cloud = cfg.cloud_url.is_some(),
        "plumber-core listening"
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    tracing::info!("plumber-core shut down gracefully");
    Ok(())
}

/// Resolves on SIGINT (Ctrl-C) or SIGTERM (container stop / orchestrator).
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received — draining in-flight requests");
}

/// Length-independent comparison so a timing side-channel cannot be used to
/// guess the admin token byte by byte.
fn constant_time_compare(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

type AdminResult<T> = Result<T, (axum::http::StatusCode, axum::Json<serde_json::Value>)>;

/// Readiness includes dependencies that enforce policy. A failed shared-state
/// backend must remove the node from service discovery rather than accepting
/// traffic while distributed limits cannot be checked.
async fn readiness(
    axum::extract::State(state): axum::extract::State<Arc<proxy::AppState>>,
) -> axum::http::StatusCode {
    if state.store.health_check().await {
        axum::http::StatusCode::NO_CONTENT
    } else {
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    }
}

/// Prometheus text exposition. Scrape through the private Core service only.
async fn metrics_export(
    axum::extract::State(state): axum::extract::State<Arc<proxy::AppState>>,
) -> axum::response::Response {
    let mut response = axum::response::Response::new(axum::body::Body::from(state.metrics.render()));
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    response
}

/// Enforce the admin-API auth policy. Returns Ok when the caller may proceed.
fn check_admin_auth(
    state: &proxy::AppState,
    headers: &axum::http::HeaderMap,
) -> AdminResult<()> {
    match state.cfg.resolved_admin_token() {
        Some(expected) => {
            let provided = headers
                .get("x-admin-token")
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default();
            if constant_time_compare(provided.as_bytes(), expected.as_bytes()) {
                Ok(())
            } else {
                tracing::warn!("admin API: invalid token presented");
                Err((
                    axum::http::StatusCode::FORBIDDEN,
                    axum::Json(serde_json::json!({"error": "invalid admin token"})),
                ))
            }
        }
        // Explicit development mode only.
        None if state.cfg.admin_allow_unauthenticated => Ok(()),
        None => Err((
            axum::http::StatusCode::FORBIDDEN,
            axum::Json(serde_json::json!({"error": "admin API disabled: no admin token configured"})),
        )),
    }
}

#[axum::debug_handler]
async fn admin_list_approvals(
    axum::extract::State(state): axum::extract::State<Arc<proxy::AppState>>,
    headers: axum::http::HeaderMap,
) -> AdminResult<axum::Json<Vec<hitl::PendingApproval>>> {
    check_admin_auth(&state, &headers)?;
    match state.approvals.list().await {
        Ok(approvals) => Ok(axum::Json(approvals)),
        Err(error) => Err((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({"error":"approval_state_unavailable","message":error})),
        )),
    }
}

async fn admin_decide_approval(
    axum::extract::State(s): axum::extract::State<Arc<proxy::AppState>>,
    headers: axum::http::HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
    axum::extract::Json(body): axum::extract::Json<serde_json::Value>,
) -> (axum::http::StatusCode, axum::Json<serde_json::Value>) {
    if let Err((status, json)) = check_admin_auth(&s, &headers) {
        return (status, json);
    }
    let decision = match body.get("decision").and_then(|v| v.as_str()) {
        Some("approved") => hitl::Decision::Approved,
        Some("denied") => hitl::Decision::Denied,
        _ => {
            return (
                axum::http::StatusCode::BAD_REQUEST,
                axum::Json(serde_json::json!({"error": "decision must be approved|denied"})),
            )
        }
    };
    match s.approvals.decide(&id, decision).await {
        Ok(true) => (
            axum::http::StatusCode::OK,
            axum::Json(serde_json::json!({"id": id, "decision": body["decision"]})),
        ),
        Ok(false) => (
            axum::http::StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({"error": "unknown, already decided or expired approval"})),
        ),
        Err(error) => (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({"error":"approval_state_unavailable","message":error})),
        ),
    }
}
