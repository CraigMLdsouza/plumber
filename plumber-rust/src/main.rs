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
mod proxy;
mod schema;
mod state;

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
            "fail_closed": cfg.fail_closed,
            "rules": cfg.rules.len(),
        }))?;
        println!("{yaml}");
        return Ok(());
    }

    let node_id = cfg.resolved_node_id();
    let audit = audit::AuditLog::new(node_id.clone(), cfg.audit_path.as_deref());
    let approvals = Arc::new(hitl::ApprovalRegistry::new(cfg.hitl_ttl_seconds));
    let credentials = Arc::new(proxy::CredentialStats::default());
    let rules = Arc::new(TokioRwLock::new(cfg.rules.clone()));

    // Always sweep expired HITL approvals, even in local-only mode (no cloud sync).
    {
        let approvals = approvals.clone();
        let sweep_every = std::time::Duration::from_secs(cfg.hitl_ttl_seconds.max(1));
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(sweep_every).await;
                approvals.sweep_expired();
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
        store: state::StateStore::new(),
        audit: audit.clone(),
        approvals: approvals.clone(),
        credentials: credentials.clone(),
        http,
    });

    let app = axum::Router::new()
        .route("/", axum::routing::any(proxy::handle_proxy))
        .route("/{*path}", axum::routing::any(proxy::handle_proxy))
        .route("/healthz", axum::routing::get(|| async { "ok" }))
        .route("/admin/approvals", axum::routing::get(admin_list_approvals))
        .route(
            "/admin/approvals/{id}",
            axum::routing::post(admin_decide_approval),
        )
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&cfg.listen).await?;
    tracing::info!(
        listen = %cfg.listen,
        node_id = %node_id,
        rules = cfg.rules.len(),
        upstream = %cfg.upstream_url,
        fail_closed = cfg.fail_closed,
        cloud = cfg.cloud_url.is_some(),
        "plumber-core listening"
    );
    axum::serve(listener, app).await?;
    Ok(())
}

#[axum::debug_handler]
async fn admin_list_approvals(
    axum::extract::State(s): axum::extract::State<Arc<proxy::AppState>>,
) -> axum::Json<Vec<hitl::PendingApproval>> {
    axum::Json(s.approvals.list())
}

async fn admin_decide_approval(
    axum::extract::State(s): axum::extract::State<Arc<proxy::AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
    axum::extract::Json(body): axum::extract::Json<serde_json::Value>,
) -> (axum::http::StatusCode, axum::Json<serde_json::Value>) {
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
    if s.approvals.decide(&id, decision) {
        (
            axum::http::StatusCode::OK,
            axum::Json(serde_json::json!({"id": id, "decision": body["decision"]})),
        )
    } else {
        (
            axum::http::StatusCode::NOT_FOUND,
            axum::Json(serde_json::json!({"error": "unknown or expired approval"})),
        )
    }
}
