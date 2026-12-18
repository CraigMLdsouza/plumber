//! Shared cross-request state for policy enforcement.
//!
//! Local development defaults to an in-memory sliding-window store. Production
//! fleets can configure Redis or Valkey using PLUMBER_REDIS_URL. The Redis
//! sliding-window decision uses a single Lua script (prune, count, check, add,
//! expiry) so concurrent Core replicas cannot race past a configured limit.

use rustls::pki_types::ServerName;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufStream};
use tokio::net::TcpStream;
use tokio::sync::Mutex as TokioMutex;

const REDIS_RATE_SCRIPT: &str = r#"
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local current = redis.call('ZCARD', key)
if limit > 0 and current >= limit then
  redis.call('PEXPIRE', key, window + 5000)
  return 0
end

redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window + 5000)
return 1
"#;

const REDIS_CONNECTIONS_PER_PROCESS: usize = 16;
const REDIS_COMMAND_TIMEOUT: Duration = Duration::from_secs(2);

trait RedisIo: AsyncRead + AsyncWrite {}
impl<T: AsyncRead + AsyncWrite> RedisIo for T {}
type BoxedRedisIo = Box<dyn RedisIo + Send + Unpin>;

#[derive(Debug)]
struct RedisSettings {
    host: String,
    port: u16,
    username: Option<String>,
    password: Option<String>,
    database: u32,
    tls: bool,
}

impl RedisSettings {
    fn parse(value: &str) -> Result<Self, String> {
        let url = url::Url::parse(value)
            .map_err(|_| "PLUMBER_REDIS_URL must be a valid Redis URL".to_string())?;
        if !matches!(url.scheme(), "redis" | "rediss") {
            return Err("PLUMBER_REDIS_URL must use redis:// or rediss://".into());
        }
        let host = url.host_str()
            .ok_or_else(|| "PLUMBER_REDIS_URL must include a hostname".to_string())?
            .to_string();
        let port = url.port().unwrap_or(6379);
        let username = if url.username().is_empty() {
            None
        } else {
            Some(decode_url_component(url.username())?)
        };
        let password = url.password().map(decode_url_component).transpose()?
            .filter(|value| !value.is_empty());
        let database = if url.path() == "/" || url.path().is_empty() {
            0
        } else {
            url.path().trim_matches('/').parse::<u32>()
                .map_err(|_| "PLUMBER_REDIS_URL database path must be a non-negative integer".to_string())?
        };
        if url.query().is_some() || url.fragment().is_some() {
            return Err("PLUMBER_REDIS_URL must not contain a query string or fragment".into());
        }
        Ok(Self {
            host,
            port,
            username,
            password,
            database,
            tls: url.scheme() == "rediss",
        })
    }
}

fn decode_url_component(value: &str) -> Result<String, String> {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("PLUMBER_REDIS_URL contains invalid percent encoding".into());
            }
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                .map_err(|_| "PLUMBER_REDIS_URL contains invalid percent encoding".to_string())?;
            let byte = u8::from_str_radix(hex, 16)
                .map_err(|_| "PLUMBER_REDIS_URL contains invalid percent encoding".to_string())?;
            decoded.push(byte);
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(decoded)
        .map_err(|_| "PLUMBER_REDIS_URL credentials must be valid UTF-8".into())
}

#[derive(Debug)]
enum RespValue {
    Simple(String),
    Integer(i64),
    Bulk(Option<String>),
    Array(Vec<RespValue>),
}

struct RedisConnection {
    stream: BufStream<BoxedRedisIo>,
}

impl RedisConnection {
    async fn connect(settings: &RedisSettings) -> Result<Self, String> {
        let tcp = TcpStream::connect((settings.host.as_str(), settings.port))
            .await
            .map_err(|_| "could not connect to Redis/Valkey".to_string())?;
        tcp.set_nodelay(true).map_err(|_| "could not configure Redis TCP socket".to_string())?;

        let io: BoxedRedisIo = if settings.tls {
            let _ = rustls::crypto::ring::default_provider().install_default();
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let config = rustls::ClientConfig::builder()
                .with_root_certificates(roots)
                .with_no_client_auth();
            let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
            let server_name = ServerName::try_from(settings.host.clone())
                .map_err(|_| "Redis TLS hostname is invalid".to_string())?;
            let tls = tokio::time::timeout(
                REDIS_COMMAND_TIMEOUT,
                connector.connect(server_name, tcp),
            )
            .await
            .map_err(|_| "Redis TLS handshake timed out".to_string())?
            .map_err(|_| "Redis TLS handshake failed; verify the hostname and certificate chain".to_string())?;
            Box::new(tls)
        } else {
            Box::new(tcp)
        };

        let mut connection = Self { stream: BufStream::new(io) };
        if let Some(password) = &settings.password {
            let args = if let Some(username) = &settings.username {
                vec!["AUTH".to_string(), username.clone(), password.clone()]
            } else {
                vec!["AUTH".to_string(), password.clone()]
            };
            connection.command(&args).await?;
        }
        if settings.database != 0 {
            connection.command(&["SELECT".into(), settings.database.to_string()]).await?;
        }
        Ok(connection)
    }

    async fn command(&mut self, args: &[String]) -> Result<RespValue, String> {
        let mut encoded = format!("*{}\r\n", args.len()).into_bytes();
        for arg in args {
            encoded.extend_from_slice(format!("{}{}\r\n", "$", arg.as_bytes().len()).as_bytes());
            encoded.extend_from_slice(arg.as_bytes());
            encoded.extend_from_slice(b"\r\n");
        }
        self.stream.write_all(&encoded).await
            .map_err(|_| "Redis command write failed".to_string())?;
        self.stream.flush().await
            .map_err(|_| "Redis command flush failed".to_string())?;
        read_resp(&mut self.stream).await
    }
}

async fn read_resp<R: tokio::io::AsyncBufRead + AsyncRead + Unpin>(reader: &mut R) -> Result<RespValue, String> {
    let mut line = String::new();
    reader.read_line(&mut line).await
        .map_err(|_| "Redis response read failed".to_string())?;
    if line.is_empty() {
        return Err("Redis connection closed unexpectedly".into());
    }
    let prefix = line.as_bytes()[0];
    let content = line.trim_end_matches(|ch| ch == '\r' || ch == '\n');
    match prefix {
        b'+' => Ok(RespValue::Simple(content[1..].to_string())),
        b'-' => Err(format!("Redis returned an error: {}", content.get(1..).unwrap_or("unknown error"))),
        b':' => content[1..].parse::<i64>()
            .map(RespValue::Integer)
            .map_err(|_| "Redis returned an invalid integer".into()),
        b'$' => {
            let length = content[1..].parse::<isize>()
                .map_err(|_| "Redis returned an invalid bulk-string length".to_string())?;
            if length < 0 {
                return Ok(RespValue::Bulk(None));
            }
            let size = usize::try_from(length)
                .map_err(|_| "Redis bulk-string length is invalid".to_string())?;
            if size > 16 * 1024 * 1024 {
                return Err("Redis bulk-string response exceeds the 16 MiB safety limit".into());
            }
            let mut bytes = vec![0; size + 2];
            reader.read_exact(&mut bytes).await
                .map_err(|_| "Redis bulk-string response was truncated".to_string())?;
            if bytes[size..] != *b"\r\n" {
                return Err("Redis bulk-string response terminator is invalid".into());
            }
            bytes.truncate(size);
            let value = String::from_utf8(bytes)
                .map_err(|_| "Redis bulk-string response is not valid UTF-8".to_string())?;
            Ok(RespValue::Bulk(Some(value)))
        }
        b'*' => {
            let count = content[1..].parse::<isize>()
                .map_err(|_| "Redis returned an invalid array length".to_string())?;
            if count < 0 {
                return Ok(RespValue::Array(Vec::new()));
            }
            if count as usize > 100_000 {
                return Err("Redis response array exceeds the safety limit".into());
            }
            let mut values = Vec::with_capacity(count as usize);
            for _ in 0..count {
                values.push(Box::pin(read_resp(reader)).await?);
            }
            Ok(RespValue::Array(values))
        }
        _ => Err("Redis returned an unexpected RESP value type".into()),
    }
}

struct RedisBackend {
    settings: RedisSettings,
    slots: Vec<TokioMutex<Option<RedisConnection>>>,
    next_slot: AtomicUsize,
}

impl RedisBackend {
    fn new(settings: RedisSettings) -> Self {
        Self {
            settings,
            slots: (0..REDIS_CONNECTIONS_PER_PROCESS)
                .map(|_| TokioMutex::new(None))
                .collect(),
            next_slot: AtomicUsize::new(0),
        }
    }

    async fn command(&self, args: &[String]) -> Result<RespValue, String> {
        let index = self.next_slot.fetch_add(1, Ordering::Relaxed) % self.slots.len();
        let mut slot = self.slots[index].lock().await;
        if slot.is_none() {
            let connection = tokio::time::timeout(
                REDIS_COMMAND_TIMEOUT,
                RedisConnection::connect(&self.settings),
            )
            .await
            .map_err(|_| "Redis connection timed out".to_string())??;
            *slot = Some(connection);
        }
        let result = tokio::time::timeout(
            REDIS_COMMAND_TIMEOUT,
            slot.as_mut().expect("Redis connection was initialized").command(args),
        )
        .await;
        match result {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(error)) => {
                *slot = None;
                Err(error)
            }
            Err(_) => {
                *slot = None;
                Err("Redis command timed out; the connection was reset".into())
            }
        }
    }

    /// Atomically reserve a replay nonce for its TTL. Redis SET NX ensures
    /// exactly one replica accepts a given tenant/nonce pair.
    async fn remember_nonce(&self, key: &str, ttl: Duration) -> Result<bool, String> {
        let ttl_ms = ttl.as_millis().clamp(1, i64::MAX as u128) as u64;
        let args = vec![
            "SET".into(),
            key.into(),
            "1".into(),
            "NX".into(),
            "PX".into(),
            ttl_ms.to_string(),
        ];
        match self.command(&args).await? {
            RespValue::Simple(value) if value == "OK" => Ok(true),
            RespValue::Bulk(None) => Ok(false),
            _ => Err("Redis returned an unexpected tenant nonce response".into()),
        }
    }

    async fn ping(&self) -> bool {
        matches!(
            self.command(&["PING".to_string()]).await,
            Ok(RespValue::Simple(value)) if value == "PONG"
        )
    }

    async fn check_and_record(&self, key: &str, limit: usize, window: Duration) -> Result<bool, String> {
        let now_ms = chrono::Utc::now().timestamp_millis();
        let window_ms = window.as_millis().min(i64::MAX as u128) as i64;
        let args = vec![
            "EVAL".to_string(),
            REDIS_RATE_SCRIPT.to_string(),
            "1".to_string(),
            key.to_string(),
            now_ms.to_string(),
            window_ms.to_string(),
            limit.to_string(),
            uuid::Uuid::new_v4().to_string(),
        ];
        match self.command(&args).await? {
            RespValue::Integer(1) => Ok(true),
            RespValue::Integer(0) => Ok(false),
            _ => Err("Redis shared-state script returned an unexpected response".into()),
        }
    }


    async fn store_pending_approval(&self, approval: &crate::hitl::PendingApproval) -> Result<(), String> {
        let record = serde_json::to_string(approval)
            .map_err(|_| "could not serialize approval metadata".to_string())?;
        let expires = chrono::DateTime::parse_from_rfc3339(&approval.expires_at)
            .map_err(|_| "approval expiry timestamp is invalid".to_string())?
            .timestamp_millis();
        let ttl_ms = expires.saturating_sub(chrono::Utc::now().timestamp_millis()).max(1);
        let record_key = format!("plumber:approvals:v1:record:{}", approval.id);
        let status_key = format!("plumber:approvals:v1:status:{}", approval.id);
        let index_key = "plumber:approvals:v1:index";

        for args in [
            vec!["SET".into(), record_key, record, "PX".into(), ttl_ms.to_string()],
            vec!["SET".into(), status_key, "pending".into(), "PX".into(), ttl_ms.to_string()],
            vec!["ZADD".into(), index_key.into(), expires.to_string(), approval.id.clone()],
        ] {
            match self.command(&args).await? {
                RespValue::Simple(_) | RespValue::Integer(_) => {}
                _ => return Err("Redis returned an unexpected response while registering approval".into()),
            }
        }
        Ok(())
    }

    async fn decide_pending_approval(&self, id: &str, decision: &str) -> Result<bool, String> {
        const SCRIPT: &str = r#"
local record_ttl = redis.call('PTTL', KEYS[1])
if record_ttl <= 0 then return -1 end
if redis.call('GET', KEYS[2]) ~= 'pending' then return 0 end
redis.call('SET', KEYS[2], ARGV[1], 'PX', record_ttl)
return 1
"#;
        let args = vec![
            "EVAL".into(),
            SCRIPT.into(),
            "2".into(),
            format!("plumber:approvals:v1:record:{id}"),
            format!("plumber:approvals:v1:status:{id}"),
            decision.into(),
        ];
        match self.command(&args).await? {
            RespValue::Integer(1) => Ok(true),
            RespValue::Integer(0) | RespValue::Integer(-1) => Ok(false),
            _ => Err("Redis returned an unexpected approval decision response".into()),
        }
    }

    async fn pending_approval_decision(&self, id: &str) -> Result<Option<String>, String> {
        let args = vec![
            "GET".into(),
            format!("plumber:approvals:v1:status:{id}"),
        ];
        match self.command(&args).await? {
            RespValue::Bulk(value) => Ok(value),
            _ => Err("Redis returned an unexpected approval status response".into()),
        }
    }

    async fn list_pending_approvals(&self) -> Result<Vec<crate::hitl::PendingApproval>, String> {
        const INDEX: &str = "plumber:approvals:v1:index";
        let now_ms = chrono::Utc::now().timestamp_millis();
        let prune = vec![
            "ZREMRANGEBYSCORE".into(), INDEX.into(), "-inf".into(), now_ms.to_string(),
        ];
        self.command(&prune).await?;

        let query = vec!["ZRANGE".into(), INDEX.into(), "0".into(), "-1".into()];
        let ids = match self.command(&query).await? {
            RespValue::Array(values) => values.into_iter().filter_map(|value| match value {
                RespValue::Bulk(Some(id)) => Some(id),
                _ => None,
            }).collect::<Vec<_>>(),
            _ => return Err("Redis returned an unexpected approval index response".into()),
        };

        let mut approvals = Vec::new();
        for id in ids {
            let status = self.pending_approval_decision(&id).await?;
            if status.as_deref() != Some("pending") {
                continue;
            }
            let record = vec![
                "GET".into(),
                format!("plumber:approvals:v1:record:{id}"),
            ];
            let encoded = match self.command(&record).await? {
                RespValue::Bulk(Some(value)) => value,
                RespValue::Bulk(None) => continue,
                _ => return Err("Redis returned an unexpected approval metadata response".into()),
            };
            let approval: crate::hitl::PendingApproval = serde_json::from_str(&encoded)
                .map_err(|_| "stored approval metadata is invalid".to_string())?;
            approvals.push(approval);
        }
        approvals.sort_by(|a, b| a.created_at.cmp(&b.created_at));
        Ok(approvals)
    }

    async fn prune_pending_approvals(&self) -> Result<(), String> {
        let args = vec![
            "ZREMRANGEBYSCORE".into(),
            "plumber:approvals:v1:index".into(),
            "-inf".into(),
            chrono::Utc::now().timestamp_millis().to_string(),
        ];
        self.command(&args).await?;
        Ok(())
    }

    async fn count(&self, key: &str, window: Duration) -> Result<usize, String> {
        let cutoff = chrono::Utc::now().timestamp_millis()
            .saturating_sub(window.as_millis().min(i64::MAX as u128) as i64);
        let args = vec![
            "ZCOUNT".to_string(),
            key.to_string(),
            format!("({cutoff}"),
            "+inf".to_string(),
        ];
        match self.command(&args).await? {
            RespValue::Integer(value) if value >= 0 => Ok(value as usize),
            _ => Err("Redis shared-state count returned an unexpected response".into()),
        }
    }
}

#[derive(Clone)]
enum Backend {
    Memory(Arc<Mutex<HashMap<(String, String), Vec<Instant>>>>),
    Redis(Arc<RedisBackend>),
}

#[derive(Clone)]
pub struct StateStore {
    backend: Backend,
    /// Local nonce cache is shared by clones of a single-process store.
    /// Production fleets must use Redis for cross-replica replay protection.
    local_nonces: Arc<Mutex<HashMap<String, Instant>>>,
}

impl Default for StateStore {
    fn default() -> Self { Self::new() }
}

impl StateStore {
    /// Create a process-local store. Suitable for development and single-node
    /// deployments only; production fleets should configure Redis/Valkey.
    pub fn new() -> Self {
        Self {
            backend: Backend::Memory(Arc::new(Mutex::new(HashMap::new()))),
            local_nonces: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Connect and authenticate to Redis/Valkey, then verify it with PING
    /// before Core begins accepting traffic.
    pub async fn connect(redis_url: &str) -> Result<Self, String> {
        let settings = RedisSettings::parse(redis_url)?;
        let backend = Arc::new(RedisBackend::new(settings));
        if !backend.ping().await {
            return Err("Redis/Valkey did not pass its startup health check".into());
        }
        Ok(Self {
            backend: Backend::Redis(backend),
            local_nonces: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn is_shared(&self) -> bool {
        matches!(&self.backend, Backend::Redis(_))
    }

    /// Check and record a hit for (tenant, rule) if under the configured
    /// limit. Redis checks and records atomically across all Core replicas.
    pub async fn check_and_record(
        &self, tenant: &str, rule: &str, limit: usize, window: Duration,
    ) -> Result<bool, String> {
        match &self.backend {
            Backend::Memory(inner) => {
                let now = Instant::now();
                let cutoff = now.checked_sub(window).unwrap_or(now);
                let mut map = inner.lock().unwrap_or_else(|p| p.into_inner());
                if map.len() > 4096 { map.retain(|_, ts| ts.iter().any(|t| *t > cutoff)); }
                let entry = map.entry((tenant.to_string(), rule.to_string())).or_default();
                entry.retain(|t| *t > cutoff);
                if limit > 0 && entry.len() >= limit { return Ok(false); }
                entry.push(now);
                Ok(true)
            }
            Backend::Redis(redis) => redis.check_and_record(&Self::redis_key(tenant, rule), limit, window).await,
        }
    }

    /// Current hit count inside the window, intended for diagnostics/tests.
    pub async fn count(&self, tenant: &str, rule: &str, window: Duration) -> Result<usize, String> {
        match &self.backend {
            Backend::Memory(inner) => {
                let now = Instant::now();
                let cutoff = now.checked_sub(window).unwrap_or(now);
                let mut map = inner.lock().unwrap_or_else(|p| p.into_inner());
                match map.get_mut(&(tenant.to_string(), rule.to_string())) {
                    Some(ts) => { ts.retain(|t| *t > cutoff); Ok(ts.len()) }
                    None => Ok(0),
                }
            }
            Backend::Redis(redis) => redis.count(&Self::redis_key(tenant, rule), window).await,
        }
    }


    /// Persist metadata-only approval state in Redis. Tool arguments and
    /// request payloads are deliberately not stored. Memory mode remains
    /// process-local and is managed by ApprovalRegistry.
    pub async fn store_pending_approval(
        &self,
        approval: &crate::hitl::PendingApproval,
    ) -> Result<(), String> {
        match &self.backend {
            Backend::Memory(_) => Ok(()),
            Backend::Redis(redis) => redis.store_pending_approval(approval).await,
        }
    }

    /// Apply a single reviewer decision atomically. Returns false for
    /// unknown, already-decided or expired approvals.
    pub async fn decide_pending_approval(
        &self,
        id: &str,
        decision: &str,
    ) -> Result<bool, String> {
        match &self.backend {
            Backend::Memory(_) => Ok(false),
            Backend::Redis(redis) => redis.decide_pending_approval(id, decision).await,
        }
    }

    pub async fn pending_approval_decision(&self, id: &str) -> Result<Option<String>, String> {
        match &self.backend {
            Backend::Memory(_) => Ok(None),
            Backend::Redis(redis) => redis.pending_approval_decision(id).await,
        }
    }

    pub async fn list_pending_approvals(
        &self,
    ) -> Result<Vec<crate::hitl::PendingApproval>, String> {
        match &self.backend {
            Backend::Memory(_) => Ok(Vec::new()),
            Backend::Redis(redis) => redis.list_pending_approvals().await,
        }
    }

    pub async fn prune_pending_approvals(&self) -> Result<(), String> {
        match &self.backend {
            Backend::Memory(_) => Ok(()),
            Backend::Redis(redis) => redis.prune_pending_approvals().await,
        }
    }


    /// Reserve a tenant identity nonce exactly once until its timestamp
    /// validity window has elapsed. The stored key is a digest, not the raw
    /// tenant or nonce value.
    pub async fn remember_tenant_nonce(
        &self,
        tenant: &str,
        nonce: &str,
        ttl: Duration,
    ) -> Result<bool, String> {
        let mut hasher = Sha256::new();
        hasher.update(b"plumber-tenant-nonce:v1\0");
        hasher.update(tenant.as_bytes());
        hasher.update([0]);
        hasher.update(nonce.as_bytes());
        let key = format!("plumber:tenant-identity:v1:{}", hex::encode(hasher.finalize()));

        match &self.backend {
            Backend::Redis(redis) => redis.remember_nonce(&key, ttl).await,
            Backend::Memory(_) => {
                let now = Instant::now();
                let mut nonces = self.local_nonces.lock().unwrap_or_else(|p| p.into_inner());
                nonces.retain(|_, expiry| *expiry > now);
                if nonces.contains_key(&key) {
                    return Ok(false);
                }
                nonces.insert(key, now + ttl);
                Ok(true)
            }
        }
    }

    /// Readiness check for the configured enforcement backend.
    pub async fn health_check(&self) -> bool {
        match &self.backend {
            Backend::Memory(_) => true,
            Backend::Redis(redis) => redis.ping().await,
        }
    }

    fn redis_key(tenant: &str, rule: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(tenant.as_bytes());
        hasher.update([0]);
        hasher.update(rule.as_bytes());
        format!("plumber:state:v1:{}", hex::encode(hasher.finalize()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[tokio::test]
    async fn enforces_limit_and_isolates_tenants() {
        let store = StateStore::new();
        let window = Duration::from_secs(60);
        assert!(store.check_and_record("tenant-a", "rule-1", 2, window).await.unwrap());
        assert!(store.check_and_record("tenant-a", "rule-1", 2, window).await.unwrap());
        assert!(!store.check_and_record("tenant-a", "rule-1", 2, window).await.unwrap());
        assert!(store.check_and_record("tenant-b", "rule-1", 2, window).await.unwrap());
        assert!(store.check_and_record("tenant-a", "rule-2", 2, window).await.unwrap());
        assert_eq!(store.count("tenant-a", "rule-1", window).await.unwrap(), 2);
    }

    #[tokio::test]
    async fn window_expiry_allows_again() {
        let store = StateStore::new();
        let window = Duration::from_millis(30);
        assert!(store.check_and_record("a", "r", 1, window).await.unwrap());
        assert!(!store.check_and_record("a", "r", 1, window).await.unwrap());
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(store.check_and_record("a", "r", 1, window).await.unwrap());
    }

    #[tokio::test]
    async fn concurrent_limit_exhaustion_is_exact() {
        let store = Arc::new(StateStore::new());
        let barrier = Arc::new(tokio::sync::Barrier::new(32));
        let mut tasks = Vec::new();
        for _ in 0..32 {
            let store = store.clone();
            let barrier = barrier.clone();
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                store.check_and_record("tenant", "rule", 5, Duration::from_secs(60)).await.unwrap()
            }));
        }
        let mut accepted = 0;
        for task in tasks { if task.await.unwrap() { accepted += 1; } }
        assert_eq!(accepted, 5);
        assert_eq!(store.count("tenant", "rule", Duration::from_secs(60)).await.unwrap(), 5);
    }

    #[tokio::test]
    async fn unlimited_does_not_block() {
        let store = StateStore::new();
        let window = Duration::from_secs(60);
        for _ in 0..100 {
            assert!(store.check_and_record("tenant", "rule", 0, window).await.unwrap());
        }
        assert_eq!(store.count("tenant", "rule", window).await.unwrap(), 100);
    }

    #[test]
    fn redis_url_supports_tls_authentication_and_database() {
        let settings = RedisSettings::parse("rediss://default:pass%40word@redis.example.test:6380/2").unwrap();
        assert_eq!(settings.host, "redis.example.test");
        assert_eq!(settings.port, 6380);
        assert_eq!(settings.username.as_deref(), Some("default"));
        assert_eq!(settings.password.as_deref(), Some("pass@word"));
        assert_eq!(settings.database, 2);
        assert!(settings.tls);
    }

    #[test]
    fn redis_url_rejects_wrong_scheme_and_query() {
        assert!(RedisSettings::parse("https://redis.example.test").is_err());
        assert!(RedisSettings::parse("redis://redis.example.test/0?tls=1").is_err());
    }

    #[test]
    fn redis_keys_do_not_expose_raw_identifiers() {
        let key = StateStore::redis_key("tenant with spaces", "rule/with/slashes");
        assert!(key.starts_with("plumber:state:v1:"));
        assert!(!key.contains("tenant"));
        assert!(!key.contains("spaces"));
        assert!(!key.contains("rule"));
    }


    #[tokio::test]
    async fn redis_approvals_are_shared_between_independent_stores() {
        let redis_url = match std::env::var("PLUMBER_TEST_REDIS_URL") {
            Ok(value) => value,
            Err(_) => return,
        };
        let one = StateStore::connect(&redis_url).await.unwrap();
        let two = StateStore::connect(&redis_url).await.unwrap();
        let now = chrono::Utc::now();
        let info = crate::hitl::PendingApproval {
            id: uuid::Uuid::new_v4().to_string(),
            tenant: "tenant-a".into(),
            tool: "ledger.post".into(),
            rule: "approval-rule".into(),
            invocation_hash: "a".repeat(64),
            created_at: now.to_rfc3339(),
            expires_at: (now + chrono::Duration::seconds(30)).to_rfc3339(),
        };
        one.store_pending_approval(&info).await.unwrap();
        let listed = two.list_pending_approvals().await.unwrap();
        assert!(listed.iter().any(|item| item.id == info.id));
        assert!(!serde_json::to_string(&listed).unwrap().contains("arguments"));
        assert!(two.decide_pending_approval(&info.id, "approved").await.unwrap());
        assert_eq!(
            one.pending_approval_decision(&info.id).await.unwrap().as_deref(),
            Some("approved")
        );
        assert!(!one.decide_pending_approval(&info.id, "denied").await.unwrap());
    }


    #[tokio::test]
    async fn local_nonce_can_only_be_reserved_once_and_expires() {
        let store = StateStore::new();
        assert!(store.remember_tenant_nonce("tenant-a", "nonce-1234567890", Duration::from_millis(20)).await.unwrap());
        assert!(!store.remember_tenant_nonce("tenant-a", "nonce-1234567890", Duration::from_millis(20)).await.unwrap());
        assert!(store.remember_tenant_nonce("tenant-b", "nonce-1234567890", Duration::from_millis(20)).await.unwrap());
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(store.remember_tenant_nonce("tenant-a", "nonce-1234567890", Duration::from_millis(20)).await.unwrap());
    }

    #[tokio::test]
    async fn redis_nonce_reservation_is_shared_across_independent_stores() {
        let redis_url = match std::env::var("PLUMBER_TEST_REDIS_URL") {
            Ok(value) => value,
            Err(_) => return,
        };
        let one = StateStore::connect(&redis_url).await.unwrap();
        let two = StateStore::connect(&redis_url).await.unwrap();
        let nonce = format!("nonce-{}", uuid::Uuid::new_v4());
        assert!(one.remember_tenant_nonce("tenant-a", &nonce, Duration::from_secs(30)).await.unwrap());
        assert!(!two.remember_tenant_nonce("tenant-a", &nonce, Duration::from_secs(30)).await.unwrap());
        assert!(two.remember_tenant_nonce("tenant-b", &nonce, Duration::from_secs(30)).await.unwrap());
    }

    #[tokio::test]
    async fn redis_coordination_is_shared_across_independent_stores() {
        let redis_url = match std::env::var("PLUMBER_TEST_REDIS_URL") {
            Ok(value) => value,
            Err(_) => return,
        };
        let one = StateStore::connect(&redis_url).await.unwrap();
        let two = StateStore::connect(&redis_url).await.unwrap();
        let tenant = format!("integration-{}", uuid::Uuid::new_v4());
        let barrier = Arc::new(tokio::sync::Barrier::new(24));
        let mut tasks = Vec::new();
        for index in 0..24 {
            let store = if index % 2 == 0 { one.clone() } else { two.clone() };
            let tenant = tenant.clone();
            let barrier = barrier.clone();
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                store.check_and_record(&tenant, "shared-rule", 7, Duration::from_secs(60)).await.unwrap()
            }));
        }
        let mut accepted = 0;
        for task in tasks { if task.await.unwrap() { accepted += 1; } }
        assert_eq!(accepted, 7, "independent Core nodes must share one atomic rate limit");
        assert_eq!(one.count(&tenant, "shared-rule", Duration::from_secs(60)).await.unwrap(), 7);
    }
}
