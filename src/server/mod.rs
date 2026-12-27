mod routes;

use std::{
    net::SocketAddr,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context as TaskContext, Poll},
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, ensure};
use bytes::Bytes;
use http::{HeaderMap, HeaderValue, Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full, Limited};
use hyper::{
    body::{Body, Frame, Incoming},
    server::conn::http1,
    service::service_fn,
};
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::{
    net::TcpListener,
    sync::{Semaphore, mpsc, oneshot, watch},
};

use crate::{
    engine::{Engine, PreparedRequest, ServingHandle},
    scheduler::HardwareCostModel,
    tokenizer::{IncrementalDecoder, Lfm2Tokenizer},
};

const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_HEADERS: usize = 128;
const MAX_CONCURRENT_CONNECTIONS: usize = 256;
const MAX_TOKENIZATION_CONCURRENCY: usize = 16;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(15);
const SLOW_CLIENT_WRITE_TIMEOUT: Duration = Duration::from_secs(15);
const GRACEFUL_DRAIN_TIMEOUT: Duration = Duration::from_secs(10);
const STREAM_TOKEN_CHANNEL_CAPACITY: usize = 128;
const HTTP_FRAME_CHANNEL_CAPACITY: usize = 64;
const DEFAULT_REQUEST_TIMEOUT_SECS: u64 = 300;
const DEFAULT_RATE_LIMIT_RPS: f64 = 1000.0;

#[derive(Clone)]
struct ServerConfig {
    api_key: Option<String>,
    /// Optional per-tenant bearer credentials `(tenant_id, secret)` parsed from
    /// `LFM25_TENANT_KEYS=tenantA:secretA,tenantB:secretB`. When configured,
    /// each authenticated tenant's cache namespace is derived strictly from
    /// its authenticated `tenant_id` and caller-supplied `X-Cache-Namespace`
    /// headers are ignored.
    tenant_keys: Vec<(String, String)>,
    /// Allows caller-supplied `X-Cache-Namespace` headers when `tenant_keys` is
    /// not configured. Valid ONLY for mutually trusted clients or behind a
    /// trusted authenticating proxy that strips/overwrites `X-Cache-Namespace`.
    allow_header_namespaces: bool,
    cors_origins: Vec<String>,
    request_timeout: Duration,
    max_connections: usize,
    max_tokenization_concurrency: usize,
    rate_limit_rps: f64,
}

fn parse_tenant_keys(raw: &str) -> Result<Vec<(String, String)>> {
    let trimmed = raw.trim();
    ensure!(
        !trimmed.is_empty(),
        "LFM25_TENANT_KEYS is set but empty; provide comma-separated tenant:secret pairs or unset it"
    );
    let mut parsed = Vec::new();
    let mut seen_tenants = std::collections::HashSet::new();
    let mut seen_namespaces = std::collections::HashSet::new();
    let mut seen_secrets = std::collections::HashSet::new();
    for (idx, entry) in trimmed.split(',').enumerate() {
        let entry = entry.trim();
        ensure!(
            !entry.is_empty(),
            "LFM25_TENANT_KEYS contains an empty entry at position {idx}"
        );
        let Some((tenant, secret)) = entry.split_once(':') else {
            anyhow::bail!(
                "LFM25_TENANT_KEYS entry {idx} is malformed (missing ':' separator; expected tenant:secret)"
            );
        };
        let tenant = tenant.trim();
        let secret = secret.trim();
        ensure!(
            !tenant.is_empty(),
            "LFM25_TENANT_KEYS entry {idx} has an empty tenant ID"
        );
        ensure!(
            !secret.is_empty(),
            "LFM25_TENANT_KEYS entry {idx} for tenant '{tenant}' has an empty secret"
        );
        ensure!(
            seen_tenants.insert(tenant.to_string()),
            "LFM25_TENANT_KEYS contains duplicate tenant ID '{tenant}'"
        );
        let ns = fnv1a_namespace(tenant);
        ensure!(
            seen_namespaces.insert(ns),
            "LFM25_TENANT_KEYS tenant '{tenant}' collided on cache namespace hash"
        );
        ensure!(
            seen_secrets.insert(secret.to_string()),
            "LFM25_TENANT_KEYS contains duplicate secret across tenants (ambiguous bearer mapping)"
        );
        parsed.push((tenant.to_string(), secret.to_string()));
    }
    Ok(parsed)
}

impl ServerConfig {
    fn has_auth(&self) -> bool {
        self.api_key.is_some() || !self.tenant_keys.is_empty()
    }

    fn validate_auth_configuration(&self) -> Result<()> {
        if self.api_key.is_some() && !self.tenant_keys.is_empty() {
            anyhow::bail!(
                "ambiguous authentication configuration: LFM25_API_KEY and LFM25_TENANT_KEYS cannot both be set; use LFM25_TENANT_KEYS for authenticated per-tenant cache isolation or LFM25_API_KEY for single-key bearer auth"
            );
        }
        if !self.tenant_keys.is_empty() && self.allow_header_namespaces {
            anyhow::bail!(
                "ambiguous cache namespace configuration: LFM25_ENABLE_CACHE_NAMESPACES=1 cannot be combined with LFM25_TENANT_KEYS (tenant keys strictly bind namespaces to authenticated tenant identities)"
            );
        }
        Ok(())
    }

    fn from_env() -> Result<Self> {
        let api_key = match std::env::var("LFM25_API_KEY") {
            Ok(raw) => {
                let trimmed = raw.trim().to_string();
                ensure!(
                    !trimmed.is_empty(),
                    "LFM25_API_KEY is set but empty; provide a non-empty secret or unset it"
                );
                Some(trimmed)
            }
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(_)) => {
                anyhow::bail!("LFM25_API_KEY must be valid UTF-8")
            }
        };
        let tenant_keys = match std::env::var("LFM25_TENANT_KEYS") {
            Ok(raw) => parse_tenant_keys(&raw)?,
            Err(std::env::VarError::NotPresent) => Vec::new(),
            Err(std::env::VarError::NotUnicode(_)) => {
                anyhow::bail!("LFM25_TENANT_KEYS must be valid UTF-8")
            }
        };
        let allow_header_namespaces = std::env::var("LFM25_ENABLE_CACHE_NAMESPACES")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                )
            })
            .unwrap_or(false);
        let cors_origins = std::env::var("LFM25_CORS_ORIGINS")
            .ok()
            .map(|raw| {
                raw.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty() && s != "*")
                    .collect()
            })
            .unwrap_or_default();
        let request_timeout_secs = std::env::var("LFM25_REQUEST_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_REQUEST_TIMEOUT_SECS);
        let rate_limit_rps = std::env::var("LFM25_RATE_LIMIT_RPS")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|&v| v.is_finite() && v > 0.0)
            .unwrap_or(DEFAULT_RATE_LIMIT_RPS);
        let cfg = Self {
            api_key,
            tenant_keys,
            allow_header_namespaces,
            cors_origins,
            request_timeout: Duration::from_secs(request_timeout_secs),
            max_connections: MAX_CONCURRENT_CONNECTIONS,
            max_tokenization_concurrency: MAX_TOKENIZATION_CONCURRENCY,
            rate_limit_rps,
        };
        cfg.validate_auth_configuration()?;
        Ok(cfg)
    }
}

struct TokenBucket {
    capacity: f64,
    tokens: f64,
    refill_per_sec: f64,
    last: Instant,
}

impl TokenBucket {
    fn new(rate_per_sec: f64) -> Self {
        let capacity = rate_per_sec.max(10.0);
        Self {
            capacity,
            tokens: capacity,
            refill_per_sec: rate_per_sec,
            last: Instant::now(),
        }
    }

    fn allow(&mut self) -> bool {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last).as_secs_f64();
        self.last = now;
        self.tokens = (self.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            true
        } else {
            false
        }
    }
}

#[derive(Clone)]
struct ServerState {
    tokenizer: Arc<Lfm2Tokenizer>,
    handle: ServingHandle,
    request_ids: Arc<AtomicU64>,
    tokenization_permits: Arc<Semaphore>,
    rate_limiter: Arc<Mutex<TokenBucket>>,
    config: ServerConfig,
}

enum HttpBody {
    Full(Full<Bytes>),
    Stream(mpsc::Receiver<Bytes>),
}

impl Body for HttpBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self {
            Self::Full(full) => Pin::new(full)
                .poll_frame(cx)
                .map_err(|never| match never {}),
            Self::Stream(rx) => match rx.poll_recv(cx) {
                Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(Frame::data(chunk)))),
                Poll::Ready(None) => Poll::Ready(None),
                Poll::Pending => Poll::Pending,
            },
        }
    }
}

fn is_loopback_address(address: &str) -> bool {
    if let Ok(sock) = address.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }
    let host = address
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or(address)
        .trim_matches(|c| c == '[' || c == ']');
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn validate_bind_security(address: &str, config: &ServerConfig) -> Result<()> {
    if !is_loopback_address(address) {
        ensure!(
            config.has_auth(),
            "refusing to bind to non-loopback address {address} without LFM25_API_KEY or LFM25_TENANT_KEYS configured; set authentication or bind to 127.0.0.1"
        );
    }
    Ok(())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = (a.len() ^ b.len()) as u64;
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= u64::from(x ^ y);
    }
    diff == 0
}

fn structured_json_mode(
    is_structured_json: bool,
    json_schema: Option<&serde_json::Value>,
) -> Option<crate::generation::JsonRootKind> {
    is_structured_json.then(|| crate::generation::JsonRootKind::from_schema(json_schema))
}

fn fnv1a_namespace(raw: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in raw.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    if hash == crate::cache::DEFAULT_CACHE_NAMESPACE {
        1
    } else {
        hash
    }
}

fn resolve_header_cache_namespace(headers: &HeaderMap, config: &ServerConfig) -> u64 {
    if !config.allow_header_namespaces {
        return crate::cache::DEFAULT_CACHE_NAMESPACE;
    }
    if let Some(ns) = headers
        .get("x-cache-namespace")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return fnv1a_namespace(ns);
    }
    crate::cache::DEFAULT_CACHE_NAMESPACE
}

pub fn serve(engine: Engine, address: &str, cost_model: HardwareCostModel) -> Result<()> {
    let server_config = ServerConfig::from_env()?;
    validate_bind_security(address, &server_config)?;
    let mut config = engine.continuous_config(cost_model)?;
    let tokenizer = engine.tokenizer_clone();
    let (handle, receiver) = ServingHandle::channel(config.queue_capacity);
    config.diagnostics = Some(handle.diagnostics_arc());
    let address = address.to_string();
    let (ready_sender, ready_receiver) = std::sync::mpsc::sync_channel(1);
    let (owner_shutdown_tx, owner_shutdown_rx) = watch::channel(false);
    let frontend_thread = std::thread::Builder::new()
        .name("llm-async-frontend".to_string())
        .spawn(move || {
            if ready_receiver.recv().is_err() {
                eprintln!("GPU owner stopped during initialization");
                return;
            }
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    eprintln!("failed to start Tokio runtime: {error}");
                    return;
                }
            };
            if let Err(error) = runtime.block_on(serve_frontend(
                &address,
                tokenizer,
                handle,
                server_config,
                owner_shutdown_rx,
            )) {
                eprintln!("async frontend stopped: {error:#}");
            }
        })
        .context("failed to spawn async frontend")?;
    let owner_result = engine
        .run_continuous_owner_radix(config, receiver, ready_sender)
        .map(|_| ());
    // Always notify the HTTP frontend if the GPU owner exits (normal or fatal)
    // so `frontend_thread.join()` can never deadlock.
    let _ = owner_shutdown_tx.send(true);
    let _ = frontend_thread.join();
    owner_result
}

async fn serve_frontend(
    address: &str,
    tokenizer: Lfm2Tokenizer,
    handle: ServingHandle,
    config: ServerConfig,
    mut owner_shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    let listener = TcpListener::bind(address)
        .await
        .with_context(|| format!("failed to bind HTTP server to {address}"))?;
    let bound = listener
        .local_addr()
        .context("failed to query bound HTTP socket address")?;
    // Enforce post-bind loopback verification on the resolved IP address so
    // DNS-resolved non-loopback hostnames cannot bypass authentication.
    if !bound.ip().is_loopback() && !config.has_auth() {
        anyhow::bail!(
            "refusing to serve on resolved non-loopback address {bound} without LFM25_API_KEY or LFM25_TENANT_KEYS configured"
        );
    }
    let auth_mode = if !config.tenant_keys.is_empty() {
        "tenant-bearer-bound-namespaces"
    } else if config.api_key.is_some() {
        "bearer"
    } else {
        "loopback-local"
    };
    eprintln!(
        "listening on http://{bound} (Hyper HTTP/1.1 + continuous GPU batching, auth={auth_mode})"
    );
    if config.allow_header_namespaces && config.tenant_keys.is_empty() {
        eprintln!(
            "warning: LFM25_ENABLE_CACHE_NAMESPACES=1 without LFM25_TENANT_KEYS trusts caller-supplied X-Cache-Namespace headers; use only for mutually trusted clients or behind a trusted authenticating reverse proxy"
        );
    }
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    eprintln!("shutdown signal (SIGINT) received; draining active HTTP requests...");
                }
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    eprintln!("shutdown signal (SIGTERM) received; draining active HTTP requests...");
                }
                _ = owner_shutdown_rx.changed() => {
                    eprintln!("GPU owner exited; stopping HTTP frontend...");
                }
            }
        }
        #[cfg(not(unix))]
        {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    eprintln!("shutdown signal received; draining active HTTP requests...");
                }
                _ = owner_shutdown_rx.changed() => {
                    eprintln!("GPU owner exited; stopping HTTP frontend...");
                }
            }
        }
        let _ = shutdown_tx.send(true);
    });
    serve_with_listener(listener, tokenizer, handle, config, shutdown_rx).await
}

async fn serve_with_listener(
    listener: TcpListener,
    tokenizer: Lfm2Tokenizer,
    handle: ServingHandle,
    config: ServerConfig,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Result<()> {
    let max_connections = config.max_connections;
    let connection_permits = Arc::new(Semaphore::new(max_connections));
    let state = ServerState {
        tokenizer: Arc::new(tokenizer),
        handle,
        request_ids: Arc::new(AtomicU64::new(1)),
        tokenization_permits: Arc::new(Semaphore::new(config.max_tokenization_concurrency)),
        rate_limiter: Arc::new(Mutex::new(TokenBucket::new(config.rate_limit_rps))),
        config,
    };

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                break;
            }
            accept_res = listener.accept() => {
                let (stream, _) = accept_res.context("failed to accept HTTP connection")?;
                let _ = stream.set_nodelay(true);
                let Ok(permit) = Arc::clone(&connection_permits).try_acquire_owned() else {
                    drop(stream);
                    continue;
                };
                let state = state.clone();
                let mut conn_shutdown = shutdown_rx.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    let io = TokioIo::new(stream);
                    let service = service_fn(move |req: Request<Incoming>| {
                        let state = state.clone();
                        async move {
                            Ok::<_, std::convert::Infallible>(handle_request(req, state).await)
                        }
                    });
                    let mut conn = Box::pin(
                        http1::Builder::new()
                            .timer(TokioTimer::new())
                            .max_headers(MAX_HEADERS)
                            .header_read_timeout(HEADER_READ_TIMEOUT)
                            .keep_alive(false)
                            .serve_connection(io, service),
                    );
                    let result = tokio::select! {
                        res = conn.as_mut() => res,
                        _ = conn_shutdown.changed() => {
                            conn.as_mut().graceful_shutdown();
                            conn.await
                        }
                    };
                    if let Err(error) = result
                        && !error.is_incomplete_message()
                        && !error.is_canceled()
                    {
                        eprintln!("HTTP connection error: {error}");
                    }
                });
            }
        }
    }
    // Stop accepting new connections first, then await in-flight HTTP tasks up to
    // `GRACEFUL_DRAIN_TIMEOUT` before dropping the final `ServingHandle`.
    drop(listener);
    let drain_permits = u32::try_from(max_connections).unwrap_or(u32::MAX);
    if tokio::time::timeout(
        GRACEFUL_DRAIN_TIMEOUT,
        connection_permits.acquire_many(drain_permits),
    )
    .await
    .is_err()
    {
        eprintln!(
            "warning: graceful HTTP drain timed out after {}s; closing remaining connections",
            GRACEFUL_DRAIN_TIMEOUT.as_secs()
        );
    }
    drop(state);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamProtocol {
    OpenAiSse,
    OllamaNdjson,
}

struct GenerationTask {
    token_ids: Vec<u32>,
    options: crate::engine::GenerationOptions,
    model: String,
    stop: Option<routes::StopCondition>,
    stream: bool,
    is_chat: bool,
    is_structured_json: bool,
    json_schema: Option<serde_json::Value>,
    cache_namespace: u64,
    protocol: StreamProtocol,
}

fn parse_status(status: &str) -> StatusCode {
    status
        .split_whitespace()
        .next()
        .and_then(|code| code.parse::<u16>().ok())
        .and_then(|code| StatusCode::from_u16(code).ok())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

fn apply_security_headers(
    headers: &mut HeaderMap,
    request_origin: Option<&str>,
    config: &ServerConfig,
    is_stream: bool,
) {
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static("default-src 'none'; frame-ancestors 'none'"),
    );
    headers.insert(
        header::HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("camera=(), microphone=(), geolocation=()"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(if is_stream {
            "no-cache, no-store"
        } else {
            "no-store"
        }),
    );

    if let Some(origin) = request_origin
        && config.cors_origins.iter().any(|allowed| allowed == origin)
        && let Ok(val) = HeaderValue::from_str(origin)
    {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, val);
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("Content-Type, Authorization"),
        );
        headers.insert(header::VARY, HeaderValue::from_static("Origin"));
    }
}

fn build_route_response(
    route: routes::RouteResponse,
    request_origin: Option<&str>,
    config: &ServerConfig,
) -> Response<HttpBody> {
    let status = parse_status(route.status);
    let mut builder = Response::builder().status(status);
    if !route.content_type.is_empty() {
        builder = builder.header(header::CONTENT_TYPE, route.content_type);
    }
    let mut resp = builder
        .body(HttpBody::Full(Full::new(Bytes::from(route.body))))
        .unwrap_or_else(|_| {
            Response::builder()
                .status(StatusCode::INTERNAL_SERVER_ERROR)
                .body(HttpBody::Full(Full::new(Bytes::new())))
                .expect("fallback response")
        });
    apply_security_headers(resp.headers_mut(), request_origin, config, false);
    resp
}

/// Authenticates the request and returns the authoritative cache namespace on success.
///
/// When `config.tenant_keys` is configured, the returned namespace is derived
/// strictly from the authenticated tenant identity and caller-supplied
/// `X-Cache-Namespace` headers are ignored (preventing cross-tenant spoofing).
fn authenticate_and_resolve_namespace(
    headers: &HeaderMap,
    path: &str,
    config: &ServerConfig,
) -> Option<u64> {
    if !config.has_auth() {
        // Loopback-only local deployments may run without an API key;
        // non-loopback bindings are rejected at startup unless auth is configured.
        return Some(resolve_header_cache_namespace(headers, config));
    }
    if matches!(path, "/health" | "/v1/health") {
        return Some(crate::cache::DEFAULT_CACHE_NAMESPACE);
    }
    let raw = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())?;
    let token = raw.strip_prefix("Bearer ")?.trim();

    if !config.tenant_keys.is_empty() {
        // Scan all tenant entries without early exit to avoid timing side channels.
        let mut matched_ns: Option<u64> = None;
        for (tenant, secret) in &config.tenant_keys {
            if constant_time_eq(token.as_bytes(), secret.as_bytes()) {
                matched_ns = Some(fnv1a_namespace(tenant));
            }
        }
        if let Some(ns) = matched_ns {
            return Some(ns);
        }
    }

    if let Some(expected) = &config.api_key
        && constant_time_eq(token.as_bytes(), expected.as_bytes())
    {
        return Some(resolve_header_cache_namespace(headers, config));
    }

    None
}

async fn handle_request(req: Request<Incoming>, state: ServerState) -> Response<HttpBody> {
    let request_started = Instant::now();
    let method = req.method().clone();
    let raw_path = req.uri().path().to_string();
    let normalized = raw_path.trim_end_matches('/');
    let normalized_path = if normalized.is_empty() {
        "/"
    } else {
        normalized
    };
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let origin_ref = origin.as_deref();

    if !matches!(method, Method::GET | Method::POST | Method::OPTIONS) {
        return build_route_response(
            routes::error_response(
                "405 Method Not Allowed",
                "HTTP method not allowed",
                "invalid_request_error",
                405,
                None,
            ),
            origin_ref,
            &state.config,
        );
    }

    if method == Method::OPTIONS {
        return build_route_response(routes::cors_preflight(), origin_ref, &state.config);
    }

    let Some(cache_namespace) =
        authenticate_and_resolve_namespace(req.headers(), normalized_path, &state.config)
    else {
        return build_route_response(
            routes::error_response(
                "401 Unauthorized",
                "missing or invalid bearer token",
                "authentication_error",
                401,
                None,
            ),
            origin_ref,
            &state.config,
        );
    };

    if !matches!(normalized_path, "/health" | "/v1/health") {
        let allowed = state
            .rate_limiter
            .lock()
            .map(|mut bucket| bucket.allow())
            .unwrap_or(true);
        if !allowed {
            return build_route_response(
                routes::error_response(
                    "429 Too Many Requests",
                    "rate limit exceeded",
                    "rate_limit_error",
                    429,
                    None,
                ),
                origin_ref,
                &state.config,
            );
        }
    }

    let body_bytes = if method == Method::POST {
        let limited = Limited::new(req.into_body(), MAX_BODY_BYTES);
        match tokio::time::timeout(BODY_READ_TIMEOUT, limited.collect()).await {
            Ok(Ok(collected)) => collected.to_bytes(),
            Ok(Err(_)) => {
                return build_route_response(
                    routes::error_response(
                        "413 Payload Too Large",
                        "request body exceeds maximum allowed size or could not be read",
                        "invalid_request_error",
                        413,
                        None,
                    ),
                    origin_ref,
                    &state.config,
                );
            }
            Err(_) => {
                return build_route_response(
                    routes::error_response(
                        "408 Request Timeout",
                        "timed out reading request body",
                        "timeout_error",
                        408,
                        None,
                    ),
                    origin_ref,
                    &state.config,
                );
            }
        }
    } else {
        Bytes::new()
    };

    let default_model = routes::DEFAULT_MODEL_NAME;
    match (method, normalized_path) {
        (Method::GET, "/health") | (Method::GET, "/v1/health") => {
            if state.handle.is_closed() {
                build_route_response(
                    routes::error_response(
                        "503 Service Unavailable",
                        "GPU owner is not running",
                        "server_error",
                        503,
                        None,
                    ),
                    origin_ref,
                    &state.config,
                )
            } else {
                build_route_response(routes::health(), origin_ref, &state.config)
            }
        }
        (Method::GET, "/version")
        | (Method::GET, "/v1/version")
        | (Method::GET, "/api/version") => {
            build_route_response(routes::version(), origin_ref, &state.config)
        }
        (Method::GET, "/metrics") | (Method::GET, "/v1/metrics") => {
            let body = serde_json::to_string(&state.handle.diagnostics_snapshot())
                .unwrap_or_else(|_| "{}".to_string());
            build_route_response(
                routes::RouteResponse {
                    status: "200 OK",
                    content_type: "application/json",
                    body,
                },
                origin_ref,
                &state.config,
            )
        }
        (Method::GET, "/v1/models") | (Method::GET, "/models") => build_route_response(
            routes::models_list(default_model),
            origin_ref,
            &state.config,
        ),
        (Method::GET, p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            build_route_response(
                routes::model_retrieve(default_model, id),
                origin_ref,
                &state.config,
            )
        }
        (Method::GET, p) if p.starts_with("/models/") => {
            let id = &p["/models/".len()..];
            build_route_response(
                routes::model_retrieve(default_model, id),
                origin_ref,
                &state.config,
            )
        }
        (Method::GET, "/api/tags") => build_route_response(
            routes::ollama_tags(default_model),
            origin_ref,
            &state.config,
        ),
        (Method::POST, "/api/show") => build_route_response(
            routes::ollama_show(&body_bytes, default_model),
            origin_ref,
            &state.config,
        ),
        (Method::POST, "/v1/chat/completions") | (Method::POST, "/chat/completions") => {
            let parsed = match routes::parse_chat_completion(&body_bytes, default_model) {
                Ok(val) => val,
                Err(resp) => return build_route_response(resp, origin_ref, &state.config),
            };
            dispatch_chat_task(
                parsed,
                StreamProtocol::OpenAiSse,
                cache_namespace,
                state,
                request_started,
                origin_ref,
            )
            .await
        }
        (Method::POST, "/v1/completions") | (Method::POST, "/completions") => {
            let parsed = match routes::parse_completion(&body_bytes, default_model) {
                Ok(val) => val,
                Err(resp) => return build_route_response(resp, origin_ref, &state.config),
            };
            dispatch_completion_task(
                parsed,
                StreamProtocol::OpenAiSse,
                cache_namespace,
                state,
                request_started,
                origin_ref,
            )
            .await
        }
        (Method::POST, "/api/chat") => {
            let parsed = match routes::parse_ollama_chat(&body_bytes, default_model) {
                Ok(val) => val,
                Err(resp) => return build_route_response(resp, origin_ref, &state.config),
            };
            dispatch_chat_task(
                parsed,
                StreamProtocol::OllamaNdjson,
                cache_namespace,
                state,
                request_started,
                origin_ref,
            )
            .await
        }
        (Method::POST, "/api/generate") => {
            let parsed = match routes::parse_ollama_generate(&body_bytes, default_model) {
                Ok(val) => val,
                Err(resp) => return build_route_response(resp, origin_ref, &state.config),
            };
            dispatch_completion_task(
                parsed,
                StreamProtocol::OllamaNdjson,
                cache_namespace,
                state,
                request_started,
                origin_ref,
            )
            .await
        }
        _ => build_route_response(
            routes::error_response(
                "404 Not Found",
                &format!("unknown endpoint: {normalized_path}"),
                "invalid_request_error",
                404,
                None,
            ),
            origin_ref,
            &state.config,
        ),
    }
}

async fn tokenize_chat(
    state: &ServerState,
    messages: Vec<crate::tokenizer::ChatMessage>,
    request_started: Instant,
) -> std::result::Result<(Vec<u32>, f64), routes::RouteResponse> {
    let deadline = request_started + state.config.request_timeout;
    let remaining = deadline.saturating_duration_since(Instant::now());
    let _permit = match tokio::time::timeout(remaining, state.tokenization_permits.acquire()).await
    {
        Ok(Ok(p)) => p,
        Ok(Err(_)) => {
            return Err(routes::error_response(
                "503 Service Unavailable",
                "tokenizer pool unavailable",
                "server_error",
                503,
                None,
            ));
        }
        Err(_) => {
            return Err(routes::error_response(
                "504 Gateway Timeout",
                "timed out waiting for tokenizer capacity",
                "timeout_error",
                504,
                None,
            ));
        }
    };
    let started = Instant::now();
    let tokenizer = Arc::clone(&state.tokenizer);
    let remaining = deadline.saturating_duration_since(Instant::now());
    let result = tokio::time::timeout(
        remaining,
        tokio::task::spawn_blocking(move || tokenizer.encode_chat_prompt(&messages)),
    )
    .await;
    match result {
        Ok(Ok(Ok(tokens))) => Ok((tokens, started.elapsed().as_secs_f64() * 1000.0)),
        Ok(Ok(Err(error))) => Err(routes::error_response(
            "400 Bad Request",
            &format!("tokenization failed: {error}"),
            "invalid_request_error",
            400,
            Some("messages"),
        )),
        Ok(Err(_)) => Err(routes::error_response(
            "500 Internal Server Error",
            "tokenizer worker failed",
            "internal_error",
            500,
            None,
        )),
        Err(_) => Err(routes::error_response(
            "504 Gateway Timeout",
            "timed out tokenizing request",
            "timeout_error",
            504,
            None,
        )),
    }
}

async fn tokenize_prompt(
    state: &ServerState,
    prompt: String,
    request_started: Instant,
) -> std::result::Result<(Vec<u32>, f64), routes::RouteResponse> {
    let deadline = request_started + state.config.request_timeout;
    let remaining = deadline.saturating_duration_since(Instant::now());
    let _permit = match tokio::time::timeout(remaining, state.tokenization_permits.acquire()).await
    {
        Ok(Ok(p)) => p,
        Ok(Err(_)) => {
            return Err(routes::error_response(
                "503 Service Unavailable",
                "tokenizer pool unavailable",
                "server_error",
                503,
                None,
            ));
        }
        Err(_) => {
            return Err(routes::error_response(
                "504 Gateway Timeout",
                "timed out waiting for tokenizer capacity",
                "timeout_error",
                504,
                None,
            ));
        }
    };
    let started = Instant::now();
    let tokenizer = Arc::clone(&state.tokenizer);
    let remaining = deadline.saturating_duration_since(Instant::now());
    let result = tokio::time::timeout(
        remaining,
        tokio::task::spawn_blocking(move || tokenizer.encode_completion_prompt(&prompt)),
    )
    .await;
    match result {
        Ok(Ok(Ok(tokens))) => Ok((tokens, started.elapsed().as_secs_f64() * 1000.0)),
        Ok(Ok(Err(error))) => Err(routes::error_response(
            "400 Bad Request",
            &format!("tokenization failed: {error}"),
            "invalid_request_error",
            400,
            Some("prompt"),
        )),
        Ok(Err(_)) => Err(routes::error_response(
            "500 Internal Server Error",
            "tokenizer worker failed",
            "internal_error",
            500,
            None,
        )),
        Err(_) => Err(routes::error_response(
            "504 Gateway Timeout",
            "timed out tokenizing request",
            "timeout_error",
            504,
            None,
        )),
    }
}

async fn dispatch_chat_task(
    parsed: routes::ParsedChatRequest,
    protocol: StreamProtocol,
    cache_namespace: u64,
    state: ServerState,
    request_started: Instant,
    origin_ref: Option<&str>,
) -> Response<HttpBody> {
    let (token_ids, tokenization_ms) =
        match tokenize_chat(&state, parsed.messages, request_started).await {
            Ok(res) => res,
            Err(resp) => return build_route_response(resp, origin_ref, &state.config),
        };
    let task = GenerationTask {
        token_ids,
        options: parsed.options,
        model: parsed.model,
        stop: parsed.stop,
        stream: parsed.stream,
        is_chat: true,
        is_structured_json: parsed.is_structured_json,
        json_schema: parsed.json_schema,
        cache_namespace,
        protocol,
    };
    if task.stream && !task.is_structured_json {
        execute_live_streaming_task(task, state, request_started, origin_ref).await
    } else {
        let route =
            execute_generation_task(task, state.clone(), request_started, tokenization_ms).await;
        build_route_response(route, origin_ref, &state.config)
    }
}

async fn dispatch_completion_task(
    parsed: routes::ParsedCompletionRequest,
    protocol: StreamProtocol,
    cache_namespace: u64,
    state: ServerState,
    request_started: Instant,
    origin_ref: Option<&str>,
) -> Response<HttpBody> {
    let (token_ids, tokenization_ms) =
        match tokenize_prompt(&state, parsed.prompt, request_started).await {
            Ok(res) => res,
            Err(resp) => return build_route_response(resp, origin_ref, &state.config),
        };
    let task = GenerationTask {
        token_ids,
        options: parsed.options,
        model: parsed.model,
        stop: parsed.stop,
        stream: parsed.stream,
        is_chat: false,
        is_structured_json: parsed.is_structured_json,
        json_schema: parsed.json_schema,
        cache_namespace,
        protocol,
    };
    if task.stream && !task.is_structured_json {
        execute_live_streaming_task(task, state, request_started, origin_ref).await
    } else {
        let route =
            execute_generation_task(task, state.clone(), request_started, tokenization_ms).await;
        build_route_response(route, origin_ref, &state.config)
    }
}

fn serving_error_to_route(error: crate::engine::ServingError) -> routes::RouteResponse {
    let (code, err_type) = if error.status.starts_with("400") {
        (400, "invalid_request_error")
    } else if error.status.starts_with("503") {
        (503, "server_error")
    } else {
        (500, "internal_error")
    };
    routes::error_response(error.status, &error.message, err_type, code, None)
}

async fn send_frame_bounded(tx: &mpsc::Sender<Bytes>, deadline: Instant, frame: Bytes) -> bool {
    let budget = deadline
        .saturating_duration_since(Instant::now())
        .min(SLOW_CLIENT_WRITE_TIMEOUT);
    if budget.is_zero() {
        return false;
    }
    matches!(
        tokio::time::timeout(budget, tx.send(frame)).await,
        Ok(Ok(()))
    )
}

async fn execute_live_streaming_task(
    task: GenerationTask,
    state: ServerState,
    request_started: Instant,
    origin_ref: Option<&str>,
) -> Response<HttpBody> {
    let (admit_tx, admit_rx) = oneshot::channel();
    let (response_sender, response_receiver) = oneshot::channel();
    let (token_sender, mut token_receiver) = mpsc::channel(STREAM_TOKEN_CHANNEL_CAPACITY);
    let request_id = state.request_ids.fetch_add(1, Ordering::Relaxed);
    let prompt_tokens = task.token_ids.len();
    let prepared = PreparedRequest {
        request_id,
        token_ids: task.token_ids,
        maximum_new_tokens: task.options.max_new_tokens,
        stop_on_eos: true,
        sampling: task.options.sampling,
        structured_json: structured_json_mode(task.is_structured_json, task.json_schema.as_ref()),
        cache_namespace: task.cache_namespace,
        arrived: request_started,
        admitted: Some(admit_tx),
        response: response_sender,
        token_stream: Some(token_sender),
    };

    if let Err(err) = state.handle.try_submit(prepared) {
        let msg = match err {
            crate::engine::SubmitError::QueueFull(_) => "engine admission queue is full",
            crate::engine::SubmitError::EngineStopped(_) => "GPU owner stopped",
        };
        return build_route_response(
            routes::error_response("503 Service Unavailable", msg, "server_error", 503, None),
            origin_ref,
            &state.config,
        );
    }

    // WAIT for GPU-owner admission confirmation BEFORE sending HTTP 200 OK!
    match tokio::time::timeout(state.config.request_timeout, admit_rx).await {
        Ok(Ok(Ok(()))) => {}
        Ok(Ok(Err(error))) => {
            return build_route_response(serving_error_to_route(error), origin_ref, &state.config);
        }
        Ok(Err(_)) => {
            return build_route_response(
                routes::error_response(
                    "503 Service Unavailable",
                    "GPU owner stopped before admission",
                    "server_error",
                    503,
                    None,
                ),
                origin_ref,
                &state.config,
            );
        }
        Err(_) => {
            return build_route_response(
                routes::error_response(
                    "504 Gateway Timeout",
                    "timed out waiting for GPU admission",
                    "timeout_error",
                    504,
                    None,
                ),
                origin_ref,
                &state.config,
            );
        }
    }

    let (frame_tx, frame_rx) = mpsc::channel::<Bytes>(HTTP_FRAME_CHANNEL_CAPACITY);
    let tokenizer = Arc::clone(&state.tokenizer);
    let deadline = request_started + state.config.request_timeout;
    let created = routes::current_timestamp();
    let req_id_str = if task.is_chat {
        format!("chatcmpl-{:016x}{:08x}", created, request_id)
    } else {
        format!("cmpl-{:016x}{:08x}", created, request_id)
    };
    let model = task.model;
    let is_chat = task.is_chat;
    let protocol = task.protocol;
    let stop_words: Vec<String> = task
        .stop
        .as_ref()
        .map(|s| s.as_vec().into_iter().map(str::to_string).collect())
        .unwrap_or_default();

    tokio::spawn(async move {
        if protocol == StreamProtocol::OpenAiSse && is_chat {
            let role_chunk = routes::format_sse_chat_role_chunk(&req_id_str, &model, created);
            if !send_frame_bounded(&frame_tx, deadline, Bytes::from(role_chunk)).await {
                return;
            }
        }

        let format_delta = |delta: &str| -> String {
            match (protocol, is_chat) {
                (StreamProtocol::OpenAiSse, true) => {
                    routes::format_sse_chat_content_chunk(&req_id_str, &model, created, delta)
                }
                (StreamProtocol::OpenAiSse, false) => {
                    routes::format_sse_text_content_chunk(&req_id_str, &model, created, delta)
                }
                (StreamProtocol::OllamaNdjson, true) => {
                    routes::format_ollama_chat_delta_chunk(&model, delta)
                }
                (StreamProtocol::OllamaNdjson, false) => {
                    routes::format_ollama_generate_delta_chunk(&model, delta)
                }
            }
        };

        let mut decoder = IncrementalDecoder::new(stop_words);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let next_token = tokio::select! {
                biased;
                _ = frame_tx.closed() => {
                    // Client disconnected during prefill or buffered wait -> drop `token_receiver` immediately.
                    return;
                }
                res = tokio::time::timeout(remaining, token_receiver.recv()) => match res {
                    Ok(Some(token)) => token,
                    Ok(None) | Err(_) => break,
                }
            };
            if let Ok(Some(delta)) = decoder.push(&tokenizer, next_token) {
                let chunk = format_delta(&delta);
                if !send_frame_bounded(&frame_tx, deadline, Bytes::from(chunk)).await {
                    // Client disconnected or slow-reader timeout -> drop `token_receiver` immediately to cancel GPU work.
                    return;
                }
            }
            if decoder.stopped() {
                break;
            }
        }

        drop(token_receiver);

        let remaining = deadline.saturating_duration_since(Instant::now());
        let completion = match tokio::time::timeout(remaining, response_receiver).await {
            Ok(Ok(Ok(c))) => c,
            _ => return,
        };

        if !decoder.stopped() && completion.finish_reason == "abort" {
            // Stream was aborted due to slow-consumer backpressure or cancellation;
            // terminate without emitting a non-standard finish_reason or [DONE].
            return;
        }

        if !decoder.stopped()
            && let Ok(Some(tail)) = decoder.finish(&tokenizer)
        {
            let chunk = format_delta(&tail);
            if !send_frame_bounded(&frame_tx, deadline, Bytes::from(chunk)).await {
                return;
            }
        }

        let finish_reason = if decoder.stopped() {
            "stop"
        } else {
            completion.finish_reason
        };
        let completion_tokens = decoder.token_count();
        let usage = routes::Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            generated_tokens: Some(completion.generated_tokens),
            prompt_tokens_details: Some(routes::PromptTokensDetails {
                cached_tokens: completion.cached_prefix_tokens,
            }),
        };
        let total_duration_ns = request_started.elapsed().as_nanos() as u64;
        let prompt_eval_ns = (completion.metrics.prefill_gpu_ms * 1_000_000.0) as u64;
        let eval_ns = (completion.metrics.decode_gpu_ms * 1_000_000.0) as u64;

        let finish_chunk = match (protocol, is_chat) {
            (StreamProtocol::OpenAiSse, true) => routes::format_sse_chat_finish_chunk(
                &req_id_str,
                &model,
                created,
                finish_reason,
                usage,
            ),
            (StreamProtocol::OpenAiSse, false) => routes::format_sse_text_finish_chunk(
                &req_id_str,
                &model,
                created,
                finish_reason,
                usage,
            ),
            (StreamProtocol::OllamaNdjson, true) => routes::format_ollama_chat_finish_chunk(
                &model,
                usage,
                total_duration_ns,
                prompt_eval_ns,
                eval_ns,
            ),
            (StreamProtocol::OllamaNdjson, false) => routes::format_ollama_generate_finish_chunk(
                &model,
                usage,
                total_duration_ns,
                prompt_eval_ns,
                eval_ns,
            ),
        };
        if !send_frame_bounded(&frame_tx, deadline, Bytes::from(finish_chunk)).await {
            return;
        }
        if protocol == StreamProtocol::OpenAiSse {
            let _ =
                send_frame_bounded(&frame_tx, deadline, Bytes::from_static(b"data: [DONE]\n\n"))
                    .await;
        }
    });

    let content_type = match protocol {
        StreamProtocol::OpenAiSse => "text/event-stream; charset=utf-8",
        StreamProtocol::OllamaNdjson => "application/x-ndjson; charset=utf-8",
    };
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .body(HttpBody::Stream(frame_rx))
        .expect("streaming response");
    apply_security_headers(resp.headers_mut(), origin_ref, &state.config, true);
    resp
}

async fn execute_generation_task(
    task: GenerationTask,
    state: ServerState,
    request_started: Instant,
    tokenization_ms: f64,
) -> routes::RouteResponse {
    let (response_sender, response_receiver) = oneshot::channel();
    let request_id = state.request_ids.fetch_add(1, Ordering::Relaxed);
    let prepared = PreparedRequest {
        request_id,
        token_ids: task.token_ids,
        maximum_new_tokens: task.options.max_new_tokens,
        stop_on_eos: true,
        sampling: task.options.sampling,
        structured_json: structured_json_mode(task.is_structured_json, task.json_schema.as_ref()),
        cache_namespace: task.cache_namespace,
        arrived: request_started,
        admitted: None,
        response: response_sender,
        token_stream: None,
    };
    if let Err(err) = state.handle.try_submit(prepared) {
        let msg = match err {
            crate::engine::SubmitError::QueueFull(_) => "engine admission queue is full",
            crate::engine::SubmitError::EngineStopped(_) => "GPU owner stopped",
        };
        return routes::error_response("503 Service Unavailable", msg, "server_error", 503, None);
    }
    match tokio::time::timeout(state.config.request_timeout, response_receiver).await {
        Ok(Ok(Ok(mut completion))) => {
            completion.metrics.tokenization_ms = tokenization_ms;
            let decode_started = Instant::now();
            let tokenizer_worker = Arc::clone(&state.tokenizer);
            let ids = completion.token_ids.clone();
            let text =
                match tokio::task::spawn_blocking(move || tokenizer_worker.decode(&ids)).await {
                    Ok(Ok(decoded)) => decoded,
                    Ok(Err(err)) => {
                        return routes::error_response(
                            "500 Internal Server Error",
                            &format!("detokenization failed: {err}"),
                            "internal_error",
                            500,
                            None,
                        );
                    }
                    Err(_) => {
                        return routes::error_response(
                            "500 Internal Server Error",
                            "detokenizer worker failed",
                            "internal_error",
                            500,
                            None,
                        );
                    }
                };
            completion.metrics.detokenization_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
            completion.metrics.total_ms = request_started.elapsed().as_secs_f64() * 1000.0;
            let total_duration_ns = request_started.elapsed().as_nanos() as u64;
            if task.protocol == StreamProtocol::OllamaNdjson {
                if task.is_chat {
                    routes::ollama_chat_response(
                        task.model,
                        completion,
                        text,
                        task.stop.as_ref(),
                        task.is_structured_json,
                        task.json_schema.as_ref(),
                        task.stream,
                        total_duration_ns,
                    )
                } else {
                    routes::ollama_generate_response(
                        task.model,
                        completion,
                        text,
                        task.stop.as_ref(),
                        task.is_structured_json,
                        task.json_schema.as_ref(),
                        task.stream,
                        total_duration_ns,
                    )
                }
            } else if task.is_chat {
                if task.stream {
                    routes::chat_completion_sse_stream(
                        request_id,
                        &task.model,
                        &completion,
                        &text,
                        task.stop.as_ref(),
                        task.is_structured_json,
                        task.json_schema.as_ref(),
                    )
                } else {
                    routes::chat_completion_response(
                        request_id,
                        task.model,
                        completion,
                        text,
                        task.stop.as_ref(),
                        task.is_structured_json,
                        task.json_schema.as_ref(),
                    )
                }
            } else if task.stream {
                routes::completion_sse_stream(
                    request_id,
                    &task.model,
                    &completion,
                    &text,
                    task.stop.as_ref(),
                    task.is_structured_json,
                    task.json_schema.as_ref(),
                )
            } else {
                routes::completion_response(
                    request_id,
                    task.model,
                    completion,
                    text,
                    task.stop.as_ref(),
                    task.is_structured_json,
                    task.json_schema.as_ref(),
                )
            }
        }
        Ok(Ok(Err(error))) => serving_error_to_route(error),
        Ok(Err(_)) => routes::error_response(
            "503 Service Unavailable",
            "GPU owner stopped",
            "server_error",
            503,
            None,
        ),
        Err(_) => routes::error_response(
            "504 Gateway Timeout",
            "request exceeded server timeout",
            "timeout_error",
            504,
            None,
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[test]
    fn non_loopback_bind_requires_api_key() {
        let no_auth = ServerConfig {
            api_key: None,
            tenant_keys: vec![],
            allow_header_namespaces: false,
            cors_origins: vec![],
            request_timeout: Duration::from_secs(30),
            max_connections: 16,
            max_tokenization_concurrency: 4,
            rate_limit_rps: 100.0,
        };
        assert!(validate_bind_security("127.0.0.1:8088", &no_auth).is_ok());
        assert!(validate_bind_security("localhost:8088", &no_auth).is_ok());
        assert!(validate_bind_security("0.0.0.0:8088", &no_auth).is_err());

        let with_auth = ServerConfig {
            api_key: Some("test-secret".to_string()),
            ..no_auth
        };
        assert!(validate_bind_security("0.0.0.0:8088", &with_auth).is_ok());
    }

    #[tokio::test]
    async fn hyper_server_enforces_security_headers_auth_method_and_streaming_admission_rejection()
    -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let tokenizer = Lfm2Tokenizer::from_model_dir(model_dir)?;
        let (handle, mut rx) = ServingHandle::channel(8);
        // Mock GPU owner that rejects every admission with 503 Overloaded
        tokio::spawn(async move {
            while let Some(req) = rx.recv().await {
                let err = crate::engine::ServingError {
                    status: "503 Service Unavailable",
                    message: "simulated KV overload".to_string(),
                };
                if let Some(admitted) = req.admitted {
                    let _ = admitted.send(Err(err.clone()));
                }
                let _ = req.response.send(Err(err));
            }
        });

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let config = ServerConfig {
            api_key: Some("unit-test-token".to_string()),
            tenant_keys: Vec::new(),
            allow_header_namespaces: false,
            cors_origins: vec!["https://trusted.example".to_string()],
            request_timeout: Duration::from_secs(10),
            max_connections: 32,
            max_tokenization_concurrency: 4,
            rate_limit_rps: 1000.0,
        };
        let server_task = tokio::spawn(serve_with_listener(
            listener,
            tokenizer,
            handle,
            config,
            shutdown_rx,
        ));

        async fn send_raw(addr: SocketAddr, raw: &str) -> Result<String> {
            let mut stream = tokio::net::TcpStream::connect(addr).await?;
            stream.write_all(raw.as_bytes()).await?;
            let mut buf = Vec::new();
            stream.read_to_end(&mut buf).await?;
            Ok(String::from_utf8_lossy(&buf).into_owned())
        }

        // 1. Health endpoint works without auth and includes security headers + no wildcard CORS
        let health = send_raw(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(
            health
                .to_ascii_lowercase()
                .contains("x-content-type-options: nosniff")
        );
        assert!(
            health
                .to_ascii_lowercase()
                .contains("x-frame-options: deny")
        );
        assert!(
            !health
                .to_ascii_lowercase()
                .contains("access-control-allow-origin: *")
        );

        // 2. Disallowed HTTP method returns 405
        let del = send_raw(addr, "DELETE /health HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(del.starts_with("HTTP/1.1 405 Method Not Allowed"));

        // 3. Protected endpoint without bearer token returns 401
        let unauth = send_raw(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n").await?;
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

        // 4. Streaming request rejected by GPU owner returns 503 BEFORE any 200 OK!
        let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":4}"#;
        let stream_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer unit-test-token\r\nOrigin: https://trusted.example\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let rejected = send_raw(addr, &stream_req).await?;
        assert!(
            rejected.starts_with("HTTP/1.1 503 Service Unavailable"),
            "streaming admission rejection must NOT send 200 OK; got: {rejected}"
        );
        assert!(
            rejected
                .to_ascii_lowercase()
                .contains("access-control-allow-origin: https://trusted.example")
        );

        // 5. /metrics and /v1/metrics require Bearer auth and return structured JSON gauges
        for metrics_path in ["/metrics", "/v1/metrics"] {
            let unauth_metrics = send_raw(
                addr,
                &format!("GET {metrics_path} HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            )
            .await?;
            assert!(
                unauth_metrics.starts_with("HTTP/1.1 401 Unauthorized"),
                "expected 401 on unauthenticated {metrics_path}, got: {unauth_metrics}"
            );
            let auth_metrics = send_raw(
                addr,
                &format!(
                    "GET {metrics_path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer unit-test-token\r\n\r\n"
                ),
            )
            .await?;
            assert!(
                auth_metrics.starts_with("HTTP/1.1 200 OK"),
                "expected 200 on authenticated {metrics_path}, got: {auth_metrics}"
            );
            assert!(auth_metrics.contains("\"admitted_total\""));
            assert!(auth_metrics.contains("\"kv_total_pages\""));
            assert!(auth_metrics.contains("\"regime_calibration\""));
        }

        let _ = shutdown_tx.send(true);
        let _ = server_task.await?;
        Ok(())
    }

    #[test]
    fn tenant_keys_bind_cache_namespace_and_ignore_spoofed_header() {
        let config = ServerConfig {
            api_key: None,
            tenant_keys: vec![
                ("tenant-alpha".to_string(), "secret-alpha".to_string()),
                ("tenant-beta".to_string(), "secret-beta".to_string()),
            ],
            allow_header_namespaces: true,
            cors_origins: Vec::new(),
            request_timeout: Duration::from_secs(10),
            max_connections: 32,
            max_tokenization_concurrency: 4,
            rate_limit_rps: 100.0,
        };
        let mut headers = HeaderMap::new();
        headers.insert(
            header::AUTHORIZATION,
            header::HeaderValue::from_static("Bearer secret-alpha"),
        );
        // Caller attempts to spoof tenant-beta via X-Cache-Namespace header
        headers.insert(
            "x-cache-namespace",
            header::HeaderValue::from_static("tenant-beta"),
        );
        let ns_alpha =
            authenticate_and_resolve_namespace(&headers, "/v1/chat/completions", &config)
                .expect("valid tenant-alpha key");
        assert_eq!(ns_alpha, fnv1a_namespace("tenant-alpha"));
        assert_ne!(ns_alpha, fnv1a_namespace("tenant-beta"));

        // Invalid token rejected even if header is present
        headers.insert(
            header::AUTHORIZATION,
            header::HeaderValue::from_static("Bearer wrong-secret"),
        );
        assert!(
            authenticate_and_resolve_namespace(&headers, "/v1/chat/completions", &config).is_none()
        );
    }

    #[test]
    fn tenant_keys_and_auth_config_fail_closed_on_malformed_or_ambiguous_inputs() {
        // Valid parsing
        let ok = parse_tenant_keys("alpha:sec-a, beta:sec-b:withcolon").expect("valid tenant keys");
        assert_eq!(ok.len(), 2);
        assert_eq!(ok[1], ("beta".to_string(), "sec-b:withcolon".to_string()));

        // Malformed / empty / duplicate tenant keys must all fail closed
        for bad in [
            "",
            "   ",
            "missing_colon",
            "alpha:sec-a,",
            ":empty-tenant",
            "empty-secret:",
            "alpha:   ",
            "alpha:sec1,alpha:sec2",
            "alpha:shared-secret,beta:shared-secret",
        ] {
            assert!(
                parse_tenant_keys(bad).is_err(),
                "expected parse_tenant_keys({bad:?}) to fail closed"
            );
        }

        // Ambiguous combined API key + tenant keys must fail closed
        let both_auth = ServerConfig {
            api_key: Some("global-key".to_string()),
            tenant_keys: vec![("alpha".to_string(), "sec-a".to_string())],
            allow_header_namespaces: false,
            cors_origins: Vec::new(),
            request_timeout: Duration::from_secs(10),
            max_connections: 32,
            max_tokenization_concurrency: 4,
            rate_limit_rps: 100.0,
        };
        assert!(both_auth.validate_auth_configuration().is_err());

        // Ambiguous tenant keys + header namespace mode must fail closed
        let both_ns = ServerConfig {
            api_key: None,
            tenant_keys: vec![("alpha".to_string(), "sec-a".to_string())],
            allow_header_namespaces: true,
            cors_origins: Vec::new(),
            request_timeout: Duration::from_secs(10),
            max_connections: 32,
            max_tokenization_concurrency: 4,
            rate_limit_rps: 100.0,
        };
        assert!(both_ns.validate_auth_configuration().is_err());
    }
}
