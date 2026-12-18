//! Low-cardinality Prometheus metrics for the Plumber Core data plane.
//!
//! No tenant IDs, request paths, model names, prompts, tool names or other
//! user-controlled labels are exported. The metrics endpoint is intended to
//! be scraped over the same private network as the proxy.

use axum::http::StatusCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

const LATENCY_BUCKETS_MS: [u64; 10] = [5, 10, 25, 50, 100, 250, 500, 1_000, 2_500, 5_000];

pub struct Metrics {
    requests_total: AtomicU64,
    active_requests: AtomicU64,
    responses_2xx: AtomicU64,
    responses_3xx: AtomicU64,
    responses_4xx: AtomicU64,
    responses_5xx: AtomicU64,
    responses_other: AtomicU64,
    latency_bucket_counts: [AtomicU64; 10],
    latency_count: AtomicU64,
    latency_sum_micros: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            active_requests: AtomicU64::new(0),
            responses_2xx: AtomicU64::new(0),
            responses_3xx: AtomicU64::new(0),
            responses_4xx: AtomicU64::new(0),
            responses_5xx: AtomicU64::new(0),
            responses_other: AtomicU64::new(0),
            latency_bucket_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            latency_count: AtomicU64::new(0),
            latency_sum_micros: AtomicU64::new(0),
        }
    }
}

impl Metrics {
    /// Start tracking one proxy request. The guard records latency and active
    /// request gauge cleanup even when the handler returns early.
    pub fn start_request(self: &Arc<Self>) -> RequestGuard {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.active_requests.fetch_add(1, Ordering::Relaxed);
        RequestGuard {
            metrics: self.clone(),
            started: Instant::now(),
        }
    }

    pub fn record_response(&self, status: StatusCode) {
        match status.as_u16() {
            200..=299 => { self.responses_2xx.fetch_add(1, Ordering::Relaxed); }
            300..=399 => { self.responses_3xx.fetch_add(1, Ordering::Relaxed); }
            400..=499 => { self.responses_4xx.fetch_add(1, Ordering::Relaxed); }
            500..=599 => { self.responses_5xx.fetch_add(1, Ordering::Relaxed); }
            _ => { self.responses_other.fetch_add(1, Ordering::Relaxed); }
        }
    }

    fn record_duration(&self, elapsed_micros: u64) {
        let elapsed_ms = elapsed_micros / 1_000;
        for (index, bound_ms) in LATENCY_BUCKETS_MS.iter().enumerate() {
            if elapsed_ms <= *bound_ms {
                self.latency_bucket_counts[index].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.latency_count.fetch_add(1, Ordering::Relaxed);
        self.latency_sum_micros.fetch_add(elapsed_micros, Ordering::Relaxed);
    }

    /// Render the Prometheus text exposition format with a stable set of
    /// bounded labels. Metrics scrape traffic itself is not counted.
    pub fn render(&self) -> String {
        let mut out = String::with_capacity(2_048);
        out.push_str("# HELP plumber_http_requests_total Total proxy requests received by Core.\n");
        out.push_str("# TYPE plumber_http_requests_total counter\n");
        out.push_str(&format!(
            "plumber_http_requests_total {}\n",
            self.requests_total.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP plumber_http_active_requests Proxy requests currently being processed.\n");
        out.push_str("# TYPE plumber_http_active_requests gauge\n");
        out.push_str(&format!(
            "plumber_http_active_requests {}\n",
            self.active_requests.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP plumber_http_responses_total Proxy responses by HTTP status class.\n");
        out.push_str("# TYPE plumber_http_responses_total counter\n");
        for (label, value) in [
            ("2xx", self.responses_2xx.load(Ordering::Relaxed)),
            ("3xx", self.responses_3xx.load(Ordering::Relaxed)),
            ("4xx", self.responses_4xx.load(Ordering::Relaxed)),
            ("5xx", self.responses_5xx.load(Ordering::Relaxed)),
            ("other", self.responses_other.load(Ordering::Relaxed)),
        ] {
            out.push_str(&format!(
                "plumber_http_responses_total{{status_class=\"{label}\"}} {value}\n"
            ));
        }

        out.push_str("# HELP plumber_http_request_duration_milliseconds Proxy request duration in milliseconds.\n");
        out.push_str("# TYPE plumber_http_request_duration_milliseconds histogram\n");
        for (index, bound_ms) in LATENCY_BUCKETS_MS.iter().enumerate() {
            out.push_str(&format!(
                "plumber_http_request_duration_milliseconds_bucket{{le=\"{bound_ms}\"}} {}\n",
                self.latency_bucket_counts[index].load(Ordering::Relaxed)
            ));
        }
        let count = self.latency_count.load(Ordering::Relaxed);
        out.push_str(&format!(
            "plumber_http_request_duration_milliseconds_bucket{{le=\"+Inf\"}} {count}\n"
        ));
        out.push_str(&format!(
            "plumber_http_request_duration_milliseconds_sum {:.3}\n",
            self.latency_sum_micros.load(Ordering::Relaxed) as f64 / 1_000.0
        ));
        out.push_str(&format!(
            "plumber_http_request_duration_milliseconds_count {count}\n"
        ));
        out
    }
}

pub struct RequestGuard {
    metrics: Arc<Metrics>,
    started: Instant,
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
        let micros = self.started.elapsed().as_micros().min(u64::MAX as u128) as u64;
        self.metrics.record_duration(micros);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_prometheus_metrics_without_high_cardinality_labels() {
        let metrics = Arc::new(Metrics::default());
        let guard = metrics.start_request();
        metrics.record_response(StatusCode::TOO_MANY_REQUESTS);
        drop(guard);

        let rendered = metrics.render();
        assert!(rendered.contains("plumber_http_requests_total 1\n"));
        assert!(rendered.contains("plumber_http_active_requests 0\n"));
        assert!(rendered.contains("plumber_http_responses_total{status_class=\"4xx\"} 1\n"));
        assert!(rendered.contains("plumber_http_request_duration_milliseconds_count 1\n"));
        assert!(rendered.contains("plumber_http_request_duration_milliseconds_bucket{le=\"+Inf\"} 1\n"));
        assert!(!rendered.contains("tenant"));
        assert!(!rendered.contains("path"));
        assert!(!rendered.contains("prompt"));
    }

    #[test]
    fn counts_each_response_class() {
        let metrics = Metrics::default();
        for status in [
            StatusCode::OK,
            StatusCode::FOUND,
            StatusCode::FORBIDDEN,
            StatusCode::BAD_GATEWAY,
        ] {
            metrics.record_response(status);
        }
        let rendered = metrics.render();
        assert!(rendered.contains("status_class=\"2xx\"} 1"));
        assert!(rendered.contains("status_class=\"3xx\"} 1"));
        assert!(rendered.contains("status_class=\"4xx\"} 1"));
        assert!(rendered.contains("status_class=\"5xx\"} 1"));
    }
}
