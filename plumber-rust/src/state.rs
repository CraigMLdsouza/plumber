//! Embedded cross-request state store (PRD FR-2).
//!
//! Sliding-window counters keyed by (tenant, rule). Timestamps are pruned
//! lazily on access; the map is bounded by sweeping stale keys periodically
//! from `check` itself (no background task needed for correctness).

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct StateStore {
    inner: Mutex<HashMap<(String, String), Vec<Instant>>>,
}

impl StateStore {
    pub fn new() -> Self {
        StateStore::default()
    }

    /// Record a hit for (tenant, rule) if under `limit` hits inside
    /// `window`; returns true when allowed. `limit == 0` means unlimited
    /// (still counted, so the window data stays available for telemetry).
    pub fn check_and_record(&self, tenant: &str, rule: &str, limit: usize, window: Duration) -> bool {
        let now = Instant::now();
        let cutoff = now.checked_sub(window).unwrap_or(now);
        let mut map = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        // Opportunistic sweep so abandoned tenants don't grow the map forever.
        if map.len() > 4096 {
            map.retain(|_, ts| ts.iter().any(|t| *t > cutoff));
        }
        let entry = map
            .entry((tenant.to_string(), rule.to_string()))
            .or_default();
        entry.retain(|t| *t > cutoff);
        if limit > 0 && entry.len() >= limit {
            return false;
        }
        entry.push(now);
        true
    }

    /// Current hit count inside the window (no recording).
    pub fn count(&self, tenant: &str, rule: &str, window: Duration) -> usize {
        let now = Instant::now();
        let cutoff = now.checked_sub(window).unwrap_or(now);
        let mut map = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match map.get_mut(&(tenant.to_string(), rule.to_string())) {
            Some(ts) => {
                ts.retain(|t| *t > cutoff);
                ts.len()
            }
            None => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enforces_limit_and_isolates_tenants() {
        let s = StateStore::new();
        let w = Duration::from_secs(60);
        assert!(s.check_and_record("a", "r1", 2, w));
        assert!(s.check_and_record("a", "r1", 2, w));
        assert!(!s.check_and_record("a", "r1", 2, w));
        assert!(s.check_and_record("b", "r1", 2, w), "other tenant unaffected");
        assert!(s.check_and_record("a", "r2", 2, w), "other rule unaffected");
        assert_eq!(s.count("a", "r1", w), 2);
    }

    #[test]
    fn window_expiry_allows_again() {
        let s = StateStore::new();
        let w = Duration::from_millis(30);
        assert!(s.check_and_record("a", "r", 1, w));
        assert!(!s.check_and_record("a", "r", 1, w));
        std::thread::sleep(Duration::from_millis(40));
        assert!(s.check_and_record("a", "r", 1, w));
    }

    #[test]
    fn concurrent_limit_exhaustion_is_exact() {
        // 16 threads race for a limit of 5: exactly 5 may win, never more.
        use std::sync::{Arc, Barrier};
        let s = Arc::new(StateStore::new());
        let barrier = Arc::new(Barrier::new(16));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let s = s.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                s.check_and_record("t", "r", 5, Duration::from_secs(60))
            }));
        }
        let allowed = handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter(|allowed| *allowed)
            .count();
        assert_eq!(allowed, 5, "limit must be enforced exactly under contention");
        assert_eq!(s.count("t", "r", Duration::from_secs(60)), 5);
    }

    #[test]
    fn unlimited_does_not_block() {
        let s = StateStore::new();
        let w = Duration::from_secs(60);
        for _ in 0..100 {
            assert!(s.check_and_record("t", "r", 0, w));
        }
        assert_eq!(s.count("t", "r", w), 100);
    }
}
