//! Pluggable scoped fork-join parallel executor seam and lock-free process-wide concurrency budget.
//!
//! Decouples multi-core CPU scheduling for large BPE and JSON unescaping passes from raw OS threads,
//! enabling multi-tenant gateways to enforce process-wide worker budgets or plug in custom pools.

use std::any::Any;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock};

/// Pluggable process-wide concurrency budget and scoped fork-join executor seam.
///
/// Controls how `spolia` executes multi-core CPU stages (such as large-payload BPE tokenization
/// and parallel JSON large-string unescaping). Every stage closure drains lock-free work-stealing
/// cursors, so any granted concurrency (`1..=max_workers`, including sequential execution on the
/// calling thread) completes deterministically with zero deadlock risk.
pub trait ParallelExecutor: Send + Sync + std::fmt::Debug {
    /// Runs each work-stealing stage in `stages` to completion across `1..=max_workers` threads.
    ///
    /// All threads executing `stages[i]` MUST finish before any thread begins `stages[i + 1]`,
    /// and every stage MUST finish before `execute_stages` returns.
    fn execute_stages(&self, max_workers: usize, stages: &[&(dyn Fn() + Sync)]);

    /// Runs a single work-stealing stage across `1..=max_workers` threads.
    fn execute(&self, max_workers: usize, stage: &(dyn Fn() + Sync)) {
        self.execute_stages(max_workers, &[stage]);
    }
}

/// Runs `stages` across `team_size` scoped OS threads (`1` = zero-spawn inline execution).
///
/// Catches worker panics across multi-stage barriers so sibling threads never deadlock waiting on
/// a barrier, skips remaining stages once aborted, and resumes the first panic after all workers join.
pub(crate) fn run_scoped_stages(team_size: usize, stages: &[&(dyn Fn() + Sync)]) {
    if stages.is_empty() {
        return;
    }
    if team_size <= 1 {
        for stage in stages {
            stage();
        }
        return;
    }

    let barrier = (stages.len() > 1).then(|| Barrier::new(team_size));
    let aborted = AtomicBool::new(false);
    let first_panic: Mutex<Option<Box<dyn Any + Send + 'static>>> = Mutex::new(None);
    let record_panic = |payload: Box<dyn Any + Send + 'static>| {
        aborted.store(true, Ordering::Release);
        if let Ok(mut guard) = first_panic.lock()
            && guard.is_none()
        {
            *guard = Some(payload);
        }
    };
    let run_worker = || {
        for (idx, stage) in stages.iter().enumerate() {
            if idx > 0
                && let Some(ref b) = barrier
            {
                b.wait();
            }
            if aborted.load(Ordering::Acquire) {
                continue;
            }
            if let Err(payload) = catch_unwind(AssertUnwindSafe(stage)) {
                record_panic(payload);
            }
        }
    };

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(team_size - 1);
        for _ in 0..(team_size - 1) {
            handles.push(scope.spawn(run_worker));
        }
        run_worker();
        for handle in handles {
            if let Err(payload) = handle.join() {
                record_panic(payload);
            }
        }
    });

    if let Some(payload) = first_panic.into_inner().unwrap_or(None) {
        resume_unwind(payload);
    }
}

static HOST_PARALLELISM: OnceLock<usize> = OnceLock::new();

#[inline]
fn host_parallelism() -> usize {
    *HOST_PARALLELISM
        .get_or_init(|| std::thread::available_parallelism().map_or(1, NonZeroUsize::get))
}

/// Default zero-allocation scoped thread executor bounded only by per-call `max_workers` and host cores.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScopedParallelExecutor;

impl ParallelExecutor for ScopedParallelExecutor {
    fn execute_stages(&self, max_workers: usize, stages: &[&(dyn Fn() + Sync)]) {
        if stages.is_empty() {
            return;
        }
        let workers = host_parallelism().min(max_workers.max(1));
        run_scoped_stages(workers, stages);
    }
}

struct PermitGuard<'a> {
    available: &'a AtomicUsize,
    count: usize,
}

impl Drop for PermitGuard<'_> {
    fn drop(&mut self) {
        if self.count > 0 {
            self.available.fetch_add(self.count, Ordering::Release);
        }
    }
}

/// Lock-free, non-blocking process-wide concurrency budget shared across concurrent [`crate::Engine`]s.
///
/// Caps total concurrent parallel worker slots across all in-flight requests in a process without
/// ever blocking caller threads: when the global budget is saturated, excess callers gracefully run
/// single-threaded inline with zero extra OS thread spawns.
#[derive(Debug)]
pub struct BoundedParallelExecutor {
    max_workers: usize,
    available: AtomicUsize,
}

impl BoundedParallelExecutor {
    /// Creates a new process-wide concurrency budget allowing at most `max_concurrent_workers`
    /// active parallel worker slots across all callers (`0` is clamped to `1`).
    #[must_use]
    pub fn new(max_concurrent_workers: usize) -> Self {
        let cap = max_concurrent_workers.max(1);
        Self {
            max_workers: cap,
            available: AtomicUsize::new(cap),
        }
    }

    /// Creates a shared `Arc<Self>` suitable for passing to multiple [`crate::EngineBuilder`]s.
    #[must_use]
    pub fn shared(max_concurrent_workers: usize) -> Arc<Self> {
        Arc::new(Self::new(max_concurrent_workers))
    }

    /// Returns the configured process-wide concurrent worker budget (`>= 1`).
    #[must_use]
    pub const fn max_concurrent_workers(&self) -> usize {
        self.max_workers
    }

    /// Returns the number of worker permits currently available.
    #[must_use]
    pub fn available_workers(&self) -> usize {
        self.available.load(Ordering::Acquire)
    }

    /// Returns the number of worker permits currently acquired by in-flight passes.
    #[must_use]
    pub fn active_workers(&self) -> usize {
        self.max_workers.saturating_sub(self.available_workers())
    }

    fn acquire_up_to(&self, desired: usize) -> (usize, PermitGuard<'_>) {
        let want = desired.max(1).min(self.max_workers).min(host_parallelism());
        let mut cur = self.available.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                return (
                    1,
                    PermitGuard {
                        available: &self.available,
                        count: 0,
                    },
                );
            }
            let take = cur.min(want);
            match self.available.compare_exchange_weak(
                cur,
                cur - take,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return (
                        take.max(1),
                        PermitGuard {
                            available: &self.available,
                            count: take,
                        },
                    );
                }
                Err(next) => cur = next,
            }
        }
    }
}

impl ParallelExecutor for BoundedParallelExecutor {
    fn execute_stages(&self, max_workers: usize, stages: &[&(dyn Fn() + Sync)]) {
        if stages.is_empty() {
            return;
        }
        let (team_size, _guard) = self.acquire_up_to(max_workers);
        run_scoped_stages(team_size, stages);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_stage_worker_panic_unblocks_barrier_skips_later_stages_and_restores_permits() {
        for panic_slot in [0usize, 2usize] {
            let exec = BoundedParallelExecutor::new(4);
            let worker_ids = AtomicUsize::new(0);
            let stage1_runs = AtomicUsize::new(0);
            let stage2_runs = AtomicUsize::new(0);
            let s0 = || {
                let id = worker_ids.fetch_add(1, Ordering::Relaxed);
                assert!(id != panic_slot, "synthetic stage0 panic on slot {id}");
            };
            let s1 = || {
                stage1_runs.fetch_add(1, Ordering::Relaxed);
            };
            let s2 = || {
                stage2_runs.fetch_add(1, Ordering::Relaxed);
            };
            let caught = catch_unwind(AssertUnwindSafe(|| {
                let (team_size, _guard) = exec.acquire_up_to(4);
                run_scoped_stages(team_size.max(3), &[&s0, &s1, &s2]);
            }));
            let payload = caught.expect_err("panic must propagate out of scoped stages");
            let msg = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("synthetic stage0 panic"),
                "unexpected panic payload: {msg}"
            );
            assert_eq!(stage1_runs.load(Ordering::Acquire), 0);
            assert_eq!(stage2_runs.load(Ordering::Acquire), 0);
            assert_eq!(exec.available_workers(), 4);
        }
    }

    #[test]
    fn single_stage_spawned_worker_panic_propagates_instead_of_being_swallowed() {
        let worker_ids = AtomicUsize::new(0);
        let stage = || {
            let id = worker_ids.fetch_add(1, Ordering::Relaxed);
            assert!(id != 2, "spawned worker boom");
        };
        let caught = catch_unwind(AssertUnwindSafe(|| {
            run_scoped_stages(3, &[&stage]);
        }));
        let payload = caught.expect_err("spawned worker panic must propagate");
        let msg = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert_eq!(msg, "spawned worker boom");
    }
}
