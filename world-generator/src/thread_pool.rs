//! Zero-dependency persistent scoped thread pool for parallel batch simulation.
//!
//! Sized by default to [`default_thread_count`] (`std::thread::available_parallelism()`), which
//! returns the maximum useful worker thread count for the current machine. Spawns `N - 1`
//! persistent background threads once and runs chunk 0 on the calling thread so all `N` cores
//! execute in parallel with microsecond-level dispatch overhead per batch.

use std::any::Any;
use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Return the maximum useful thread pool size for the current host (`available_parallelism`,
/// falling back to `1` if unavailable).
pub fn default_thread_count() -> usize {
    thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
}

#[derive(Clone, Copy)]
struct DispatchJob {
    /// Type-erased function pointer `fn(env: *const (), worker_id: usize, num_workers: usize)`.
    run: fn(*const (), usize, usize),
    /// Type-erased pointer to the stack-pinned closure/slice environment (valid until all workers
    /// finish this generation).
    env: *const (),
    /// Active number of workers participating in this generation (`<= pool.num_threads`).
    active_workers: usize,
}

// SAFETY: `DispatchJob` is only read by workers during a single `execute_chunks` call while the
// calling thread is blocked waiting for every participating worker to finish. All borrowed data
// inside `env` satisfies `Sync` / disjoint `&mut` slice invariants enforced by `execute_chunks`.
unsafe impl Send for DispatchJob {}
unsafe impl Sync for DispatchJob {}

struct SharedDispatch {
    generation: u64,
    shutdown: bool,
    job: Option<DispatchJob>,
    panic_payload: Option<Box<dyn Any + Send + 'static>>,
}

struct PoolState {
    dispatch: Mutex<SharedDispatch>,
    work_cv: Condvar,
    done_cv: Condvar,
    remaining_bg: AtomicUsize,
}

/// Persistent worker pool executing disjoint mutable batch chunks across `num_threads` cores.
pub struct BatchThreadPool {
    num_threads: usize,
    state: Arc<PoolState>,
    workers: Vec<JoinHandle<()>>,
}

impl BatchThreadPool {
    /// Construct a new thread pool with `num_threads` total workers (including the calling thread).
    /// Values `< 1` are clamped to `1` (inline single-threaded execution).
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let state = Arc::new(PoolState {
            dispatch: Mutex::new(SharedDispatch {
                generation: 0,
                shutdown: false,
                job: None,
                panic_payload: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            remaining_bg: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for worker_id in 1..num_threads {
            let worker_state = Arc::clone(&state);
            let handle = thread::Builder::new()
                .name(format!("sim-batch-worker-{worker_id}"))
                .spawn(move || worker_loop(worker_id, worker_state))
                .expect("failed to spawn simulation batch worker thread");
            workers.push(handle);
        }

        Self {
            num_threads,
            state,
            workers,
        }
    }

    /// Construct a new thread pool sized to [`default_thread_count`].
    pub fn for_host() -> Self {
        Self::new(default_thread_count())
    }

    /// Total number of worker threads (including the calling thread).
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Split `items` into up to `num_threads` contiguous disjoint chunks and execute `f(chunk_offset, chunk)`
    /// across the thread pool, blocking until every chunk has completed.
    pub fn execute_chunks<T, F>(&self, items: &mut [T], f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        let total = items.len();
        if total == 0 {
            return;
        }
        let active_workers = self.num_threads.min(total);
        if active_workers <= 1 {
            f(0, items);
            return;
        }

        struct ChunkEnv<'a, T, F> {
            base_ptr: *mut T,
            total_len: usize,
            func: &'a F,
        }

        // SAFETY: Each worker_id in `0..active_workers` constructs a strictly disjoint mutable
        // sub-slice `[start..end)` of `base_ptr[0..total_len]`, and `T: Send`, `F: Sync`.
        unsafe impl<T: Send, F: Sync> Sync for ChunkEnv<'_, T, F> {}

        fn run_chunk<T: Send, F: Fn(usize, &mut [T]) + Sync>(
            env_ptr: *const (),
            worker_id: usize,
            active_workers: usize,
        ) {
            // SAFETY: `env_ptr` points to `ChunkEnv` pinned on the caller's stack for the entire
            // lifetime of this generation.
            let env = unsafe { &*(env_ptr as *const ChunkEnv<'_, T, F>) };
            let base = env.total_len / active_workers;
            let rem = env.total_len % active_workers;
            let start = worker_id * base + worker_id.min(rem);
            let len = base + usize::from(worker_id < rem);
            if len == 0 {
                return;
            }
            // SAFETY: Ranges `[start, start + len)` partition `0..env.total_len` with zero overlap.
            let slice = unsafe { std::slice::from_raw_parts_mut(env.base_ptr.add(start), len) };
            (env.func)(start, slice);
        }

        let env = ChunkEnv {
            base_ptr: items.as_mut_ptr(),
            total_len: total,
            func: &f,
        };
        let bg_count = active_workers - 1;
        let job = DispatchJob {
            run: run_chunk::<T, F>,
            env: (&raw const env) as *const (),
            active_workers,
        };

        // Publish job to background workers.
        {
            let mut guard = self.state.dispatch.lock().unwrap();
            guard.panic_payload = None;
            guard.job = Some(job);
            guard.generation = guard.generation.wrapping_add(1);
            self.state.remaining_bg.store(bg_count, Ordering::Release);
            self.state.work_cv.notify_all();
        }

        // Execute worker 0 chunk directly on the calling thread.
        let main_result = panic::catch_unwind(AssertUnwindSafe(|| {
            run_chunk::<T, F>(job.env, 0, active_workers);
        }));

        // Wait for all background workers to complete before `env` / `items` leave scope.
        // Brief spin before parking on Condvar minimizes wakeup latency on fast batches.
        let mut spins = 0u32;
        while self.state.remaining_bg.load(Ordering::Acquire) != 0 {
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let mut guard = self.state.dispatch.lock().unwrap();
                while self.state.remaining_bg.load(Ordering::Acquire) != 0 {
                    guard = self.state.done_cv.wait(guard).unwrap();
                }
                break;
            }
        }

        // Clear the job pointer and propagate any panic from main or worker threads.
        let bg_panic = {
            let mut guard = self.state.dispatch.lock().unwrap();
            guard.job = None;
            guard.panic_payload.take()
        };

        if let Err(payload) = main_result {
            panic::resume_unwind(payload);
        }
        if let Some(payload) = bg_panic {
            panic::resume_unwind(payload);
        }
    }
}

fn worker_loop(worker_id: usize, state: Arc<PoolState>) {
    let mut seen_gen = 0u64;
    loop {
        let job = {
            let mut guard = state.dispatch.lock().unwrap();
            while !guard.shutdown && guard.generation == seen_gen {
                guard = state.work_cv.wait(guard).unwrap();
            }
            if guard.shutdown {
                return;
            }
            seen_gen = guard.generation;
            guard.job
        };

        if let Some(job) = job
            && worker_id < job.active_workers
        {
            let res = panic::catch_unwind(AssertUnwindSafe(|| {
                (job.run)(job.env, worker_id, job.active_workers);
            }));
            if let Err(payload) = res {
                let mut guard = state.dispatch.lock().unwrap();
                if guard.panic_payload.is_none() {
                    guard.panic_payload = Some(payload);
                }
            }
            if state.remaining_bg.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = state.dispatch.lock().unwrap();
                state.done_cv.notify_one();
            }
        }
    }
}

impl Drop for BatchThreadPool {
    fn drop(&mut self) {
        {
            let mut guard = self.state.dispatch.lock().unwrap();
            guard.shutdown = true;
            self.state.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{BatchThreadPool, default_thread_count};

    #[test]
    fn default_thread_count_is_positive() {
        assert!(default_thread_count() >= 1);
    }

    #[test]
    fn execute_chunks_matches_sequential_across_thread_counts_and_sizes() {
        for num_threads in [1, 2, 3, 4, 8] {
            let pool = BatchThreadPool::new(num_threads);
            assert_eq!(pool.num_threads(), num_threads);

            for len in [0, 1, 2, 7, 17, 1_000, 1_003] {
                let mut data = vec![0usize; len];
                pool.execute_chunks(&mut data, |offset, chunk| {
                    for (i, slot) in chunk.iter_mut().enumerate() {
                        let idx = offset + i;
                        *slot = idx.wrapping_mul(31).wrapping_add(7);
                    }
                });
                let expected: Vec<usize> = (0..len)
                    .map(|idx| idx.wrapping_mul(31).wrapping_add(7))
                    .collect();
                assert_eq!(data, expected, "mismatch for threads={num_threads}, len={len}");
            }
        }
    }
}
