//! A pool of threads that share the work of one kernel.
//!
//! Work is cut into several parts for each thread, and whoever is free takes the next one. Processors
//! mix fast and slow cores, so equal shares would leave the fast ones waiting.
//!
//! The thread that asks for the work helps too, so a job always finishes, even if no worker is there.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

const PARTS_PER_THREAD: usize = 4;

/// How long to keep checking before going to sleep. A program is many short kernels in a row, and
/// waking a sleeping thread takes about this long.
const SPIN: Duration = Duration::from_micros(20);

/// `work(start, end)` returns 0, or a code that says what went wrong.
type Work = dyn Fn(i64, i64) -> i32 + Sync;

struct Job {
    /// Only valid until the last part is finished.
    work: *const Work,
    size: usize,
    parts: usize,
    next: AtomicUsize,
    finished: AtomicUsize,
    /// The failed part that comes first, and its code.
    error: Mutex<Option<(usize, i32)>>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    caller: Thread,
}

// Safety: `work` can be called from any thread, because `Work` is `Sync`. Everything else is safe to
// share already.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Takes parts until there are none left.
    fn help(&self) {
        loop {
            let part = self.next.fetch_add(1, Ordering::Relaxed);
            if part >= self.parts {
                return;
            }
            let edge = |part: usize| (self.size * part / self.parts) as i64;
            // Safety: `Pool::run` waits for this part, so the work it was given still exists.
            let work = unsafe { &*self.work };
            match catch_unwind(AssertUnwindSafe(|| work(edge(part), edge(part + 1)))) {
                Ok(0) => {}
                Ok(code) => {
                    let mut error = lock(&self.error);
                    if error.is_none_or(|(first, _)| part < first) {
                        *error = Some((part, code));
                    }
                }
                Err(panic) => *lock(&self.panic) = Some(panic),
            }
            // `Release` here and `Acquire` in `done` make everything written by the part visible.
            if self.finished.fetch_add(1, Ordering::Release) + 1 == self.parts {
                self.caller.unpark();
            }
        }
    }

    fn done(&self) -> bool {
        self.finished.load(Ordering::Acquire) == self.parts
    }
}

/// What the workers look at to find out what to do.
#[derive(Default)]
struct Board {
    job: Option<Arc<Job>>,
    closing: bool,
}

#[derive(Default)]
struct Shared {
    board: Mutex<Board>,
    changed: Condvar,
    /// Counts changes to the board, so that workers can notice one without locking it.
    changes: AtomicU64,
}

/// A panic never leaves this module's data half changed, so a poisoned lock is still fine to use.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Shared {
    fn change(&self, change: impl FnOnce(&mut Board)) {
        let mut board = lock(&self.board);
        change(&mut board);
        self.changes.fetch_add(1, Ordering::Release);
        drop(board);
        self.changed.notify_all();
    }

    fn work(&self) {
        let mut seen = 0;
        loop {
            wait_a_little(|| self.changes.load(Ordering::Acquire) != seen);
            let mut board = lock(&self.board);
            while self.changes.load(Ordering::Acquire) == seen {
                board = self.changed.wait(board).unwrap_or_else(|e| e.into_inner());
            }
            seen = self.changes.load(Ordering::Acquire);
            if board.closing {
                return;
            }
            let job = board.job.clone();
            drop(board);
            if let Some(job) = job {
                job.help();
            }
        }
    }
}

/// Returns as soon as `ready` holds, or after a short while.
fn wait_a_little(ready: impl Fn() -> bool) {
    let start = Instant::now();
    while !ready() && start.elapsed() < SPIN {
        std::hint::spin_loop();
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    /// Held during a job, because the board has room for one.
    turn: Mutex<()>,
    /// The process that the workers belong to. A forked child starts with a copy of the pool, but
    /// without its threads.
    process: u32,
}

impl Pool {
    /// The calling thread counts as one, so this starts `threads - 1` more.
    pub fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared::default());
        let start = |i: usize| {
            let shared = shared.clone();
            // With fewer threads than hoped for, everything still works.
            thread::Builder::new().name(format!("tensorops-{i}")).spawn(move || shared.work()).ok()
        };
        let workers = (1..threads).filter_map(start).collect();
        Pool { shared, workers, turn: Mutex::new(()), process: std::process::id() }
    }

    /// Calls `work(start, end)` for parts that together cover `0..size` once. Returns when all are
    /// done, with 0 or the code of the first part that failed.
    pub fn run(&self, size: usize, work: &(dyn Fn(i64, i64) -> i32 + Sync)) -> i32 {
        let parts = size.min((self.workers.len() + 1) * PARTS_PER_THREAD);
        if parts == 0 {
            return 0;
        }
        if parts == 1 || self.workers.is_empty() || self.process != std::process::id() {
            return work(0, size as i64);
        }
        let turn = lock(&self.turn);
        // Safety: this only forgets how long `work` lives. It is used while a part runs, and this
        // function does not return before every part is finished.
        let work = unsafe { std::mem::transmute::<&(dyn Fn(i64, i64) -> i32 + Sync), &'static Work>(work) };
        let job = Arc::new(Job {
            work,
            size,
            parts,
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            error: Mutex::default(),
            panic: Mutex::default(),
            caller: thread::current(),
        });
        self.shared.change(|board| board.job = Some(job.clone()));
        job.help();
        wait_a_little(|| job.done());
        while !job.done() {
            thread::park();
        }
        drop(turn);
        if let Some(panic) = lock(&job.panic).take() {
            resume_unwind(panic);
        }
        let error = *lock(&job.error);
        error.map_or(0, |(_, code)| code)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if self.process != std::process::id() {
            return; // The threads are not here to be told.
        }
        self.shared.change(|board| board.closing = true);
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn every_position_is_visited_once() {
        let pool = Pool::new(4);
        for size in [0, 1, 2, 7, 1000] {
            let visits: Vec<AtomicUsize> = (0..size).map(|_| AtomicUsize::new(0)).collect();
            let code = pool.run(size, &|start, end| {
                for i in start..end {
                    visits[i as usize].fetch_add(1, Ordering::Relaxed);
                }
                0
            });
            assert_eq!(code, 0);
            assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1), "size {size}");
        }
    }

    #[test]
    fn the_first_error_is_returned_and_the_pool_still_works() {
        let pool = Pool::new(4);
        // Every part from the middle on fails, with its own code.
        let code = pool.run(1000, &|start, end| if end > 500 { start as i32 + 1 } else { 0 });
        assert!((1..=501).contains(&code), "{code}");
        assert_eq!(pool.run(1000, &|_, _| 0), 0);
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        let pool = Pool::new(4);
        let work = |start: i64, _: i64| if start > 0 { panic!("broken part") } else { 0 };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.run(1000, &work)));
        assert!(result.is_err());
        assert_eq!(pool.run(1000, &|_, _| 0), 0);
    }

    #[test]
    fn many_tiny_jobs_finish() {
        let pool = Pool::new(4);
        let total = AtomicUsize::new(0);
        for _ in 0..10_000 {
            pool.run(8, &|start, end| {
                total.fetch_add((end - start) as usize, Ordering::Relaxed);
                0
            });
        }
        assert_eq!(total.load(Ordering::Relaxed), 80_000);
    }

    #[test]
    fn several_callers_can_share_a_pool() {
        let pool = Pool::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for size in 0..500 {
                        let total = AtomicUsize::new(0);
                        pool.run(size, &|start, end| {
                            total.fetch_add((end - start) as usize, Ordering::Relaxed);
                            0
                        });
                        assert_eq!(total.load(Ordering::Relaxed), size);
                    }
                });
            }
        });
    }

    #[test]
    fn dropping_a_pool_ends_its_threads() {
        for _ in 0..50 {
            let pool = Pool::new(4);
            pool.run(100, &|_, _| 0);
            drop(pool); // Waits for them, so a thread that never ends would hang here.
        }
    }
}
