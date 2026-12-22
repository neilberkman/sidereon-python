//! Running long engine work without the GIL.
//!
//! Only calls that take about a millisecond or more release it: a thread that gives
//! the GIL up beside a busy thread waits up to the switch interval to get it back,
//! which would make a short call many times slower. No borrow of an object that Python
//! code can change is held while the GIL is released.
//!
//! `os.fork` waits for the calls that run without the GIL, for at most [`FORK_WAIT`]. The
//! engine builds some tables on first use, mostly at the start of a call, and a child that
//! is forked while another thread builds one would wait for that thread forever. A call
//! that starts during that wait lets the fork go first, without holding the GIL.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::hint::black_box;
use std::mem::{forget, MaybeUninit};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyBaseException;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Text of this many bytes takes a parser or a converter about a millisecond.
pub(crate) const LONG_TEXT: usize = 128 * 1024;

/// Longest time that `os.fork` waits for calls, and a call for `os.fork`.
const FORK_WAIT: Duration = Duration::from_millis(300);

/// Calls that run without the GIL.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// Threads that are in `os.fork`. Written with the GIL held.
static FORKING: AtomicUsize = AtomicUsize::new(0);

/// What a signal handler raised while `os.fork` waited. Used with the GIL held.
static RAISED: Mutex<Option<PyErr>> = Mutex::new(None);

thread_local! {
    /// This thread is in `os.fork`.
    static FORKS: Cell<bool> = const { Cell::new(false) };
}

/// Counts a call in [`RUNNING`] until it is dropped.
struct Running;

impl Running {
    fn new() -> Self {
        RUNNING.fetch_add(1, SeqCst);
        Self
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // Zero in a child that was forked from this call.
        let _ = RUNNING.fetch_update(SeqCst, SeqCst, |calls| calls.checked_sub(1));
    }
}

/// Sleeps until `done` or `deadline`.
fn wait(done: impl Fn() -> bool, deadline: Instant) {
    while !done() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_micros(50));
    }
}

/// Runs before `os.fork`.
///
/// Python ignores what its fork hooks raise, so an exception of a signal handler, such
/// as `KeyboardInterrupt`, ends the wait and is raised after the fork.
#[pyfunction]
fn before_fork(py: Python<'_>) {
    FORKS.set(true);
    FORKING.fetch_add(1, SeqCst);
    let idle = || RUNNING.load(SeqCst) == 0;
    let deadline = Instant::now() + FORK_WAIT;
    while !idle() && Instant::now() < deadline {
        if let Err(error) = py.check_signals() {
            *RAISED.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
            break;
        }
        let pause = deadline.min(Instant::now() + Duration::from_millis(5));
        give_up(py, move || wait(idle, pause));
    }
}

fn take_raised() -> Option<PyErr> {
    RAISED.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// Raises [`RAISED`] in the main thread, where signal handlers run.
extern "C" fn raise(_: *mut c_void) -> c_int {
    let Some(error) = take_raised() else {
        return 0;
    };
    // SAFETY: Python runs pending calls with the GIL held.
    error.restore(unsafe { Python::assume_gil_acquired() });
    -1
}

#[pyfunction]
fn after_fork_in_parent() {
    FORKS.set(false);
    FORKING.fetch_sub(1, SeqCst);
    if RAISED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some()
    {
        // SAFETY: `raise` uses no argument and is never unloaded.
        unsafe { ffi::Py_AddPendingCall(Some(raise), null_mut()) };
    }
}

/// The child has only the thread that forked.
#[pyfunction]
fn after_fork_in_child() {
    FORKS.set(false);
    FORKING.store(0, SeqCst);
    RUNNING.store(0, SeqCst);
    drop(take_raised());
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let os = py.import("os")?;
    // Windows has no fork.
    if os.hasattr("register_at_fork")? {
        // Its hook that runs after a fork has to run before the one below, since an
        // exception that is raised in it is lost.
        py.import("logging")?;
        let hooks = PyDict::new(py);
        hooks.set_item("before", wrap_pyfunction!(before_fork, m)?)?;
        hooks.set_item(
            "after_in_parent",
            wrap_pyfunction!(after_fork_in_parent, m)?,
        )?;
        hooks.set_item("after_in_child", wrap_pyfunction!(after_fork_in_child, m)?)?;
        os.call_method("register_at_fork", (), Some(&hooks))?;
    }
    Ok(())
}

/// Stops a thread for good that the interpreter ends inside [`park_if_ended`].
struct ParkEndedThread;

impl Drop for ParkEndedThread {
    fn drop(&mut self) {
        // A panic passes; `park_if_ended` forgets this value when the call returns.
        while !std::thread::panicking() {
            std::thread::park();
        }
    }
}

/// Run `call`, in which PyO3 gives up the GIL and takes it back, so that the end of the
/// interpreter cannot crash the process there.
///
/// Before Python 3.14, a thread that asks for the GIL when the interpreter is being
/// finalized is ended with `pthread_exit`. On Linux with glibc that unwinds the stack:
/// frames drop Python objects without the GIL, and the process aborts when the
/// unwinding reaches a frame that catches panics. The thread is parked here before
/// that, as Python 3.14 does, and as PyO3 does in `PyGILState_Ensure`. Nothing changes
/// until finalization has begun, so threads can still be used and joined in `atexit`
/// callbacks.
///
/// `call` must not own Python objects: they would be dropped before the thread is parked.
///
/// Two cases remain and can crash the process: a daemon thread that loses the GIL to
/// the ending interpreter while Python code runs inside a call, such as a callback or
/// a finalizer, and one whose argument of a wrong type PyO3 is reporting.
pub(crate) fn park_if_ended<R>(call: impl FnOnce() -> R) -> R {
    fn run<F: FnOnce() -> R, R>(call: F) -> R {
        call()
    }

    fn guarded<F, R>(run: fn(F) -> R, call: F) -> R {
        let park = ParkEndedThread;
        // Called through a pointer the compiler cannot see through, so that it keeps
        // the cleanup of `park` for this call.
        let result = black_box(run)(call);
        forget(park);
        result
    }

    guarded(run, call)
}

/// Run `work` with the GIL released, safe for daemon threads at interpreter exit and
/// for `os.fork` in another thread.
pub(crate) fn release<T: Send>(py: Python<'_>, work: impl FnOnce() -> T + Send) -> T {
    let forks = FORKS.get();
    give_up(py, move || {
        let mut running = Running::new();
        if !forks && FORKING.load(SeqCst) != 0 {
            // The limit is for a fork hook that waits for a lock of this thread.
            drop(running);
            wait(|| FORKING.load(SeqCst) == 0, Instant::now() + FORK_WAIT);
            running = Running::new();
        }
        let _running = running;
        work()
    })
}

/// `Python::allow_threads`, safe for daemon threads at interpreter exit.
///
/// The result is not dropped when the interpreter ends the thread, since it may own
/// Python objects.
#[allow(clippy::disallowed_methods)]
fn give_up<T: Send>(py: Python<'_>, work: impl FnOnce() -> T + Send) -> T {
    let mut result = MaybeUninit::uninit();
    let slot = &mut result;
    let work = move || {
        slot.write(work());
    };
    park_if_ended(|| py.allow_threads(work));
    // SAFETY: `allow_threads` has returned, so `work` has written the result.
    unsafe { result.assume_init() }
}

/// Access to the exception of a `PyErr`, safe for daemon threads at interpreter exit.
pub(crate) trait PyErrExt {
    /// `PyErr::value`. The first use of an error, `to_string` included, creates the
    /// exception, and PyO3 releases the GIL for that.
    fn exception<'py>(&self, py: Python<'py>) -> &Bound<'py, PyBaseException>;
}

impl PyErrExt for PyErr {
    #[allow(clippy::disallowed_methods)]
    fn exception<'py>(&self, py: Python<'py>) -> &Bound<'py, PyBaseException> {
        park_if_ended(|| self.value(py))
    }
}

/// Run `work` with the GIL released.
pub(crate) fn detached<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    Python::with_gil(|py| release(py, work))
}

/// Run `work` with the GIL released when it is `long`, and with the GIL held when
/// it is not.
pub(crate) fn detached_if<T: Send>(long: bool, work: impl FnOnce() -> T + Send) -> T {
    if long {
        detached(work)
    } else {
        work()
    }
}
