//! Running long engine work without the GIL.
//!
//! Only calls that take about a millisecond or more release it: a thread that gives
//! the GIL up beside a busy thread waits up to the switch interval to get it back,
//! which would make a short call many times slower. No borrow of an object that Python
//! code can change is held while the GIL is released.
//!
//! `os.fork` waits for the calls that run without the GIL, for at most [`FORK_WAIT`]. The
//! engine builds some tables on first use, mostly at the start of a call, and a child that
//! is forked while another thread builds one would wait for that thread forever when it
//! needs the table. After the limit the fork can meet a call that builds one. A call that
//! starts during the wait lets the fork go first, for at most the same time and without
//! holding the GIL.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::hint::black_box;
use std::mem::{forget, take, MaybeUninit};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyBaseException;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Text of this many bytes takes a parser or a converter about a millisecond.
pub(crate) const LONG_TEXT: usize = 128 * 1024;

/// Longest time that `os.fork` waits for calls, and a call for `os.fork`.
const FORK_WAIT: Duration = Duration::from_millis(300);

/// Longest time that an exception waits for its frame after the hooks of `os.fork`.
const RAISE_WAIT: Duration = Duration::from_millis(200);

/// Calls that run without the GIL.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// Calls of `os.fork` that have not returned. Written with the GIL held.
static FORKING: AtomicUsize = AtomicUsize::new(0);

/// An exception of a signal handler that ran in `os.fork`.
struct Raised {
    error: PyErr,
    /// The frame that called `os.fork`, and its instruction.
    caller: Option<(Py<PyAny>, Option<isize>)>,
    /// When the exception is raised in any frame.
    limit: Option<Instant>,
}

/// Exceptions to raise after `os.fork`. Used with the GIL held, and never locked while
/// Python code can run.
static RAISED: Mutex<Vec<Raised>> = Mutex::new(Vec::new());

/// How often [`last_hook`] is registered, and how many of these hooks are still to run in
/// this fork. Used with the GIL held.
static LAST_HOOKS: AtomicUsize = AtomicUsize::new(0);
static LAST_HOOKS_LEFT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// The calls of `os.fork` this thread is in: a signal handler can call it inside
    /// another one.
    static FORKS: Cell<usize> = const { Cell::new(0) };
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

fn raised() -> MutexGuard<'static, Vec<Raised>> {
    RAISED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The Python frame that runs now.
fn frame(py: Python<'_>) -> Option<Bound<'_, PyAny>> {
    // SAFETY: the GIL is held, and the frame is a borrowed reference or null.
    unsafe { Bound::from_borrowed_ptr_or_opt(py, ffi::PyEval_GetFrame().cast()) }
}

fn instruction(frame: &Bound<'_, PyAny>) -> Option<isize> {
    frame.getattr("f_lasti").ok()?.extract().ok()
}

/// Runs the handlers of the signals that have arrived. True where one raised.
///
/// Python ignores what is raised in its fork hooks and, from 3.13, in the warning about
/// threads that follows them. So the exception is kept for [`raise`]. One that reaches a
/// hook written in Python during the fork itself is lost, as without this module.
fn keep_what_signals_raise(py: Python<'_>) -> bool {
    let Err(error) = py.check_signals() else {
        return false;
    };
    let caller = frame(py).map(|frame| (frame.clone().unbind(), instruction(&frame)));
    raised().push(Raised {
        error,
        caller,
        limit: None,
    });
    true
}

/// Runs before `os.fork`. An exception of a signal handler ends the wait.
#[pyfunction]
fn before_fork(py: Python<'_>) {
    FORKS.set(FORKS.get() + 1);
    FORKING.fetch_add(1, SeqCst);
    let idle = || RUNNING.load(SeqCst) == 0;
    let deadline = Instant::now() + FORK_WAIT;
    // Signals come first, so that none that arrived in a pause is left to a hook.
    let mut kept = keep_what_signals_raise(py);
    while !kept && !idle() && Instant::now() < deadline {
        let pause = deadline.min(Instant::now() + Duration::from_millis(5));
        give_up(py, move || wait(idle, pause));
        kept = keep_what_signals_raise(py);
    }
    // At the first fork most programs have registered their hooks. For an exception that
    // is kept already, the hook has to be the last one for certain.
    if kept || LAST_HOOKS.load(SeqCst) == 0 {
        // Without it, `after_fork_in_parent` starts `raise`.
        let _ = register_last_hook(py);
    }
}

/// Registers [`last_hook`]. Python takes the hooks that run after a fork from the list
/// when it has forked, so this one is the last of them in a fork that has yet to come.
fn register_last_hook(py: Python<'_>) -> PyResult<()> {
    let hooks = PyDict::new(py);
    hooks.set_item("after_in_parent", wrap_pyfunction!(last_hook, py)?)?;
    let os = py.import("os")?;
    os.call_method("register_at_fork", (), Some(&hooks))?;
    LAST_HOOKS.fetch_add(1, SeqCst);
    Ok(())
}

/// Starts [`raise`] after the hooks of others. While an exception waits, Python calls
/// `raise` at every step, and the code of a hook would take several hundred times as long.
#[pyfunction]
fn last_hook() {
    let left = LAST_HOOKS_LEFT.load(SeqCst).saturating_sub(1);
    LAST_HOOKS_LEFT.store(left, SeqCst);
    if left == 0 && !raised().is_empty() {
        raise_soon();
    }
}

/// Has Python call [`raise`] in the main thread, where signal handlers run.
fn raise_soon() {
    // SAFETY: `raise` uses no argument and is never unloaded.
    unsafe { ffi::Py_AddPendingCall(Some(raise), null_mut()) };
}

impl Raised {
    /// Whether `os.fork` has returned or failed. While another frame runs and the caller
    /// is at the same instruction, that frame is the warning, a hook registered after
    /// [`last_hook`], or Python code that C code calls after its `os.fork`. Nothing tells
    /// these apart, hence the limit.
    fn is_due(&mut self, py: Python<'_>) -> bool {
        let Some((caller, at)) = &self.caller else {
            return true;
        };
        let limit = *self
            .limit
            .get_or_insert_with(|| Instant::now() + RAISE_WAIT);
        frame(py).is_some_and(|frame| frame.is(caller))
            || instruction(caller.bind(py)) != *at
            || Instant::now() >= limit
    }
}

/// Raises the first of [`RAISED`] that is due.
extern "C" fn raise(_: *mut c_void) -> c_int {
    Python::with_gil(|py| {
        let mut waiting = take(&mut *raised());
        let due = waiting.iter_mut().position(|raised| raised.is_due(py));
        let due = due.map(|index| waiting.remove(index));
        if !waiting.is_empty() {
            raised().splice(..0, waiting);
            raise_soon();
        }
        let Some(Raised { error, .. }) = due else {
            return 0;
        };
        error.restore(py);
        -1
    })
}

#[pyfunction]
fn after_fork_in_parent(py: Python<'_>) {
    // Both are zero in a child of a signal handler that forked inside this fork.
    FORKS.set(FORKS.get().saturating_sub(1));
    let _ = FORKING.fetch_update(SeqCst, SeqCst, |threads| threads.checked_sub(1));
    // Signals that arrived during the fork.
    keep_what_signals_raise(py);
    LAST_HOOKS_LEFT.store(LAST_HOOKS.load(SeqCst), SeqCst);
    if LAST_HOOKS.load(SeqCst) == 0 && !raised().is_empty() {
        raise_soon();
    }
}

/// The child has only the thread that forked.
#[pyfunction]
fn after_fork_in_child() {
    FORKS.set(0);
    FORKING.store(0, SeqCst);
    RUNNING.store(0, SeqCst);
    let dropped = take(&mut *raised());
    drop(dropped);
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let os = py.import("os")?;
    // Windows has no fork.
    if os.hasattr("register_at_fork")? {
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
    let forks = FORKS.get() != 0;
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
