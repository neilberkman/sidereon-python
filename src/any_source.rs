//! The ephemeris sources that solves and predictions take, in one place.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use sidereon_core::astro::time::{ExactEpoch, ExactEpochQuery, TimeScale, Validated};
use sidereon_core::ephemeris::{BroadcastEphemeris, PreciseEphemerisInterpolant};
use sidereon_core::observables::{ObservableEphemerisSource, ObservableState, ObservablesError};
use sidereon_core::positioning::{
    BroadcastIonosphere, ClockRelativity, EphemerisSource, KlobucharArea, NavicL1Klobuchar,
    NequickGArithmeticSource, RinexSppAssemblySource, RinexSppSource,
};
use sidereon_core::sbas::SbasCorrectedEphemerisOwned;
use sidereon_core::GnssSatelliteId;

use crate::ephemeris::{
    parse_satellites, PyPreciseEphemerisInterpolant, PyPreciseEphemerisSamples,
    PyPreciseInterpolantArtifact,
};
use crate::events::PyWgs84Geodetic;
use crate::frames::PyTimeScale;
use crate::gil::{detached, detached_if};
use crate::ionex::PyNequickGArithmetic;
use crate::rinex::PyBroadcastEphemeris;
use crate::sbas_ssr::{PySbasCorrectedEphemeris, PySsrCorrectedEphemeris};
use crate::spp::{PyGalileoNequickCoeffs, PySppKlobucharCoeffs};
use crate::staleness::PySp3Selection;
use crate::PySp3;

/// The interfaces of the engine that every source has.
pub(crate) trait AnySource: EphemerisSource + ObservableEphemerisSource {}
impl<S: EphemerisSource + ObservableEphemerisSource> AnySource for S {}

/// A source with the arithmetic and the ionosphere coefficients of a solve.
pub(crate) type SolveSource<'a, S> = NequickGArithmeticSource<'a, S>;

/// A source of the caller, for one call of the engine.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    any: &'a (dyn AnySource + 'a),
    /// The same source for several threads. A function of the caller has none.
    shared: Option<&'a (dyn AnySource + Sync + 'a)>,
    /// What the assembly of observation files takes from the source itself.
    assembly: Assembly<'a>,
    ionosphere: Option<BroadcastIonosphere>,
    /// Whether Python code can change what `any` refers to.
    keeps_gil: bool,
}

#[derive(Clone, Copy)]
enum Assembly<'a> {
    Broadcast(&'a BroadcastEphemeris),
    /// Only the time scale.
    Scale,
}

impl<'a> Source<'a> {
    fn shared<S: AnySource + Sync>(source: &'a S) -> Self {
        Self::shared_dyn(source)
    }

    fn broadcast(source: &'a BroadcastEphemeris) -> Self {
        Self {
            assembly: Assembly::Broadcast(source),
            ..Self::shared(source)
        }
    }

    /// Call `f` with the source, without the GIL where several threads can use it.
    fn detached<R: Send>(self, f: impl FnOnce(Source<'_>) -> R + Send) -> R {
        let Self {
            assembly,
            ionosphere,
            keeps_gil,
            ..
        } = self;
        match self.shared {
            Some(source) if !keeps_gil => detached(|| {
                f(Source {
                    assembly,
                    ionosphere,
                    ..Source::shared_dyn(source)
                })
            }),
            _ => f(self),
        }
    }

    fn shared_dyn(source: &'a (dyn AnySource + Sync + 'a)) -> Self {
        Self {
            any: source,
            shared: Some(source),
            assembly: Assembly::Scale,
            ionosphere: None,
            keeps_gil: false,
        }
    }

    /// The source for a solve that evaluates NeQuick-G with `arithmetic`.
    pub(crate) fn solve(
        &self,
        arithmetic: PyNequickGArithmetic,
    ) -> SolveSource<'a, dyn AnySource + 'a> {
        with_sets(self.any, arithmetic, self.ionosphere)
    }

    /// As [`Self::solve`], for several threads.
    pub(crate) fn solve_shared(
        &self,
        arithmetic: PyNequickGArithmetic,
    ) -> Option<SolveSource<'a, dyn AnySource + Sync + 'a>> {
        self.shared
            .map(|source| with_sets(source, arithmetic, self.ionosphere))
    }

    /// Whether a solve of a receive time finds NeQuick-G coefficients in the source.
    pub(crate) fn has_galileo_set_at(&self, t_rx_j2000_s: f64) -> bool {
        self.solve(PyNequickGArithmetic::default())
            .broadcast_ionosphere_at_gpst_j2000_s(t_rx_j2000_s)
            .galileo
            .is_some()
    }

    /// The source without coefficients of the caller, for calls that correct no
    /// ionosphere.
    pub(crate) fn plain(&self) -> &'a (dyn AnySource + 'a) {
        self.any
    }

    /// Run `call` with the source as the assembly of observation files takes it, with
    /// `context` for what a source without a navigation product does not have.
    pub(crate) fn assemble<C: AssemblyCall>(
        &self,
        context: Option<&BroadcastEphemeris>,
        arithmetic: PyNequickGArithmetic,
        call: C,
    ) -> C::Output {
        match (context, self.assembly) {
            (None, Assembly::Broadcast(broadcast)) => {
                call.run(&with_sets(broadcast, arithmetic, self.ionosphere))
            }
            (Some(context), _) => call.run(&with_sets(
                &RinexSppSource::with_broadcast_context(self.any, context),
                arithmetic,
                self.ionosphere,
            )),
            (None, Assembly::Scale) => call.run(&with_sets(
                &RinexSppSource::new(self.any),
                arithmetic,
                self.ionosphere,
            )),
        }
    }
}

/// A call of the engine that is generic over the source of an assembly.
pub(crate) trait AssemblyCall {
    type Output;
    fn run<S: AnySource + RinexSppAssemblySource>(self, source: &S) -> Self::Output;
}

fn with_sets<S: ?Sized>(
    source: &S,
    arithmetic: PyNequickGArithmetic,
    sets: Option<BroadcastIonosphere>,
) -> SolveSource<'_, S> {
    let source = NequickGArithmeticSource::new(source, arithmetic.into());
    match sets {
        Some(sets) => source.with_broadcast_ionosphere(sets),
        None => source,
    }
}

/// Whether `source` is a navigation product itself, which leaves nothing for a
/// `broadcast_context` to add. A product with SBAS or SSR corrections takes one: the
/// assembly of observation files gets the GLONASS channels and the ionosphere
/// coefficients of its epochs from the context only.
pub(crate) fn is_navigation(source: &Bound<'_, PyAny>) -> bool {
    inside(source).is_instance_of::<PyBroadcastEphemeris>()
}

/// Whether a call over `source` runs a function of the caller, which can raise.
pub(crate) fn calls_python(source: &Bound<'_, PyAny>) -> bool {
    inside(source).is_instance_of::<PyEphemerisFunctionSource>()
}

/// The source in an `IonosphereSetSource`, which is never one itself, or `source`.
fn inside<'a, 'py>(source: &'a Bound<'py, PyAny>) -> &'a Bound<'py, PyAny> {
    match source.downcast::<PyIonosphereSetSource>() {
        Ok(stated) => stated.get().source.bind(source.py()),
        Err(_) => source,
    }
}

/// Call `f` with the engine source behind `source`, without the GIL unless the source
/// calls a function of the caller or is an artifact. An exception of that function is
/// raised in place of the result.
pub(crate) fn with_source<R: Send>(
    source: &Bound<'_, PyAny>,
    f: impl FnOnce(Source<'_>) -> R + Send,
) -> PyResult<R> {
    resolve(source, false, |source| source.detached(f))
}

/// As [`with_source`] with the GIL, for a short call or one that takes a function of the
/// caller. That function cannot change the products of the source.
pub(crate) fn with_borrowed_source<R>(
    source: &Bound<'_, PyAny>,
    f: impl FnOnce(Source<'_>) -> R,
) -> PyResult<R> {
    resolve(source, true, f)
}

/// A source for states, predictions and geometry, which correct no ionosphere from it.
#[derive(Clone, Copy)]
pub(crate) struct Observables<'a> {
    pub(crate) source: &'a (dyn ObservableEphemerisSource + 'a),
    /// The same source for several threads. A function of the caller has none.
    pub(crate) shared: Option<&'a (dyn ObservableEphemerisSource + Sync + 'a)>,
}

/// Call `f` with the engine source behind `source`. A `long` call is made as by
/// [`with_source`], another one as by [`with_borrowed_source`].
pub(crate) fn with_observables<R: Send>(
    source: &Bound<'_, PyAny>,
    long: bool,
    f: impl FnOnce(Observables<'_>) -> R + Send,
) -> PyResult<R> {
    if let Ok(samples) = source.extract::<PyRef<'_, PyPreciseEphemerisSamples>>() {
        let samples = &samples.inner;
        return Ok(detached_if(long, || {
            f(Observables {
                source: samples,
                shared: Some(samples),
            })
        }));
    }
    let f = |source: Source<'_>| {
        f(Observables {
            source: source.any,
            shared: source.shared.map(|source| source as _),
        })
    };
    if long {
        with_source(source, f)
    } else {
        with_borrowed_source(source, f)
    }
}

/// The satellites that a call over `source` looks at: the `stated` ones, or all of the
/// source.
pub(crate) fn satellites_of(
    source: &Bound<'_, PyAny>,
    stated: Option<Vec<String>>,
) -> PyResult<Vec<GnssSatelliteId>> {
    if let Some(stated) = stated {
        if stated.is_empty() {
            return Err(PyValueError::new_err("satellites must not be empty"));
        }
        return parse_satellites(&stated);
    }
    let py = source.py();
    let source = inside(source);
    let of_broadcast = |broadcast: &BroadcastEphemeris| {
        let mut found: BTreeSet<GnssSatelliteId> = BTreeSet::new();
        found.extend(broadcast.records().iter().map(|r| r.satellite_id));
        found.extend(broadcast.modern_records().iter().map(|r| r.satellite_id));
        found.extend(broadcast.glonass_records().iter().map(|r| r.satellite_id));
        found.extend(broadcast.sbas_records().iter().map(|r| r.satellite_id));
        found.into_iter().collect()
    };
    if let Ok(sp3) = source.extract::<PyRef<'_, PySp3>>() {
        Ok(sp3.inner.satellites().to_vec())
    } else if let Ok(selection) = source.extract::<PyRef<'_, PySp3Selection>>() {
        Ok(selection.sp3.satellites().to_vec())
    } else if let Ok(samples) = source.extract::<PyRef<'_, PyPreciseEphemerisSamples>>() {
        Ok(samples.inner.satellites().collect())
    } else if let Ok(interpolant) = source.extract::<PyRef<'_, PyPreciseEphemerisInterpolant>>() {
        Ok(interpolant.inner.satellites().collect())
    } else if let Ok(artifact) = source.extract::<PyRef<'_, PyPreciseInterpolantArtifact>>() {
        Ok(artifact.inner.satellites().to_vec())
    } else if let Ok(broadcast) = source.extract::<PyRef<'_, PyBroadcastEphemeris>>() {
        Ok(of_broadcast(&broadcast.inner))
    } else if let Ok(sbas) = source.extract::<PyRef<'_, PySbasCorrectedEphemeris>>() {
        Ok(of_broadcast(&sbas.broadcast.try_borrow(py)?.inner))
    } else if let Ok(ssr) = source.extract::<PyRef<'_, PySsrCorrectedEphemeris>>() {
        Ok(of_broadcast(&ssr.broadcast.try_borrow(py)?.inner))
    } else if source.is_instance_of::<PyEphemerisFunctionSource>() {
        Err(PyValueError::new_err(
            "satellites is required for an EphemerisFunctionSource, which lists none",
        ))
    } else {
        Err(not_a_source(source))
    }
}

/// Call `f` with the engine source behind `source`. With `borrow`, the products of the
/// source stay borrowed during the call.
fn resolve<R>(
    source: &Bound<'_, PyAny>,
    borrow: bool,
    f: impl FnOnce(Source<'_>) -> R,
) -> PyResult<R> {
    let py = source.py();
    if let Ok(stated) = source.downcast::<PyIonosphereSetSource>() {
        let ionosphere = Some(stated.get().sets);
        return resolve_product(stated.get().source.bind(py), borrow, |source| {
            f(Source {
                ionosphere,
                ..source
            })
        });
    }
    resolve_product(source, borrow, f)
}

/// [`resolve`] for a source that is no `IonosphereSetSource`.
fn resolve_product<R>(
    source: &Bound<'_, PyAny>,
    borrow: bool,
    f: impl FnOnce(Source<'_>) -> R,
) -> PyResult<R> {
    let py = source.py();
    if let Ok(sp3) = source.extract::<PyRef<'_, PySp3>>() {
        Ok(f(Source::shared(&sp3.inner)))
    } else if let Ok(selection) = source.extract::<PyRef<'_, PySp3Selection>>() {
        Ok(f(Source::shared(&selection.sp3)))
    } else if let Ok(interpolant) = source.extract::<PyRef<'_, PyPreciseEphemerisInterpolant>>() {
        Ok(f(Source::shared(&interpolant.inner)))
    } else if let Ok(samples) = source.extract::<PyRef<'_, PyPreciseEphemerisSamples>>() {
        let interpolant =
            PreciseEphemerisInterpolant::from_precise_ephemeris_samples(&samples.inner);
        Ok(f(Source::shared(&interpolant)))
    } else if let Ok(artifact) = source.extract::<PyRef<'_, PyPreciseInterpolantArtifact>>() {
        Ok(f(Source {
            keeps_gil: true,
            ..Source::shared(&artifact.inner)
        }))
    } else if let Ok(broadcast) = source.extract::<PyRef<'_, PyBroadcastEphemeris>>() {
        let store = Arc::clone(&broadcast.inner);
        let _borrow = borrow.then_some(broadcast);
        Ok(f(Source::broadcast(&store)))
    } else if let Ok(sbas) = source.extract::<PyRef<'_, PySbasCorrectedEphemeris>>() {
        let (broadcast, store) = (sbas.broadcast.try_borrow(py)?, sbas.store.try_borrow(py)?);
        let products = (Arc::clone(&broadcast.inner), Arc::clone(&store.inner));
        let corrected =
            SbasCorrectedEphemerisOwned::new(products.0, products.1, sbas.geo).with_mode(sbas.mode);
        let _borrows = borrow.then_some((broadcast, store));
        Ok(f(Source::shared(&corrected)))
    } else if let Ok(ssr) = source.extract::<PyRef<'_, PySsrCorrectedEphemeris>>() {
        let (broadcast, store) = (ssr.broadcast.try_borrow(py)?, ssr.store.try_borrow(py)?);
        let products = (Arc::clone(&broadcast.inner), Arc::clone(&store.inner));
        let _borrows = borrow.then_some((broadcast, store));
        Ok(f(Source::shared(
            &ssr.source_from(&products.0, &products.1),
        )))
    } else if let Ok(function) = source.downcast::<PyEphemerisFunctionSource>() {
        let source = FunctionSource::new(py, function.get());
        let result = f(Source {
            any: &source,
            shared: None,
            assembly: Assembly::Scale,
            ionosphere: None,
            keeps_gil: true,
        });
        match source.failure.into_inner() {
            Some(error) => Err(error),
            None => Ok(result),
        }
    } else {
        Err(not_a_source(source))
    }
}

fn is_source(source: &Bound<'_, PyAny>) -> bool {
    source.is_instance_of::<PySp3>()
        || source.is_instance_of::<PySp3Selection>()
        || source.is_instance_of::<PyPreciseEphemerisSamples>()
        || source.is_instance_of::<PyPreciseEphemerisInterpolant>()
        || source.is_instance_of::<PyPreciseInterpolantArtifact>()
        || source.is_instance_of::<PyBroadcastEphemeris>()
        || source.is_instance_of::<PySbasCorrectedEphemeris>()
        || source.is_instance_of::<PySsrCorrectedEphemeris>()
        || source.is_instance_of::<PyEphemerisFunctionSource>()
        || source.is_instance_of::<PyIonosphereSetSource>()
}

fn not_a_source(source: &Bound<'_, PyAny>) -> PyErr {
    let given = source
        .get_type()
        .name()
        .map_or_else(|_| "another type".to_owned(), |name| name.to_string());
    PyTypeError::new_err(format!(
        "source must be Sp3, Sp3Selection, PreciseEphemerisSamples, \
         PreciseEphemerisInterpolant, PreciseInterpolantArtifact, BroadcastEphemeris, \
         SbasCorrectedEphemeris, SsrCorrectedEphemeris, EphemerisFunctionSource or \
         IonosphereSetSource, not {given}"
    ))
}

/// What the function of an `EphemerisFunctionSource` returns for one satellite and time.
///
/// `position_ecef_m` is earth-fixed, in metres, and `clock_s` the offset of the satellite
/// clock in seconds, positive when it is ahead. A position solve leaves out a satellite
/// without a clock.
///
/// `velocity_ecef_m_s` is taken from the positions half a second before and after when it
/// is left out. `group_delay_s` is the delay that a single-frequency pseudorange takes.
/// `clock_relativity_s` is the term that a position solve adds to `clock_s`: `-2 r.v / c^2`
/// for a clock that leaves it out, as the clocks of SP3 products do. Leave it out for a
/// clock that contains it. `variance_m2` is the variance of the range error from position
/// and clock.
///
/// A value that is not finite and a negative variance raise `ValueError`.
#[pyclass(module = "sidereon._sidereon", name = "EphemerisFunctionState", frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyEphemerisFunctionState {
    #[pyo3(get)]
    position_ecef_m: [f64; 3],
    #[pyo3(get)]
    clock_s: Option<f64>,
    #[pyo3(get)]
    velocity_ecef_m_s: Option<[f64; 3]>,
    #[pyo3(get)]
    group_delay_s: Option<f64>,
    #[pyo3(get)]
    clock_relativity_s: Option<f64>,
    #[pyo3(get)]
    variance_m2: f64,
}

#[pymethods]
impl PyEphemerisFunctionState {
    #[new]
    #[pyo3(signature = (position_ecef_m, clock_s=None, *, velocity_ecef_m_s=None, group_delay_s=None, clock_relativity_s=None, variance_m2=0.0))]
    fn new(
        position_ecef_m: [f64; 3],
        clock_s: Option<f64>,
        velocity_ecef_m_s: Option<[f64; 3]>,
        group_delay_s: Option<f64>,
        clock_relativity_s: Option<f64>,
        variance_m2: f64,
    ) -> PyResult<Self> {
        let velocity = velocity_ecef_m_s.unwrap_or_default();
        for (name, values) in [
            ("position_ecef_m", &position_ecef_m[..]),
            ("clock_s", &[clock_s.unwrap_or_default()][..]),
            ("velocity_ecef_m_s", &velocity[..]),
            ("group_delay_s", &[group_delay_s.unwrap_or_default()][..]),
            (
                "clock_relativity_s",
                &[clock_relativity_s.unwrap_or_default()][..],
            ),
            ("variance_m2", &[variance_m2][..]),
        ] {
            if !values.iter().all(|value| value.is_finite()) {
                return Err(PyValueError::new_err(format!("{name} must be finite")));
            }
        }
        if variance_m2 < 0.0 {
            return Err(PyValueError::new_err("variance_m2 must not be negative"));
        }
        Ok(Self {
            position_ecef_m,
            clock_s,
            velocity_ecef_m_s,
            group_delay_s,
            clock_relativity_s,
            variance_m2,
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .downcast::<Self>()
            .is_ok_and(|other| other.get() == self)
    }

    fn __repr__(&self) -> String {
        let clock = self
            .clock_s
            .map_or_else(|| "None".to_owned(), |clock| format!("{clock:?}"));
        format!(
            "EphemerisFunctionState(position_ecef_m={:?}, clock_s={clock})",
            self.position_ecef_m
        )
    }
}

/// A function of the caller as an ephemeris source.
///
/// `state(satellite, t_j2000_s, remainder_s)` gets the satellite, such as `"G05"`, and the
/// time in seconds since J2000 in the time scale `time_scale`; `remainder_s` is the part of
/// the time that `t_j2000_s` cannot hold, below a microsecond. It returns an
/// `EphemerisFunctionState`, or `None` for a satellite without a state at that time, which a
/// solve treats as one without ephemeris. An exception it raises ends the call and is
/// raised by it.
///
/// `clock_includes_relativity` says whether the clocks contain the relativistic correction;
/// a precise point position adds the correction when they do not. `time_scale`, a
/// `TimeScale`, is required by the solves over observation files, which convert their epochs
/// to it.
///
/// The function runs on the thread of the call and holds the GIL, so a batch of solves over
/// it takes one thread.
#[pyclass(
    module = "sidereon._sidereon",
    name = "EphemerisFunctionSource",
    frozen
)]
pub struct PyEphemerisFunctionSource {
    #[pyo3(get)]
    state: Py<PyAny>,
    #[pyo3(get)]
    clock_includes_relativity: bool,
    time_scale: Option<TimeScale>,
}

#[pymethods]
impl PyEphemerisFunctionSource {
    #[new]
    #[pyo3(signature = (state, *, clock_includes_relativity=false, time_scale=None))]
    fn new(
        state: &Bound<'_, PyAny>,
        clock_includes_relativity: bool,
        time_scale: Option<PyTimeScale>,
    ) -> PyResult<Self> {
        if !state.is_callable() {
            return Err(PyTypeError::new_err("state must be callable"));
        }
        Ok(Self {
            state: state.clone().unbind(),
            clock_includes_relativity,
            time_scale: time_scale.map(Into::into),
        })
    }

    #[getter]
    fn time_scale(&self) -> Option<PyTimeScale> {
        self.time_scale.map(Into::into)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "EphemerisFunctionSource({})",
            self.state.bind(py).repr()?
        ))
    }
}

/// [`PyEphemerisFunctionSource`] during one call.
struct FunctionSource<'py> {
    py: Python<'py>,
    source: &'py PyEphemerisFunctionSource,
    /// The first exception. The function is not called again after it.
    failure: RefCell<Option<PyErr>>,
}

impl<'py> FunctionSource<'py> {
    fn new(py: Python<'py>, source: &'py PyEphemerisFunctionSource) -> Self {
        Self {
            py,
            source,
            failure: RefCell::new(None),
        }
    }

    fn call(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<PyEphemerisFunctionState> {
        self.call_split(sat, t_j2000_s, 0.0)
    }

    /// Call the function at the instant of `epoch`, in two parts.
    fn call_at(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
    ) -> Option<PyEphemerisFunctionState> {
        let t_j2000_s = epoch.j2000_seconds();
        let remainder_s = ExactEpoch::from_binary_j2000_seconds(t_j2000_s)
            .map_or(0.0, |rounded| epoch.seconds_since_query(&rounded));
        self.call_split(sat, t_j2000_s, remainder_s)
    }

    fn call_split(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        remainder_s: f64,
    ) -> Option<PyEphemerisFunctionState> {
        if self.failure.borrow().is_some() {
            return None;
        }
        match self.stated(sat, t_j2000_s, remainder_s) {
            Ok(state) => state,
            Err(error) => {
                *self.failure.borrow_mut() = Some(error);
                None
            }
        }
    }

    fn stated(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        remainder_s: f64,
    ) -> PyResult<Option<PyEphemerisFunctionState>> {
        let state =
            self.source
                .state
                .bind(self.py)
                .call1((sat.to_string(), t_j2000_s, remainder_s))?;
        if state.is_none() {
            return Ok(None);
        }
        match state.downcast::<PyEphemerisFunctionState>() {
            Ok(state) => Ok(Some(*state.get())),
            Err(_) => Err(PyTypeError::new_err(format!(
                "the state function must return an EphemerisFunctionState or None, not {}",
                state.get_type().name()?
            ))),
        }
    }
}

fn stated_relativity(state: Option<PyEphemerisFunctionState>) -> ClockRelativity {
    state
        .and_then(|state| state.clock_relativity_s)
        .map_or(ClockRelativity::NotApplicable, ClockRelativity::Term)
}

impl EphemerisSource for FunctionSource<'_> {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.call(sat, t_j2000_s)?;
        Some((state.position_ecef_m, state.clock_s?))
    }

    fn try_position_clock_group_delay_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<([f64; 3], f64, Option<f64>)>>, sidereon_core::Error> {
        Ok(self.call_at(sat, epoch).and_then(|state| {
            Some(Validated::ok((
                state.position_ecef_m,
                state.clock_s?,
                state.group_delay_s,
            )))
        }))
    }

    fn try_transmit_epoch_clock_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> Result<Option<Validated<f64>>, sidereon_core::Error> {
        Ok(self
            .call_at(sat, epoch)
            .and_then(|state| state.clock_s)
            .map(Validated::ok))
    }

    fn try_position_optional_clock_selected_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> Result<Option<Validated<([f64; 3], Option<f64>)>>, sidereon_core::Error> {
        Ok(self
            .call(sat, t_j2000_s)
            .map(|state| Validated::ok((state.position_ecef_m, state.clock_s))))
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        self.call(sat, t_j2000_s)?.group_delay_s
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        stated_relativity(self.call(sat, t_j2000_s))
    }

    fn clock_relativity_for_state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        _position_m: [f64; 3],
    ) -> ClockRelativity {
        stated_relativity(self.call_at(sat, epoch))
    }

    fn query_time_scale(&self) -> Option<TimeScale> {
        self.source.time_scale
    }

    fn ephemeris_variance_m2(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
        _selection_j2000_s: f64,
    ) -> f64 {
        self.call(sat, t_j2000_s)
            .map_or(0.0, |state| state.variance_m2)
    }

    fn ephemeris_variance_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        state_epoch: &ExactEpochQuery,
        _selection_epoch: &ExactEpochQuery,
    ) -> f64 {
        self.call_at(sat, state_epoch)
            .map_or(0.0, |state| state.variance_m2)
    }
}

/// The positions of a function without its velocities: the engine takes the velocity
/// from them.
struct FunctionPositions<'a, 'py>(&'a FunctionSource<'py>);

impl ObservableEphemerisSource for FunctionPositions<'_, '_> {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.0.observable_state_at_j2000_s(sat, t_j2000_s)
    }
}

impl ObservableEphemerisSource for FunctionSource<'_> {
    fn observable_state_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<ObservableState, ObservablesError> {
        self.call(sat, t_j2000_s)
            .map(|state| ObservableState {
                position_ecef_m: state.position_ecef_m,
                clock_s: state.clock_s,
            })
            .ok_or(ObservablesError::NoEphemeris)
    }

    fn observable_time_scale(&self) -> Option<TimeScale> {
        self.source.time_scale
    }

    fn velocity_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<Result<[f64; 3], ObservablesError>> {
        self.call(sat, t_j2000_s)?.velocity_ecef_m_s.map(Ok)
    }

    fn velocity_selected_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        epoch: &ExactEpochQuery,
        selection_j2000_s: f64,
    ) -> Result<[f64; 3], ObservablesError> {
        let state = self
            .call_at(sat, epoch)
            .ok_or(ObservablesError::NoEphemeris)?;
        match state.velocity_ecef_m_s {
            Some(velocity) => Ok(velocity),
            None => FunctionPositions(self).velocity_selected_at_epoch_query(
                sat,
                epoch,
                selection_j2000_s,
            ),
        }
    }

    fn clock_includes_relativity(&self) -> bool {
        self.source.clock_includes_relativity
    }

    fn single_frequency_group_delay_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        EphemerisSource::single_frequency_group_delay_s(self, sat, t_j2000_s)
    }

    fn clock_relativity_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> ClockRelativity {
        EphemerisSource::clock_relativity_s(self, sat, t_j2000_s)
    }
}

/// Refuse limits that are not finite or in the wrong order.
pub(crate) fn least_and_greatest(name: &str, [least, greatest]: [f64; 2]) -> PyResult<()> {
    if !least.is_finite() || !greatest.is_finite() {
        return Err(PyValueError::new_err(format!("{name} must be finite")));
    }
    if least > greatest {
        return Err(PyValueError::new_err(format!(
            "{name} must be the least and the greatest value, got {least} and {greatest}"
        )));
    }
    Ok(())
}

/// The area a broadcast Klobuchar set is for, by the geodetic position of the receiver.
///
/// `longitude_deg` and `latitude_deg` are the least and the greatest value in degrees, which
/// belong to the area. A least value above the greatest and a value that is not finite raise
/// `ValueError`.
#[pyclass(module = "sidereon._sidereon", name = "KlobucharArea", frozen)]
#[derive(Clone, Copy)]
pub struct PyKlobucharArea(pub(crate) KlobucharArea);

#[pymethods]
impl PyKlobucharArea {
    #[new]
    fn new(longitude_deg: [f64; 2], latitude_deg: [f64; 2]) -> PyResult<Self> {
        least_and_greatest("longitude_deg", longitude_deg)?;
        least_and_greatest("latitude_deg", latitude_deg)?;
        Ok(Self(KlobucharArea::new(longitude_deg, latitude_deg)))
    }

    #[getter]
    fn longitude_deg(&self) -> [f64; 2] {
        self.0.longitude_deg
    }

    #[getter]
    fn latitude_deg(&self) -> [f64; 2] {
        self.0.latitude_deg
    }

    /// Whether the receiver at this geodetic position is in the area.
    fn contains(&self, position: &PyWgs84Geodetic) -> PyResult<bool> {
        Ok(self.0.contains(position.try_into()?))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .downcast::<Self>()
            .is_ok_and(|other| other.get().0 == self.0)
    }

    fn __repr__(&self) -> String {
        format!(
            "KlobucharArea(longitude_deg={:?}, latitude_deg={:?})",
            self.0.longitude_deg, self.0.latitude_deg
        )
    }
}

/// The Klobuchar set of the NavIC L1 message with the area the message states for it. The
/// delay of the set is that on L5.
#[pyclass(module = "sidereon._sidereon", name = "NavicL1Klobuchar", frozen)]
#[derive(Clone, Copy)]
pub struct PyNavicL1Klobuchar(NavicL1Klobuchar);

#[pymethods]
impl PyNavicL1Klobuchar {
    #[new]
    fn new(coefficients: PySppKlobucharCoeffs, area: PyKlobucharArea) -> Self {
        Self(NavicL1Klobuchar::new(coefficients.inner, area.0))
    }

    #[getter]
    fn coefficients(&self) -> PySppKlobucharCoeffs {
        PySppKlobucharCoeffs {
            inner: self.0.coefficients,
        }
    }

    #[getter]
    fn area(&self) -> PyKlobucharArea {
        PyKlobucharArea(self.0.area)
    }

    fn __repr__(&self) -> String {
        format!(
            "NavicL1Klobuchar(area={})",
            PyKlobucharArea(self.0.area).__repr__()
        )
    }
}

/// Broadcast ionosphere coefficients for one epoch, per system.
///
/// `gps`, `beidou`, `qzss_wide_area`, `qzss_japan_area` and `navic` are
/// `SppKlobucharCoeffs` and `galileo` is a `GalileoNequickCoeffs`. The delay of the BeiDou set
/// is that on B1I and the delay of the NavIC set that on L5; the others give the delay on L1.
/// The QZSS set for the wide area holds from 60° S to 60° N and from 90° E to 180° E, the one
/// for the area around Japan from 22° N to 50° N and from 110° E to 160° E, and `navic` from the
/// equator to 40° N and from 60° E to 105° E. `navic_l1`, a `NavicL1Klobuchar`, holds in the
/// area it states; outside that area the NavIC satellites take `navic`. A satellite without a
/// set of its own takes the GPS set. A Klobuchar set of eight zeros counts as not stated.
#[pyclass(module = "sidereon._sidereon", name = "BroadcastIonosphere", frozen)]
#[derive(Clone, Copy)]
pub struct PyBroadcastIonosphere(BroadcastIonosphere);

#[pymethods]
impl PyBroadcastIonosphere {
    #[new]
    #[pyo3(signature = (*, gps=None, beidou=None, galileo=None, qzss_wide_area=None, qzss_japan_area=None, navic=None, navic_l1=None))]
    fn new(
        gps: Option<PySppKlobucharCoeffs>,
        beidou: Option<PySppKlobucharCoeffs>,
        galileo: Option<PyGalileoNequickCoeffs>,
        qzss_wide_area: Option<PySppKlobucharCoeffs>,
        qzss_japan_area: Option<PySppKlobucharCoeffs>,
        navic: Option<PySppKlobucharCoeffs>,
        navic_l1: Option<PyNavicL1Klobuchar>,
    ) -> Self {
        let stated = |set: Option<PySppKlobucharCoeffs>| set.and_then(|set| set.stated());
        let mut sets = BroadcastIonosphere::default();
        sets.gps = stated(gps);
        sets.beidou = stated(beidou);
        sets.galileo = galileo.map(|set| set.to_core());
        sets.qzss_wide_area = stated(qzss_wide_area);
        sets.qzss_japan_area = stated(qzss_japan_area);
        sets.navic = stated(navic);
        sets.navic_l1 = navic_l1
            .filter(|set| set.coefficients().stated().is_some())
            .map(|set| set.0);
        Self(sets)
    }

    #[getter]
    fn gps(&self) -> Option<PySppKlobucharCoeffs> {
        self.0.gps.map(|inner| PySppKlobucharCoeffs { inner })
    }

    #[getter]
    fn beidou(&self) -> Option<PySppKlobucharCoeffs> {
        self.0.beidou.map(|inner| PySppKlobucharCoeffs { inner })
    }

    #[getter]
    fn galileo(&self) -> Option<PyGalileoNequickCoeffs> {
        self.0.galileo.map(PyGalileoNequickCoeffs::from_core)
    }

    #[getter]
    fn qzss_wide_area(&self) -> Option<PySppKlobucharCoeffs> {
        self.0
            .qzss_wide_area
            .map(|inner| PySppKlobucharCoeffs { inner })
    }

    #[getter]
    fn qzss_japan_area(&self) -> Option<PySppKlobucharCoeffs> {
        self.0
            .qzss_japan_area
            .map(|inner| PySppKlobucharCoeffs { inner })
    }

    #[getter]
    fn navic(&self) -> Option<PySppKlobucharCoeffs> {
        self.0.navic.map(|inner| PySppKlobucharCoeffs { inner })
    }

    /// The set of the NavIC L1 message with its area.
    #[getter]
    fn navic_l1(&self) -> Option<PyNavicL1Klobuchar> {
        self.0.navic_l1.map(PyNavicL1Klobuchar)
    }

    /// These sets, and those of `other` where these state none.
    fn or_else(&self, other: Self) -> Self {
        Self(self.0.or(other.0))
    }

    fn __repr__(&self) -> String {
        let sets = &self.0;
        let stated: Vec<&str> = [
            ("gps", sets.gps.is_some()),
            ("beidou", sets.beidou.is_some()),
            ("galileo", sets.galileo.is_some()),
            ("qzss_wide_area", sets.qzss_wide_area.is_some()),
            ("qzss_japan_area", sets.qzss_japan_area.is_some()),
            ("navic", sets.navic.is_some()),
            ("navic_l1", sets.navic_l1.is_some()),
        ]
        .into_iter()
        .filter_map(|(name, stated)| stated.then_some(name))
        .collect();
        format!("BroadcastIonosphere({})", stated.join(", "))
    }
}

/// An ephemeris source with ionosphere coefficients of the caller.
///
/// A solve over it takes the coefficients of `ionosphere`, a `BroadcastIonosphere`, instead of
/// those of `source`, at every epoch, where its config states none. The assembly of observation
/// files puts them in the inputs. These are the coefficients of a product the source does not
/// hold, or the QZSS and NavIC sets, which `SppConfig` has no argument for. To keep the sets of
/// a navigation product beside others, state them too. `source` is any ephemeris source. Of
/// another `IonosphereSetSource` it is the source inside, whose sets those of `ionosphere`
/// replace; the attribute `source` gives that inner one. Raises `ValueError` when
/// `ionosphere` states no set.
#[pyclass(module = "sidereon._sidereon", name = "IonosphereSetSource", frozen)]
pub struct PyIonosphereSetSource {
    /// The ephemeris source, never an `IonosphereSetSource`.
    #[pyo3(get)]
    source: Py<PyAny>,
    sets: BroadcastIonosphere,
}

#[pymethods]
impl PyIonosphereSetSource {
    #[new]
    fn new(source: &Bound<'_, PyAny>, ionosphere: PyBroadcastIonosphere) -> PyResult<Self> {
        if ionosphere.0 == BroadcastIonosphere::default() {
            return Err(PyValueError::new_err("ionosphere states no set"));
        }
        if !is_source(source) {
            return Err(not_a_source(source));
        }
        Ok(Self {
            source: inside(source).clone().unbind(),
            sets: ionosphere.0,
        })
    }

    #[getter]
    fn ionosphere(&self) -> PyBroadcastIonosphere {
        PyBroadcastIonosphere(self.sets)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "IonosphereSetSource({}, {})",
            self.source.bind(py).repr()?,
            self.ionosphere().__repr__()
        ))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEphemerisFunctionState>()?;
    m.add_class::<PyEphemerisFunctionSource>()?;
    m.add_class::<PyKlobucharArea>()?;
    m.add_class::<PyNavicL1Klobuchar>()?;
    m.add_class::<PyBroadcastIonosphere>()?;
    m.add_class::<PyIonosphereSetSource>()?;
    Ok(())
}
