//! Python bindings for non-Earth body-fixed frames, IAU WGCCRE 2015
//! orientation models, NAIF binary PCK readers, lunar PA/ME frames, triaxial
//! ellipsoid geometry, planetocentric/planetographic coordinates, sub-observer
//! points, illumination angles, and planetary/lunar surface observers.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use numpy::{PyArray1, PyArray2};
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyAny, PyByteArray, PyBytes, PyDict, PyModule, PyTuple, PyType};

use sidereon_core::astro::body_frames::{
    body_fixed_to_planetocentric as core_body_fixed_to_planetocentric,
    body_fixed_to_planetographic as core_body_fixed_to_planetographic,
    iau_orientation as core_iau_orientation, iau_orientation_angles as core_iau_orientation_angles,
    iau_orientation_by_naif_id as core_iau_orientation_by_naif_id,
    moon_me_orientation_from_kernels as core_moon_me_orientation_from_kernels,
    moon_me_orientation_from_pck as core_moon_me_orientation_from_pck,
    moon_me_to_pa_matrix as core_moon_me_to_pa_matrix,
    moon_me_to_pa_orientation as core_moon_me_to_pa_orientation,
    moon_me_to_pa_position as core_moon_me_to_pa_position,
    moon_me_to_pa_state as core_moon_me_to_pa_state,
    moon_pa_orientation_from_kernels as core_moon_pa_orientation_from_kernels,
    moon_pa_orientation_from_pck as core_moon_pa_orientation_from_pck,
    moon_pa_to_me_matrix as core_moon_pa_to_me_matrix,
    moon_pa_to_me_orientation as core_moon_pa_to_me_orientation,
    moon_pa_to_me_position as core_moon_pa_to_me_position,
    moon_pa_to_me_state as core_moon_pa_to_me_state,
    observe_from_body_surface as core_observe_from_body_surface,
    parse_daf_pck as core_parse_daf_pck,
    planetocentric_surface_to_body_fixed as core_planetocentric_surface_to_body_fixed,
    planetocentric_to_body_fixed as core_planetocentric_to_body_fixed,
    planetographic_to_body_fixed as core_planetographic_to_body_fixed,
    sub_observer_point_on_body as core_sub_observer_point_on_body,
    surface_illumination_angles as core_surface_illumination_angles, BinaryPck, BinaryPckKernels,
    BodyEllipsoid, BodyFixedFrame, BodyFixedPositionKm, BodyFixedStateKm, BodyFrameError,
    BodyInertialPositionKm, BodyInertialStateKm, BodyObserveError as CoreBodyObserveError,
    BodyObserveOptions, BodyOrientation, BodySurfaceLookAngle, BodySurfaceObservation,
    BodySurfaceObserver, BodyTarget, DafPck, IauBody, IauOrientationAngles, IlluminationAngles,
    LocalEnuBasis, MoonFrameSeries, PckError as CorePckError, PckSegmentDescriptor, PckTransform,
    PlanetocentricPosition, PlanetographicPosition, PositiveLongitudeSense, SubPointMethod,
    SubPointResult, MOON_MEAN_RADIUS_KM, MOON_ME_DE421_FRAME_ID, MOON_ME_DE440_ME421_FRAME_ID,
    MOON_PA_DE421_FRAME_ID, MOON_PA_DE440_FRAME_ID, NAIF_MOON_ID,
};
use sidereon_core::astro::spk::{DafByteOrder, DafFileRecord};

use crate::gil::PyErrExt;
use crate::marshal::{fixed_array_from_any, FinitePolicy};
use crate::spk::{spk_detail, PySpk, PySpkKernels};
use crate::{np_array, SidereonError};

fn float_bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn set_float(dict: &Bound<'_, PyDict>, key: &str, value: f64) -> PyResult<()> {
    dict.set_item(key, value)?;
    dict.set_item(format!("{key}_bits"), float_bits(value))
}

fn mat3_to_py<'py>(py: Python<'py>, m: &[[f64; 3]; 3]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = vec![m[0].to_vec(), m[1].to_vec(), m[2].to_vec()];
    PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
}

fn mat6_to_py<'py>(py: Python<'py>, m: &[[f64; 6]; 6]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows: Vec<Vec<f64>> = m.iter().map(|row| row.to_vec()).collect();
    PyArray2::from_vec2(py, &rows).map_err(|err| PyValueError::new_err(err.to_string()))
}

fn extract_vec3(name: &str, value: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    fixed_array_from_any::<3>(name, value, FinitePolicy::AllowNonFinite)
}

fn bytes_from_source(source: &Bound<'_, PyAny>, fn_name: &str) -> PyResult<Vec<u8>> {
    if let Ok(bytes) = source.downcast::<PyBytes>() {
        return Ok(bytes.as_bytes().to_vec());
    }
    if let Ok(buf) = source.downcast::<PyByteArray>() {
        // SAFETY: copied synchronously before any Python code runs.
        return Ok(unsafe { buf.as_bytes() }.to_vec());
    }
    Err(PyValueError::new_err(format!(
        "{fn_name} expects bytes or bytearray"
    )))
}

static BODY_FRAME_ERROR: GILOnceCell<Py<PyType>> = GILOnceCell::new();

const BODY_FRAME_ERROR_DOC: &str = "Raised when a body-fixed frame model, coordinate transform, ellipsoid query, or frame-tag check fails. Subclasses SidereonError and ValueError. `detail` carries the exact engine error variant and fields; it is None on a hand-built instance.";

fn body_frame_error_type(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    BODY_FRAME_ERROR
        .get_or_try_init(py, || -> PyResult<Py<PyType>> {
            let bases = PyTuple::new(
                py,
                [
                    py.get_type::<SidereonError>(),
                    py.get_type::<PyValueError>(),
                ],
            )?;
            let namespace = PyDict::new(py);
            namespace.set_item("__module__", "_sidereon")?;
            namespace.set_item("__doc__", BODY_FRAME_ERROR_DOC)?;
            namespace.set_item("detail", py.None())?;
            let created = py
                .get_type::<PyType>()
                .call1(("BodyFrameError", bases, namespace))?;
            Ok(created.downcast_into::<PyType>()?.unbind())
        })
        .map(|ty| ty.bind(py).clone())
}

create_exception!(
    _sidereon,
    PckError,
    SidereonError,
    "Raised when reading or evaluating a NAIF binary PCK kernel fails. `detail` carries the exact engine error variant and fields; it is None on a hand-built instance."
);

create_exception!(
    _sidereon,
    BodyObserveError,
    SidereonError,
    "Raised when observing a target from a planetary or lunar surface observer fails. `detail` carries the exact engine error variant and fields; it is None on a hand-built instance."
);

fn body_frame_detail<'py>(py: Python<'py>, err: &BodyFrameError) -> PyResult<Bound<'py, PyDict>> {
    let detail = PyDict::new(py);
    detail.set_item("family", "BodyFrameError")?;
    detail.set_item("message", err.to_string())?;
    match err {
        BodyFrameError::InvalidInput { field, reason } => {
            detail.set_item("kind", "invalid_input")?;
            detail.set_item("field", *field)?;
            detail.set_item("reason", *reason)?;
        }
        BodyFrameError::UnknownBody { naif_id } => {
            detail.set_item("kind", "unknown_body")?;
            detail.set_item("naif_id", *naif_id)?;
        }
        BodyFrameError::FrameMismatch { expected, actual } => {
            detail.set_item("kind", "frame_mismatch")?;
            detail.set_item("expected", PyBodyFixedFrame::from(*expected))?;
            detail.set_item("actual", PyBodyFixedFrame::from(*actual))?;
        }
        BodyFrameError::CenterMismatch { expected, actual } => {
            detail.set_item("kind", "center_mismatch")?;
            detail.set_item("expected", *expected)?;
            detail.set_item("actual", *actual)?;
        }
        BodyFrameError::DegenerateGeometry { reason } => {
            detail.set_item("kind", "degenerate_geometry")?;
            detail.set_item("reason", *reason)?;
        }
        BodyFrameError::NonFinite => {
            detail.set_item("kind", "non_finite")?;
        }
        _ => {
            detail.set_item("kind", "unknown")?;
        }
    }
    Ok(detail)
}

fn to_body_frame_err(py: Python<'_>, err: BodyFrameError) -> PyErr {
    let ty = match body_frame_error_type(py) {
        Ok(ty) => ty,
        Err(error) => return error,
    };
    let py_err = PyErr::from_type(ty, err.to_string());
    match body_frame_detail(py, &err) {
        Ok(detail) => {
            if let Err(error) = py_err.exception(py).setattr("detail", detail) {
                return error;
            }
            py_err
        }
        Err(error) => error,
    }
}

fn pck_detail<'py>(py: Python<'py>, err: &CorePckError) -> PyResult<Bound<'py, PyDict>> {
    let detail = PyDict::new(py);
    detail.set_item("family", "PckError")?;
    detail.set_item("message", err.to_string())?;
    match err {
        CorePckError::Io { path, message } => {
            detail.set_item("kind", "io")?;
            detail.set_item("path", path)?;
            detail.set_item("io_message", message)?;
        }
        CorePckError::Truncated {
            context,
            needed,
            actual,
        } => {
            detail.set_item("kind", "truncated")?;
            detail.set_item("context", *context)?;
            detail.set_item("needed", *needed)?;
            detail.set_item("actual", *actual)?;
        }
        CorePckError::UnsupportedDafId { id_word } => {
            detail.set_item("kind", "unsupported_daf_id")?;
            detail.set_item("id_word", id_word)?;
        }
        CorePckError::UnsupportedBinaryFormat { binary_format } => {
            detail.set_item("kind", "unsupported_binary_format")?;
            detail.set_item("binary_format", binary_format)?;
        }
        CorePckError::UnsupportedSummaryShape { nd, ni } => {
            detail.set_item("kind", "unsupported_summary_shape")?;
            detail.set_item("nd", *nd)?;
            detail.set_item("ni", *ni)?;
        }
        CorePckError::InvalidField { field, value } => {
            detail.set_item("kind", "invalid_field")?;
            detail.set_item("field", *field)?;
            detail.set_item("value", *value)?;
        }
        CorePckError::InvalidDoubleField { field, value } => {
            detail.set_item("kind", "invalid_double_field")?;
            detail.set_item("field", *field)?;
            set_float(&detail, "value", *value)?;
        }
        CorePckError::UnknownFrame { frame_id } => {
            detail.set_item("kind", "unknown_frame")?;
            detail.set_item("frame_id", *frame_id)?;
        }
        CorePckError::OutOfCoverage {
            et,
            start_et,
            stop_et,
        } => {
            detail.set_item("kind", "out_of_coverage")?;
            set_float(&detail, "et", *et)?;
            set_float(&detail, "start_et", *start_et)?;
            set_float(&detail, "stop_et", *stop_et)?;
        }
        CorePckError::CoverageGap { frame_id, et } => {
            detail.set_item("kind", "coverage_gap")?;
            detail.set_item("frame_id", *frame_id)?;
            set_float(&detail, "et", *et)?;
        }
        CorePckError::UnsupportedSegmentType { data_type } => {
            detail.set_item("kind", "unsupported_segment_type")?;
            detail.set_item("data_type", *data_type)?;
        }
        CorePckError::InvalidSegmentLayout { context } => {
            detail.set_item("kind", "invalid_segment_layout")?;
            detail.set_item("context", *context)?;
        }
        CorePckError::NonInertialFrameRotation { from, to } => {
            detail.set_item("kind", "non_inertial_frame_rotation")?;
            detail.set_item("from", *from)?;
            detail.set_item("to", *to)?;
        }
        CorePckError::NonFinite => {
            detail.set_item("kind", "non_finite")?;
        }
        _ => {
            detail.set_item("kind", "unknown")?;
        }
    }
    Ok(detail)
}

fn to_pck_err(py: Python<'_>, err: CorePckError) -> PyErr {
    let py_err = PckError::new_err(err.to_string());
    match pck_detail(py, &err) {
        Ok(detail) => {
            if let Err(error) = py_err.exception(py).setattr("detail", detail) {
                return error;
            }
            py_err
        }
        Err(error) => error,
    }
}

fn body_observe_detail<'py>(
    py: Python<'py>,
    err: &CoreBodyObserveError,
) -> PyResult<Bound<'py, PyDict>> {
    let detail = PyDict::new(py);
    detail.set_item("family", "BodyObserveError")?;
    detail.set_item("message", err.to_string())?;
    match err {
        CoreBodyObserveError::BodyFrame(cause) => {
            detail.set_item("kind", "body_frame")?;
            detail.set_item("cause", body_frame_detail(py, cause)?)?;
        }
        CoreBodyObserveError::Spk(cause) => {
            detail.set_item("kind", "spk")?;
            detail.set_item("cause", spk_detail(py, cause)?)?;
        }
        CoreBodyObserveError::ObserverSpeedExceedsLimit {
            speed_km_s,
            limit_km_s,
        } => {
            detail.set_item("kind", "observer_speed_exceeds_limit")?;
            set_float(&detail, "speed_km_s", *speed_km_s)?;
            set_float(&detail, "limit_km_s", *limit_km_s)?;
        }
        CoreBodyObserveError::NonFinite => {
            detail.set_item("kind", "non_finite")?;
        }
        CoreBodyObserveError::DegenerateGeometry => {
            detail.set_item("kind", "degenerate_geometry")?;
        }
        _ => {
            detail.set_item("kind", "unknown")?;
        }
    }
    Ok(detail)
}

fn to_body_observe_err(py: Python<'_>, err: CoreBodyObserveError) -> PyErr {
    let py_err = BodyObserveError::new_err(err.to_string());
    match body_observe_detail(py, &err) {
        Ok(detail) => {
            if let Err(error) = py_err.exception(py).setattr("detail", detail) {
                return error;
            }
            py_err
        }
        Err(error) => error,
    }
}

/// Natural body with an IAU WGCCRE 2015 rotational model from `pck00011.tpc`.
#[pyclass(module = "sidereon._sidereon", name = "IauBody", eq, eq_int, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyIauBody {
    SUN,
    MERCURY,
    VENUS,
    MOON,
    EARTH,
    PHOBOS,
    DEIMOS,
    MARS,
    IO,
    EUROPA,
    GANYMEDE,
    CALLISTO,
    AMALTHEA,
    THEBE,
    ADRASTEA,
    METIS,
    JUPITER,
    MIMAS,
    ENCELADUS,
    TETHYS,
    DIONE,
    RHEA,
    TITAN,
    IAPETUS,
    PHOEBE,
    JANUS,
    EPIMETHEUS,
    HELENE,
    TELESTO,
    CALYPSO,
    ATLAS,
    PROMETHEUS,
    PANDORA,
    PAN,
    SATURN,
    ARIEL,
    UMBRIEL,
    TITANIA,
    OBERON,
    MIRANDA,
    CORDELIA,
    OPHELIA,
    BIANCA,
    CRESSIDA,
    DESDEMONA,
    JULIET,
    PORTIA,
    ROSALIND,
    BELINDA,
    PUCK,
    URANUS,
    TRITON,
    NAIAD,
    THALASSA,
    DESPINA,
    GALATEA,
    LARISSA,
    PROTEUS,
    NEPTUNE,
    CHARON,
    PLUTO,
}

impl From<PyIauBody> for IauBody {
    fn from(value: PyIauBody) -> Self {
        match value {
            PyIauBody::SUN => Self::Sun,
            PyIauBody::MERCURY => Self::Mercury,
            PyIauBody::VENUS => Self::Venus,
            PyIauBody::MOON => Self::Moon,
            PyIauBody::EARTH => Self::Earth,
            PyIauBody::PHOBOS => Self::Phobos,
            PyIauBody::DEIMOS => Self::Deimos,
            PyIauBody::MARS => Self::Mars,
            PyIauBody::IO => Self::Io,
            PyIauBody::EUROPA => Self::Europa,
            PyIauBody::GANYMEDE => Self::Ganymede,
            PyIauBody::CALLISTO => Self::Callisto,
            PyIauBody::AMALTHEA => Self::Amalthea,
            PyIauBody::THEBE => Self::Thebe,
            PyIauBody::ADRASTEA => Self::Adrastea,
            PyIauBody::METIS => Self::Metis,
            PyIauBody::JUPITER => Self::Jupiter,
            PyIauBody::MIMAS => Self::Mimas,
            PyIauBody::ENCELADUS => Self::Enceladus,
            PyIauBody::TETHYS => Self::Tethys,
            PyIauBody::DIONE => Self::Dione,
            PyIauBody::RHEA => Self::Rhea,
            PyIauBody::TITAN => Self::Titan,
            PyIauBody::IAPETUS => Self::Iapetus,
            PyIauBody::PHOEBE => Self::Phoebe,
            PyIauBody::JANUS => Self::Janus,
            PyIauBody::EPIMETHEUS => Self::Epimetheus,
            PyIauBody::HELENE => Self::Helene,
            PyIauBody::TELESTO => Self::Telesto,
            PyIauBody::CALYPSO => Self::Calypso,
            PyIauBody::ATLAS => Self::Atlas,
            PyIauBody::PROMETHEUS => Self::Prometheus,
            PyIauBody::PANDORA => Self::Pandora,
            PyIauBody::PAN => Self::Pan,
            PyIauBody::SATURN => Self::Saturn,
            PyIauBody::ARIEL => Self::Ariel,
            PyIauBody::UMBRIEL => Self::Umbriel,
            PyIauBody::TITANIA => Self::Titania,
            PyIauBody::OBERON => Self::Oberon,
            PyIauBody::MIRANDA => Self::Miranda,
            PyIauBody::CORDELIA => Self::Cordelia,
            PyIauBody::OPHELIA => Self::Ophelia,
            PyIauBody::BIANCA => Self::Bianca,
            PyIauBody::CRESSIDA => Self::Cressida,
            PyIauBody::DESDEMONA => Self::Desdemona,
            PyIauBody::JULIET => Self::Juliet,
            PyIauBody::PORTIA => Self::Portia,
            PyIauBody::ROSALIND => Self::Rosalind,
            PyIauBody::BELINDA => Self::Belinda,
            PyIauBody::PUCK => Self::Puck,
            PyIauBody::URANUS => Self::Uranus,
            PyIauBody::TRITON => Self::Triton,
            PyIauBody::NAIAD => Self::Naiad,
            PyIauBody::THALASSA => Self::Thalassa,
            PyIauBody::DESPINA => Self::Despina,
            PyIauBody::GALATEA => Self::Galatea,
            PyIauBody::LARISSA => Self::Larissa,
            PyIauBody::PROTEUS => Self::Proteus,
            PyIauBody::NEPTUNE => Self::Neptune,
            PyIauBody::CHARON => Self::Charon,
            PyIauBody::PLUTO => Self::Pluto,
        }
    }
}

impl TryFrom<IauBody> for PyIauBody {
    type Error = PyErr;

    fn try_from(value: IauBody) -> PyResult<Self> {
        match value {
            IauBody::Sun => Ok(Self::SUN),
            IauBody::Mercury => Ok(Self::MERCURY),
            IauBody::Venus => Ok(Self::VENUS),
            IauBody::Moon => Ok(Self::MOON),
            IauBody::Earth => Ok(Self::EARTH),
            IauBody::Phobos => Ok(Self::PHOBOS),
            IauBody::Deimos => Ok(Self::DEIMOS),
            IauBody::Mars => Ok(Self::MARS),
            IauBody::Io => Ok(Self::IO),
            IauBody::Europa => Ok(Self::EUROPA),
            IauBody::Ganymede => Ok(Self::GANYMEDE),
            IauBody::Callisto => Ok(Self::CALLISTO),
            IauBody::Amalthea => Ok(Self::AMALTHEA),
            IauBody::Thebe => Ok(Self::THEBE),
            IauBody::Adrastea => Ok(Self::ADRASTEA),
            IauBody::Metis => Ok(Self::METIS),
            IauBody::Jupiter => Ok(Self::JUPITER),
            IauBody::Mimas => Ok(Self::MIMAS),
            IauBody::Enceladus => Ok(Self::ENCELADUS),
            IauBody::Tethys => Ok(Self::TETHYS),
            IauBody::Dione => Ok(Self::DIONE),
            IauBody::Rhea => Ok(Self::RHEA),
            IauBody::Titan => Ok(Self::TITAN),
            IauBody::Iapetus => Ok(Self::IAPETUS),
            IauBody::Phoebe => Ok(Self::PHOEBE),
            IauBody::Janus => Ok(Self::JANUS),
            IauBody::Epimetheus => Ok(Self::EPIMETHEUS),
            IauBody::Helene => Ok(Self::HELENE),
            IauBody::Telesto => Ok(Self::TELESTO),
            IauBody::Calypso => Ok(Self::CALYPSO),
            IauBody::Atlas => Ok(Self::ATLAS),
            IauBody::Prometheus => Ok(Self::PROMETHEUS),
            IauBody::Pandora => Ok(Self::PANDORA),
            IauBody::Pan => Ok(Self::PAN),
            IauBody::Saturn => Ok(Self::SATURN),
            IauBody::Ariel => Ok(Self::ARIEL),
            IauBody::Umbriel => Ok(Self::UMBRIEL),
            IauBody::Titania => Ok(Self::TITANIA),
            IauBody::Oberon => Ok(Self::OBERON),
            IauBody::Miranda => Ok(Self::MIRANDA),
            IauBody::Cordelia => Ok(Self::CORDELIA),
            IauBody::Ophelia => Ok(Self::OPHELIA),
            IauBody::Bianca => Ok(Self::BIANCA),
            IauBody::Cressida => Ok(Self::CRESSIDA),
            IauBody::Desdemona => Ok(Self::DESDEMONA),
            IauBody::Juliet => Ok(Self::JULIET),
            IauBody::Portia => Ok(Self::PORTIA),
            IauBody::Rosalind => Ok(Self::ROSALIND),
            IauBody::Belinda => Ok(Self::BELINDA),
            IauBody::Puck => Ok(Self::PUCK),
            IauBody::Uranus => Ok(Self::URANUS),
            IauBody::Triton => Ok(Self::TRITON),
            IauBody::Naiad => Ok(Self::NAIAD),
            IauBody::Thalassa => Ok(Self::THALASSA),
            IauBody::Despina => Ok(Self::DESPINA),
            IauBody::Galatea => Ok(Self::GALATEA),
            IauBody::Larissa => Ok(Self::LARISSA),
            IauBody::Proteus => Ok(Self::PROTEUS),
            IauBody::Neptune => Ok(Self::NEPTUNE),
            IauBody::Charon => Ok(Self::CHARON),
            IauBody::Pluto => Ok(Self::PLUTO),
            other => Err(PyValueError::new_err(format!(
                "unsupported IauBody {other:?}"
            ))),
        }
    }
}

#[pymethods]
impl PyIauBody {
    /// All 61 bodies included in the embedded IAU WGCCRE 2015 table, in
    /// ascending NAIF ID order.
    #[staticmethod]
    fn all() -> PyResult<Vec<Self>> {
        IauBody::ALL
            .iter()
            .copied()
            .map(TryInto::try_into)
            .collect()
    }

    /// Look up a body by its NAIF integer body identifier.
    #[staticmethod]
    fn from_naif_id(naif_id: i32) -> PyResult<Option<Self>> {
        IauBody::from_naif_id(naif_id)
            .map(TryInto::try_into)
            .transpose()
    }

    /// NAIF integer body identifier.
    #[getter]
    fn naif_id(&self) -> i32 {
        IauBody::from(*self).naif_id()
    }

    /// Human-readable body name (e.g. `"Mars"`, `"Moon"`).
    #[getter]
    fn name(&self) -> &'static str {
        IauBody::from(*self).name()
    }

    /// Standard SPICE body-fixed frame name (e.g. `"IAU_MARS"`).
    #[getter]
    fn iau_frame_name(&self) -> &'static str {
        IauBody::from(*self).iau_frame_name()
    }

    /// Reference triaxial semi-axes `[a, b, c]` in kilometres as a `(3,)` array.
    #[getter]
    fn radii_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &IauBody::from(*self).radii_km())
    }

    /// Whether the body rotates in a retrograde sense (`dW/dt < 0`).
    #[getter]
    fn is_retrograde(&self) -> bool {
        IauBody::from(*self).is_retrograde()
    }

    /// The tagged `BodyFixedFrame` for this body's `IAU_<BODY>` frame.
    #[getter]
    fn frame(&self) -> PyBodyFixedFrame {
        PyBodyFixedFrame::from(IauBody::from(*self).frame())
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// JPL ephemeris series defining a lunar Principal-Axis / Mean-Earth frame pair.
#[pyclass(
    module = "sidereon._sidereon",
    name = "MoonFrameSeries",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyMoonFrameSeries {
    DE421,
    DE440,
}

impl From<PyMoonFrameSeries> for MoonFrameSeries {
    fn from(value: PyMoonFrameSeries) -> Self {
        match value {
            PyMoonFrameSeries::DE421 => Self::De421,
            PyMoonFrameSeries::DE440 => Self::De440,
        }
    }
}

impl TryFrom<MoonFrameSeries> for PyMoonFrameSeries {
    type Error = PyErr;

    fn try_from(value: MoonFrameSeries) -> PyResult<Self> {
        match value {
            MoonFrameSeries::De421 => Ok(Self::DE421),
            MoonFrameSeries::De440 => Ok(Self::DE440),
            other => Err(PyValueError::new_err(format!(
                "unsupported MoonFrameSeries {other:?}"
            ))),
        }
    }
}

#[pymethods]
impl PyMoonFrameSeries {
    /// NAIF binary PCK frame ID of the Principal-Axis (PA) frame.
    #[getter]
    fn pa_frame_id(&self) -> i32 {
        MoonFrameSeries::from(*self).pa_frame_id()
    }

    /// NAIF frame ID of the Mean-Earth/Polar-Axis (ME) frame.
    #[getter]
    fn me_frame_id(&self) -> i32 {
        MoonFrameSeries::from(*self).me_frame_id()
    }

    /// Euler angles `(z, y, x)` in arcseconds defining `ME -> PA` as a `(3,)` array.
    #[getter]
    fn me_to_pa_euler_arcsec<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &MoonFrameSeries::from(*self).me_to_pa_euler_arcsec())
    }

    /// Tagged `BodyFixedFrame` for this series' Principal-Axis (PA) frame.
    #[getter]
    fn pa_frame(&self) -> PyBodyFixedFrame {
        PyBodyFixedFrame::from(MoonFrameSeries::from(*self).pa_frame())
    }

    /// Tagged `BodyFixedFrame` for this series' Mean-Earth (ME) frame.
    #[getter]
    fn me_frame(&self) -> PyBodyFixedFrame {
        PyBodyFixedFrame::from(MoonFrameSeries::from(*self).me_frame())
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Identifies a specific body-fixed reference frame.
#[pyclass(module = "sidereon._sidereon", name = "BodyFixedFrame", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PyBodyFixedFrame {
    pub(crate) inner: BodyFixedFrame,
}

impl From<BodyFixedFrame> for PyBodyFixedFrame {
    fn from(inner: BodyFixedFrame) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyFixedFrame {
    /// IAU WGCCRE 2015 body-fixed frame (`IAU_<BODY>`) for a named body.
    #[staticmethod]
    fn iau(body: PyIauBody) -> Self {
        Self {
            inner: BodyFixedFrame::Iau(body.into()),
        }
    }

    /// Lunar Principal-Axis (PA) frame for a JPL DE ephemeris series.
    #[staticmethod]
    fn moon_pa(series: PyMoonFrameSeries) -> Self {
        Self {
            inner: BodyFixedFrame::MoonPa(series.into()),
        }
    }

    /// Lunar Mean-Earth/Polar-Axis (ME) frame for a JPL DE ephemeris series.
    #[staticmethod]
    fn moon_me(series: PyMoonFrameSeries) -> Self {
        Self {
            inner: BodyFixedFrame::MoonMe(series.into()),
        }
    }

    /// Binary PCK body-fixed frame identified by NAIF frame ID and center body ID.
    #[staticmethod]
    fn pck_frame(frame_id: i32, body_id: i32) -> Self {
        Self {
            inner: BodyFixedFrame::PckFrame { frame_id, body_id },
        }
    }

    /// Variant tag: `"iau"`, `"moon_pa"`, `"moon_me"`, or `"pck_frame"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            BodyFixedFrame::Iau(_) => "iau",
            BodyFixedFrame::MoonPa(_) => "moon_pa",
            BodyFixedFrame::MoonMe(_) => "moon_me",
            BodyFixedFrame::PckFrame { .. } => "pck_frame",
            _ => "unknown",
        }
    }

    /// NAIF integer identifier of the body at the center of this frame.
    #[getter]
    fn center_body_id(&self) -> i32 {
        self.inner.center_body_id()
    }

    /// `IauBody` when `kind == "iau"`, otherwise `None`.
    #[getter]
    fn iau_body(&self) -> PyResult<Option<PyIauBody>> {
        match self.inner {
            BodyFixedFrame::Iau(body) => Ok(Some(body.try_into()?)),
            _ => Ok(None),
        }
    }

    /// `MoonFrameSeries` when `kind` is `"moon_pa"` or `"moon_me"`, otherwise `None`.
    #[getter]
    fn moon_series(&self) -> PyResult<Option<PyMoonFrameSeries>> {
        match self.inner {
            BodyFixedFrame::MoonPa(series) | BodyFixedFrame::MoonMe(series) => {
                Ok(Some(series.try_into()?))
            }
            _ => Ok(None),
        }
    }

    /// NAIF binary PCK frame ID when `kind == "pck_frame"`, otherwise `None`.
    #[getter]
    fn frame_id(&self) -> Option<i32> {
        match self.inner {
            BodyFixedFrame::PckFrame { frame_id, .. } => Some(frame_id),
            _ => None,
        }
    }

    /// NAIF center body ID when `kind == "pck_frame"`, otherwise `None`.
    #[getter]
    fn body_id(&self) -> Option<i32> {
        match self.inner {
            BodyFixedFrame::PckFrame { body_id, .. } => Some(body_id),
            _ => None,
        }
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.inner.hash(&mut hasher);
        hasher.finish()
    }

    fn __repr__(&self) -> String {
        match self.inner {
            BodyFixedFrame::Iau(body) => match PyIauBody::try_from(body) {
                Ok(py_body) => format!("BodyFixedFrame.iau(IauBody.{py_body:?})"),
                Err(_) => format!("BodyFixedFrame.iau({body:?})"),
            },
            BodyFixedFrame::MoonPa(series) => match PyMoonFrameSeries::try_from(series) {
                Ok(py_series) => format!("BodyFixedFrame.moon_pa(MoonFrameSeries.{py_series:?})"),
                Err(_) => format!("BodyFixedFrame.moon_pa({series:?})"),
            },
            BodyFixedFrame::MoonMe(series) => match PyMoonFrameSeries::try_from(series) {
                Ok(py_series) => format!("BodyFixedFrame.moon_me(MoonFrameSeries.{py_series:?})"),
                Err(_) => format!("BodyFixedFrame.moon_me({series:?})"),
            },
            BodyFixedFrame::PckFrame { frame_id, body_id } => {
                format!("BodyFixedFrame.pck_frame(frame_id={frame_id}, body_id={body_id})")
            }
            other => format!("BodyFixedFrame({other:?})"),
        }
    }
}

/// A Cartesian position in a specific body-fixed reference frame, in kilometres.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BodyFixedPositionKm",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodyFixedPositionKm {
    inner: BodyFixedPositionKm,
}

impl From<BodyFixedPositionKm> for PyBodyFixedPositionKm {
    fn from(inner: BodyFixedPositionKm) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyFixedPositionKm {
    /// Construct a validated body-fixed position in kilometres.
    #[new]
    fn new(
        py: Python<'_>,
        frame: &PyBodyFixedFrame,
        position_km: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let position_km = extract_vec3("position_km", position_km)?;
        let inner = BodyFixedPositionKm::new(frame.inner, position_km)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(Self { inner })
    }

    /// Body-fixed reference frame in which `position_km` is expressed.
    #[getter]
    fn frame(&self) -> PyBodyFixedFrame {
        self.inner.frame.into()
    }

    /// NAIF body ID at the center of `frame`.
    #[getter]
    fn center_body_id(&self) -> i32 {
        self.inner.frame.center_body_id()
    }

    /// Cartesian `[x, y, z]` position in kilometres as a `(3,)` numpy array.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_km)
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyFixedPositionKm(frame={:?}, position_km={:?})",
            self.inner.frame, self.inner.position_km
        )
    }
}

/// A Cartesian position and velocity in a specific body-fixed frame, in km and km/s.
#[pyclass(module = "sidereon._sidereon", name = "BodyFixedStateKm", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodyFixedStateKm {
    inner: BodyFixedStateKm,
}

impl From<BodyFixedStateKm> for PyBodyFixedStateKm {
    fn from(inner: BodyFixedStateKm) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyFixedStateKm {
    /// Construct a validated body-fixed Cartesian state.
    #[new]
    fn new(
        py: Python<'_>,
        frame: &PyBodyFixedFrame,
        position_km: &Bound<'_, PyAny>,
        velocity_km_s: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let position_km = extract_vec3("position_km", position_km)?;
        let velocity_km_s = extract_vec3("velocity_km_s", velocity_km_s)?;
        let inner = BodyFixedStateKm::new(frame.inner, position_km, velocity_km_s)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(Self { inner })
    }

    /// Body-fixed reference frame in which this state is expressed.
    #[getter]
    fn frame(&self) -> PyBodyFixedFrame {
        self.inner.frame.into()
    }

    /// NAIF body ID at the center of `frame`.
    #[getter]
    fn center_body_id(&self) -> i32 {
        self.inner.frame.center_body_id()
    }

    /// Cartesian `[x, y, z]` position in kilometres as a `(3,)` numpy array.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_km)
    }

    /// Cartesian `[vx, vy, vz]` velocity in km/s as a `(3,)` numpy array.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.velocity_km_s)
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyFixedStateKm(frame={:?}, position_km={:?}, velocity_km_s={:?})",
            self.inner.frame, self.inner.position_km, self.inner.velocity_km_s
        )
    }
}

/// A Cartesian position in ICRF/J2000 centered on a specific body, in kilometres.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BodyInertialPositionKm",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodyInertialPositionKm {
    inner: BodyInertialPositionKm,
}

impl From<BodyInertialPositionKm> for PyBodyInertialPositionKm {
    fn from(inner: BodyInertialPositionKm) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyInertialPositionKm {
    /// Construct a validated body-centered ICRF/J2000 position in kilometres.
    #[new]
    fn new(py: Python<'_>, center_body_id: i32, position_km: &Bound<'_, PyAny>) -> PyResult<Self> {
        let position_km = extract_vec3("position_km", position_km)?;
        let inner = BodyInertialPositionKm::new(center_body_id, position_km)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(Self { inner })
    }

    /// NAIF integer ID of the body at the coordinate origin.
    #[getter]
    fn center_body_id(&self) -> i32 {
        self.inner.center_body_id
    }

    /// ICRF/J2000 `[x, y, z]` position relative to `center_body_id`, in km.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_km)
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyInertialPositionKm(center_body_id={}, position_km={:?})",
            self.inner.center_body_id, self.inner.position_km
        )
    }
}

/// A Cartesian state in ICRF/J2000 centered on a specific body, in km and km/s.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BodyInertialStateKm",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodyInertialStateKm {
    inner: BodyInertialStateKm,
}

impl From<BodyInertialStateKm> for PyBodyInertialStateKm {
    fn from(inner: BodyInertialStateKm) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyInertialStateKm {
    /// Construct a validated body-centered ICRF/J2000 state.
    #[new]
    fn new(
        py: Python<'_>,
        center_body_id: i32,
        position_km: &Bound<'_, PyAny>,
        velocity_km_s: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let position_km = extract_vec3("position_km", position_km)?;
        let velocity_km_s = extract_vec3("velocity_km_s", velocity_km_s)?;
        let inner = BodyInertialStateKm::new(center_body_id, position_km, velocity_km_s)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(Self { inner })
    }

    /// NAIF integer ID of the body at the coordinate origin.
    #[getter]
    fn center_body_id(&self) -> i32 {
        self.inner.center_body_id
    }

    /// ICRF/J2000 `[x, y, z]` position in kilometres as a `(3,)` numpy array.
    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_km)
    }

    /// ICRF/J2000 `[vx, vy, vz]` velocity in km/s as a `(3,)` numpy array.
    #[getter]
    fn velocity_km_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.velocity_km_s)
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyInertialStateKm(center_body_id={}, position_km={:?}, velocity_km_s={:?})",
            self.inner.center_body_id, self.inner.position_km, self.inner.velocity_km_s
        )
    }
}

/// Instantaneous orientation of a body-fixed frame relative to ICRF/J2000 at a
/// TDB epoch, carrying both the 3x3 rotation matrix and its time derivative.
#[pyclass(module = "sidereon._sidereon", name = "BodyOrientation", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodyOrientation {
    inner: BodyOrientation,
}

impl From<BodyOrientation> for PyBodyOrientation {
    fn from(inner: BodyOrientation) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyOrientation {
    /// Body-fixed reference frame defined by this orientation.
    #[getter]
    fn frame(&self) -> PyBodyFixedFrame {
        self.inner.frame.into()
    }

    /// Evaluation epoch, TDB seconds past J2000.
    #[getter]
    fn et_tdb_s(&self) -> f64 {
        self.inner.et_tdb_s
    }

    /// 3x3 orthogonal rotation matrix mapping ICRF/J2000 vectors to `frame`.
    #[getter]
    fn rotation_icrf_to_fixed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat3_to_py(py, &self.inner.rotation_icrf_to_fixed)
    }

    /// Time derivative `dR/dt` of `rotation_icrf_to_fixed` in `s^-1`, shape `(3, 3)`.
    #[getter]
    fn rotation_rate_icrf_to_fixed<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat3_to_py(py, &self.inner.rotation_rate_icrf_to_fixed)
    }

    /// Full 6x6 SPICE-layout state transformation matrix `[[R, 0], [dR/dt, R]]`.
    fn state_transform_6x6<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat6_to_py(py, &self.inner.state_transform_6x6())
    }

    /// Angular velocity vector (rad/s) of `frame` relative to ICRF/J2000,
    /// expressed in ICRF/J2000, matching CSPICE `XF2RAV`.
    fn angular_velocity_icrf_rad_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.angular_velocity_icrf_rad_s())
    }

    /// Angular velocity vector (rad/s) of `frame` relative to ICRF/J2000,
    /// expressed in `frame`.
    fn angular_velocity_fixed_rad_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.angular_velocity_fixed_rad_s())
    }

    /// Transform a body-centered ICRF/J2000 position into `self.frame`.
    fn icrf_to_body_fixed_position(
        &self,
        py: Python<'_>,
        position: &PyBodyInertialPositionKm,
    ) -> PyResult<PyBodyFixedPositionKm> {
        self.inner
            .icrf_to_body_fixed_position(position.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Transform a body-fixed position in `self.frame` into body-centered ICRF/J2000.
    fn body_fixed_to_icrf_position(
        &self,
        py: Python<'_>,
        position: &PyBodyFixedPositionKm,
    ) -> PyResult<PyBodyInertialPositionKm> {
        self.inner
            .body_fixed_to_icrf_position(position.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Transform a body-centered ICRF/J2000 state into `self.frame`.
    fn icrf_to_body_fixed_state(
        &self,
        py: Python<'_>,
        state: &PyBodyInertialStateKm,
    ) -> PyResult<PyBodyFixedStateKm> {
        self.inner
            .icrf_to_body_fixed_state(state.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Transform a body-fixed state in `self.frame` into body-centered ICRF/J2000.
    fn body_fixed_to_icrf_state(
        &self,
        py: Python<'_>,
        state: &PyBodyFixedStateKm,
    ) -> PyResult<PyBodyInertialStateKm> {
        self.inner
            .body_fixed_to_icrf_state(state.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyOrientation(frame={:?}, et_tdb_s={})",
            self.inner.frame, self.inner.et_tdb_s
        )
    }
}

/// Pole right ascension, declination, prime-meridian angle, and their rates.
#[pyclass(
    module = "sidereon._sidereon",
    name = "IauOrientationAngles",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyIauOrientationAngles {
    inner: IauOrientationAngles,
}

impl From<IauOrientationAngles> for PyIauOrientationAngles {
    fn from(inner: IauOrientationAngles) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyIauOrientationAngles {
    /// Body whose IAU rotational model was evaluated.
    #[getter]
    fn body(&self) -> PyResult<PyIauBody> {
        self.inner.body.try_into()
    }

    /// Evaluation epoch, TDB seconds past J2000.
    #[getter]
    fn et_tdb_s(&self) -> f64 {
        self.inner.et_tdb_s
    }

    /// Right ascension of the north pole of rotation (`alpha0`), radians.
    #[getter]
    fn pole_ra_rad(&self) -> f64 {
        self.inner.pole_ra_rad
    }

    /// Declination of the north pole of rotation (`delta0`), radians.
    #[getter]
    fn pole_dec_rad(&self) -> f64 {
        self.inner.pole_dec_rad
    }

    /// Prime meridian angle (`W`), radians on `(-2*pi, 2*pi)`.
    #[getter]
    fn prime_meridian_rad(&self) -> f64 {
        self.inner.prime_meridian_rad
    }

    /// Time derivative of `alpha0`, radians per second.
    #[getter]
    fn pole_ra_rate_rad_s(&self) -> f64 {
        self.inner.pole_ra_rate_rad_s
    }

    /// Time derivative of `delta0`, radians per second.
    #[getter]
    fn pole_dec_rate_rad_s(&self) -> f64 {
        self.inner.pole_dec_rate_rad_s
    }

    /// Time derivative of `W`, radians per second.
    #[getter]
    fn prime_meridian_rate_rad_s(&self) -> f64 {
        self.inner.prime_meridian_rate_rad_s
    }

    /// Prime-meridian angle wrapped onto `[0, 2*pi)` radians.
    #[getter]
    fn prime_meridian_0_2pi_rad(&self) -> f64 {
        self.inner.prime_meridian_0_2pi_rad()
    }

    /// Pole right ascension wrapped onto `[0, 2*pi)` radians.
    #[getter]
    fn pole_ra_0_2pi_rad(&self) -> f64 {
        self.inner.pole_ra_0_2pi_rad()
    }

    /// Build the `BodyOrientation` rotation matrix and rate from these angles.
    #[allow(clippy::wrong_self_convention)]
    fn to_orientation(&self) -> PyBodyOrientation {
        self.inner.to_orientation().into()
    }

    fn __repr__(&self) -> String {
        format!(
            "IauOrientationAngles(body={:?}, et_tdb_s={})",
            self.inner.body, self.inner.et_tdb_s
        )
    }
}

/// Declared numeric byte order for a NAIF DAF file.
#[pyclass(
    module = "sidereon._sidereon",
    name = "DafByteOrder",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(non_camel_case_types)]
pub enum PyDafByteOrder {
    LITTLE_ENDIAN,
    BIG_ENDIAN,
}

#[pymethods]
impl PyDafByteOrder {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<DafByteOrder> for PyDafByteOrder {
    fn from(value: DafByteOrder) -> Self {
        match value {
            DafByteOrder::LittleEndian => Self::LITTLE_ENDIAN,
            DafByteOrder::BigEndian => Self::BIG_ENDIAN,
        }
    }
}

/// Parsed metadata from the first NAIF DAF record.
#[pyclass(module = "sidereon._sidereon", name = "DafFileRecord", eq, frozen)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyDafFileRecord {
    inner: DafFileRecord,
}

impl From<DafFileRecord> for PyDafFileRecord {
    fn from(inner: DafFileRecord) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyDafFileRecord {
    #[getter]
    fn id_word(&self) -> &str {
        &self.inner.id_word
    }

    #[getter]
    fn file_type(&self) -> &str {
        &self.inner.file_type
    }

    #[getter]
    fn double_components(&self) -> i32 {
        self.inner.double_components
    }

    #[getter]
    fn integer_components(&self) -> i32 {
        self.inner.integer_components
    }

    #[getter]
    fn internal_name(&self) -> &str {
        &self.inner.internal_name
    }

    #[getter]
    fn forward_record(&self) -> i32 {
        self.inner.forward_record
    }

    #[getter]
    fn backward_record(&self) -> i32 {
        self.inner.backward_record
    }

    #[getter]
    fn free_address(&self) -> i32 {
        self.inner.free_address
    }

    #[getter]
    fn byte_order(&self) -> PyDafByteOrder {
        self.inner.byte_order.into()
    }

    #[getter]
    fn binary_format(&self) -> &str {
        &self.inner.binary_format
    }

    fn __repr__(&self) -> String {
        format!(
            "DafFileRecord(id_word={:?}, internal_name={:?}, binary_format={:?})",
            self.inner.id_word, self.inner.internal_name, self.inner.binary_format
        )
    }
}

/// Descriptor for one binary PCK segment from the DAF summary records.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PckSegmentDescriptor",
    eq,
    frozen
)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyPckSegmentDescriptor {
    inner: PckSegmentDescriptor,
}

impl From<PckSegmentDescriptor> for PyPckSegmentDescriptor {
    fn from(inner: PckSegmentDescriptor) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPckSegmentDescriptor {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn start_et(&self) -> f64 {
        self.inner.start_et
    }

    #[getter]
    fn stop_et(&self) -> f64 {
        self.inner.stop_et
    }

    #[getter]
    fn frame_id(&self) -> i32 {
        self.inner.frame_id
    }

    #[getter]
    fn base_frame_id(&self) -> i32 {
        self.inner.base_frame_id
    }

    #[getter]
    fn data_type(&self) -> i32 {
        self.inner.data_type
    }

    #[getter]
    fn start_address(&self) -> i32 {
        self.inner.start_address
    }

    #[getter]
    fn end_address(&self) -> i32 {
        self.inner.end_address
    }

    fn __repr__(&self) -> String {
        format!(
            "PckSegmentDescriptor(name={:?}, frame_id={}, base_frame_id={}, data_type={}, start_et={}, stop_et={})",
            self.inner.name,
            self.inner.frame_id,
            self.inner.base_frame_id,
            self.inner.data_type,
            self.inner.start_et,
            self.inner.stop_et
        )
    }
}

/// Parsed DAF/PCK directory containing the file record and segment descriptors.
#[pyclass(module = "sidereon._sidereon", name = "DafPck", eq, frozen)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyDafPck {
    inner: DafPck,
}

impl From<DafPck> for PyDafPck {
    fn from(inner: DafPck) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyDafPck {
    #[getter]
    fn file_record(&self) -> PyDafFileRecord {
        self.inner.file_record.clone().into()
    }

    #[getter]
    fn segments(&self) -> Vec<PyPckSegmentDescriptor> {
        self.inner
            .segments
            .iter()
            .cloned()
            .map(Into::into)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "DafPck(internal_name={:?}, segments={})",
            self.inner.file_record.internal_name,
            self.inner.segments.len()
        )
    }
}

/// Transformation returned from a binary PCK segment relative to a NAIF
/// inertial base frame.
#[pyclass(module = "sidereon._sidereon", name = "PckTransform", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyPckTransform {
    inner: PckTransform,
}

impl From<PckTransform> for PyPckTransform {
    fn from(inner: PckTransform) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPckTransform {
    #[getter]
    fn frame_id(&self) -> i32 {
        self.inner.frame_id
    }

    #[getter]
    fn base_frame_id(&self) -> i32 {
        self.inner.base_frame_id
    }

    #[getter]
    fn et_tdb_s(&self) -> f64 {
        self.inner.et_tdb_s
    }

    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat3_to_py(py, &self.inner.rotation)
    }

    #[getter]
    fn rotation_rate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat3_to_py(py, &self.inner.rotation_rate)
    }

    /// Full 6x6 SPICE-layout state transformation matrix `[[R, 0], [dR/dt, R]]`.
    fn state_transform_6x6<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat6_to_py(py, &self.inner.state_transform_6x6())
    }

    /// Angular velocity vector (rad/s) expressed in `base_frame_id`.
    fn angular_velocity_base_rad_s<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.angular_velocity_base_rad_s())
    }

    fn __repr__(&self) -> String {
        format!(
            "PckTransform(frame_id={}, base_frame_id={}, et_tdb_s={})",
            self.inner.frame_id, self.inner.base_frame_id, self.inner.et_tdb_s
        )
    }
}

/// In-memory NAIF binary PCK kernel (`.bpc`, DAF/PCK types 2, 3, and 20).
#[pyclass(module = "sidereon._sidereon", name = "BinaryPck", eq, frozen)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyBinaryPck {
    inner: BinaryPck,
}

#[pymethods]
impl PyBinaryPck {
    /// Parse an in-memory binary PCK kernel from `bytes` or `bytearray`.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bytes = bytes_from_source(data, "BinaryPck.from_bytes")?;
        let inner = BinaryPck::from_bytes(&bytes).map_err(|err| to_pck_err(py, err))?;
        Ok(Self { inner })
    }

    /// Read and parse a binary PCK kernel from a filesystem path (`str` or `os.PathLike`).
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = BinaryPck::load(&path).map_err(|err| to_pck_err(py, err))?;
        Ok(Self { inner })
    }

    /// Parsed DAF file-record metadata.
    #[getter]
    fn file_record(&self) -> PyDafFileRecord {
        self.inner.file_record().clone().into()
    }

    /// Parsed segment descriptors in DAF summary order.
    #[getter]
    fn segments(&self) -> Vec<PyPckSegmentDescriptor> {
        self.inner
            .segments()
            .iter()
            .cloned()
            .map(Into::into)
            .collect()
    }

    /// Evaluate the highest-priority segment covering `et_tdb_s` for `frame_id`
    /// in its native `base_frame_id`.
    fn raw_transform(
        &self,
        py: Python<'_>,
        frame_id: i32,
        et_tdb_s: f64,
    ) -> PyResult<PyPckTransform> {
        self.inner
            .raw_transform(frame_id, et_tdb_s)
            .map(Into::into)
            .map_err(|err| to_pck_err(py, err))
    }

    /// Evaluate ICRF/J2000 to body-fixed `BodyOrientation` for `frame_id`.
    fn orientation(
        &self,
        py: Python<'_>,
        frame_id: i32,
        center_body_id: i32,
        et_tdb_s: f64,
    ) -> PyResult<PyBodyOrientation> {
        self.inner
            .orientation(frame_id, center_body_id, et_tdb_s)
            .map(Into::into)
            .map_err(|err| to_pck_err(py, err))
    }

    /// Evaluate the rotation and rate from NAIF built-in inertial frame
    /// `inertial_frame_id` (`1..=21`) to `frame_id` at `et_tdb_s`.
    fn transform_from_inertial_frame(
        &self,
        py: Python<'_>,
        frame_id: i32,
        inertial_frame_id: i32,
        et_tdb_s: f64,
    ) -> PyResult<PyPckTransform> {
        self.inner
            .transform_from_inertial_frame(frame_id, inertial_frame_id, et_tdb_s)
            .map(Into::into)
            .map_err(|err| to_pck_err(py, err))
    }

    fn __repr__(&self) -> String {
        format!(
            "BinaryPck(internal_name={:?}, segments={})",
            self.inner.file_record().internal_name,
            self.inner.segments().len()
        )
    }
}

/// Collection of binary PCK kernels queried with NAIF `PCKSFS` precedence.
#[pyclass(module = "sidereon._sidereon", name = "BinaryPckKernels", eq)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyBinaryPckKernels {
    inner: BinaryPckKernels,
}

#[pymethods]
impl PyBinaryPckKernels {
    /// Build a binary PCK kernel pool from kernels in load order (lowest precedence first).
    #[new]
    #[pyo3(signature = (kernels=Vec::new()))]
    fn new(kernels: Vec<PyBinaryPck>) -> Self {
        let mut inner = BinaryPckKernels::new();
        for kernel in kernels {
            inner.push(kernel.inner);
        }
        Self { inner }
    }

    /// Append a parsed kernel with highest precedence.
    fn push(&mut self, kernel: PyBinaryPck) {
        self.inner.push(kernel.inner);
    }

    /// Parse and append a kernel from bytes with highest precedence.
    fn push_bytes(&mut self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let bytes = bytes_from_source(data, "BinaryPckKernels.push_bytes")?;
        self.inner
            .push_bytes(&bytes)
            .map_err(|err| to_pck_err(py, err))
    }

    /// Read, parse, and append a kernel file with highest precedence.
    fn load(&mut self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        self.inner.load(&path).map_err(|err| to_pck_err(py, err))
    }

    /// Kernels in load order (lowest precedence first).
    #[getter]
    fn kernels(&self) -> Vec<PyBinaryPck> {
        self.inner
            .kernels()
            .iter()
            .cloned()
            .map(|inner| PyBinaryPck { inner })
            .collect()
    }

    /// Whether the kernel pool is empty.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Evaluate the highest-priority segment covering `et_tdb_s` for `frame_id`
    /// in its native `base_frame_id`.
    fn raw_transform(
        &self,
        py: Python<'_>,
        frame_id: i32,
        et_tdb_s: f64,
    ) -> PyResult<PyPckTransform> {
        self.inner
            .raw_transform(frame_id, et_tdb_s)
            .map(Into::into)
            .map_err(|err| to_pck_err(py, err))
    }

    /// Evaluate ICRF/J2000 to body-fixed `BodyOrientation` for `frame_id`.
    fn orientation(
        &self,
        py: Python<'_>,
        frame_id: i32,
        center_body_id: i32,
        et_tdb_s: f64,
    ) -> PyResult<PyBodyOrientation> {
        self.inner
            .orientation(frame_id, center_body_id, et_tdb_s)
            .map(Into::into)
            .map_err(|err| to_pck_err(py, err))
    }

    /// Evaluate the rotation and rate from NAIF built-in inertial frame
    /// `inertial_frame_id` (`1..=21`) to `frame_id` at `et_tdb_s`.
    fn transform_from_inertial_frame(
        &self,
        py: Python<'_>,
        frame_id: i32,
        inertial_frame_id: i32,
        et_tdb_s: f64,
    ) -> PyResult<PyPckTransform> {
        self.inner
            .transform_from_inertial_frame(frame_id, inertial_frame_id, et_tdb_s)
            .map(Into::into)
            .map_err(|err| to_pck_err(py, err))
    }

    fn __repr__(&self) -> String {
        format!("BinaryPckKernels(kernels={})", self.inner.len())
    }
}

/// Reference triaxial ellipsoid for a solar-system body, in kilometres.
#[pyclass(module = "sidereon._sidereon", name = "BodyEllipsoid", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodyEllipsoid {
    inner: BodyEllipsoid,
}

impl From<BodyEllipsoid> for PyBodyEllipsoid {
    fn from(inner: BodyEllipsoid) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodyEllipsoid {
    /// Construct a general triaxial ellipsoid with positive finite semi-axes.
    #[staticmethod]
    fn triaxial(py: Python<'_>, a_km: f64, b_km: f64, c_km: f64) -> PyResult<Self> {
        BodyEllipsoid::triaxial(a_km, b_km, c_km)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct a spherical reference body with `a = b = c = radius_km`.
    #[staticmethod]
    fn sphere(py: Python<'_>, radius_km: f64) -> PyResult<Self> {
        BodyEllipsoid::sphere(radius_km)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct a biaxial ellipsoid with `a = b = equatorial_radius_km` and `c = polar_radius_km`.
    #[staticmethod]
    fn oblate(py: Python<'_>, equatorial_radius_km: f64, polar_radius_km: f64) -> PyResult<Self> {
        BodyEllipsoid::oblate(equatorial_radius_km, polar_radius_km)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct a biaxial ellipsoid from equatorial radius and flattening `f`.
    #[staticmethod]
    fn from_flattening(
        py: Python<'_>,
        equatorial_radius_km: f64,
        flattening: f64,
    ) -> PyResult<Self> {
        BodyEllipsoid::from_flattening(equatorial_radius_km, flattening)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct the reference ellipsoid for an `IauBody` from `pck00011.tpc` radii.
    #[staticmethod]
    fn from_iau_body(body: PyIauBody) -> Self {
        BodyEllipsoid::from_iau_body(body.into()).into()
    }

    #[getter]
    fn a_km(&self) -> f64 {
        self.inner.a_km
    }

    #[getter]
    fn b_km(&self) -> f64 {
        self.inner.b_km
    }

    #[getter]
    fn c_km(&self) -> f64 {
        self.inner.c_km
    }

    /// Semi-axes `[a_km, b_km, c_km]` as a `(3,)` numpy array.
    #[getter]
    fn radii_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.radii_km())
    }

    /// Whether the ellipsoid is biaxial (`a_km == b_km`).
    #[getter]
    fn is_biaxial(&self) -> bool {
        self.inner.is_biaxial()
    }

    /// Polar flattening `(a_km - c_km) / a_km`.
    #[getter]
    fn flattening(&self) -> f64 {
        self.inner.flattening()
    }

    /// Outward unit surface normal at `surface_point_km` as a `(3,)` numpy array.
    fn surface_normal<'py>(
        &self,
        py: Python<'py>,
        surface_point_km: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let point = extract_vec3("surface_point_km", surface_point_km)?;
        let normal = self
            .inner
            .surface_normal(point)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(np_array(py, &normal))
    }

    /// Nearest surface point `(3,)` and signed altitude (km) for `point_km`.
    fn nearest_point<'py>(
        &self,
        py: Python<'py>,
        point_km: &Bound<'_, PyAny>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
        let point = extract_vec3("point_km", point_km)?;
        let (nearest, altitude_km) = self
            .inner
            .nearest_point(point)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok((np_array(py, &nearest), altitude_km))
    }

    /// Scale a non-zero body-fixed direction vector radially onto the ellipsoid surface.
    fn surface_point_at_direction<'py>(
        &self,
        py: Python<'py>,
        direction_km: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let direction = extract_vec3("direction_km", direction_km)?;
        let point = self
            .inner
            .surface_point_at_direction(direction)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(np_array(py, &point))
    }

    /// First intersection of a ray starting at `origin_km` along `direction_km`
    /// with the ellipsoid surface, or `None` if the ray misses.
    fn surface_intercept<'py>(
        &self,
        py: Python<'py>,
        origin_km: &Bound<'_, PyAny>,
        direction_km: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let origin = extract_vec3("origin_km", origin_km)?;
        let direction = extract_vec3("direction_km", direction_km)?;
        let hit = self
            .inner
            .surface_intercept(origin, direction)
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(hit.map(|point| np_array(py, &point)))
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyEllipsoid(a_km={}, b_km={}, c_km={})",
            self.inner.a_km, self.inner.b_km, self.inner.c_km
        )
    }
}

/// Direction in which planetographic longitude increases.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PositiveLongitudeSense",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(clippy::upper_case_acronyms)]
pub enum PyPositiveLongitudeSense {
    EAST,
    WEST,
}

impl From<PyPositiveLongitudeSense> for PositiveLongitudeSense {
    fn from(value: PyPositiveLongitudeSense) -> Self {
        match value {
            PyPositiveLongitudeSense::EAST => Self::East,
            PyPositiveLongitudeSense::WEST => Self::West,
        }
    }
}

impl TryFrom<PositiveLongitudeSense> for PyPositiveLongitudeSense {
    type Error = PyErr;

    fn try_from(value: PositiveLongitudeSense) -> PyResult<Self> {
        match value {
            PositiveLongitudeSense::East => Ok(Self::EAST),
            PositiveLongitudeSense::West => Ok(Self::WEST),
            other => Err(PyValueError::new_err(format!(
                "unsupported PositiveLongitudeSense {other:?}"
            ))),
        }
    }
}

#[pymethods]
impl PyPositiveLongitudeSense {
    /// Standard IAU / SPICE planetographic positive-longitude sense for `body`.
    #[staticmethod]
    fn for_iau_body(body: PyIauBody) -> PyResult<Self> {
        PositiveLongitudeSense::for_iau_body(body.into()).try_into()
    }

    /// Sign factor mapping planetographic longitude to positive-east longitude (`+1.0` or `-1.0`).
    #[getter]
    fn sign(&self) -> f64 {
        PositiveLongitudeSense::from(*self).sign()
    }

    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

/// Planetocentric (latitudinal) coordinates in a body-fixed frame.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PlanetocentricPosition",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyPlanetocentricPosition {
    inner: PlanetocentricPosition,
}

impl From<PlanetocentricPosition> for PyPlanetocentricPosition {
    fn from(inner: PlanetocentricPosition) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPlanetocentricPosition {
    /// Construct validated planetocentric coordinates from radians and kilometres.
    #[staticmethod]
    fn from_radians(
        py: Python<'_>,
        longitude_east_rad: f64,
        latitude_rad: f64,
        radius_km: f64,
    ) -> PyResult<Self> {
        PlanetocentricPosition::from_radians(longitude_east_rad, latitude_rad, radius_km)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct validated planetocentric coordinates from degrees and kilometres.
    #[staticmethod]
    fn from_degrees(
        py: Python<'_>,
        longitude_east_deg: f64,
        latitude_deg: f64,
        radius_km: f64,
    ) -> PyResult<Self> {
        PlanetocentricPosition::from_degrees(longitude_east_deg, latitude_deg, radius_km)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    #[getter]
    fn longitude_east_rad(&self) -> f64 {
        self.inner.longitude_east_rad
    }

    #[getter]
    fn latitude_rad(&self) -> f64 {
        self.inner.latitude_rad
    }

    #[getter]
    fn radius_km(&self) -> f64 {
        self.inner.radius_km
    }

    #[getter]
    fn longitude_east_deg(&self) -> f64 {
        self.inner.longitude_east_deg()
    }

    #[getter]
    fn latitude_deg(&self) -> f64 {
        self.inner.latitude_deg()
    }

    fn __repr__(&self) -> String {
        format!(
            "PlanetocentricPosition(longitude_east_rad={}, latitude_rad={}, radius_km={})",
            self.inner.longitude_east_rad, self.inner.latitude_rad, self.inner.radius_km
        )
    }
}

/// Planetographic coordinates on a spherical, biaxial, or triaxial body.
#[pyclass(
    module = "sidereon._sidereon",
    name = "PlanetographicPosition",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyPlanetographicPosition {
    inner: PlanetographicPosition,
}

impl From<PlanetographicPosition> for PyPlanetographicPosition {
    fn from(inner: PlanetographicPosition) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyPlanetographicPosition {
    /// Construct validated planetographic coordinates from radians and kilometres.
    #[staticmethod]
    fn from_radians(
        py: Python<'_>,
        longitude_rad: f64,
        latitude_rad: f64,
        altitude_km: f64,
        longitude_sense: PyPositiveLongitudeSense,
    ) -> PyResult<Self> {
        PlanetographicPosition::from_radians(
            longitude_rad,
            latitude_rad,
            altitude_km,
            longitude_sense.into(),
        )
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct validated planetographic coordinates from degrees and kilometres.
    #[staticmethod]
    fn from_degrees(
        py: Python<'_>,
        longitude_deg: f64,
        latitude_deg: f64,
        altitude_km: f64,
        longitude_sense: PyPositiveLongitudeSense,
    ) -> PyResult<Self> {
        PlanetographicPosition::from_degrees(
            longitude_deg,
            latitude_deg,
            altitude_km,
            longitude_sense.into(),
        )
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
    }

    #[getter]
    fn longitude_rad(&self) -> f64 {
        self.inner.longitude_rad
    }

    #[getter]
    fn latitude_rad(&self) -> f64 {
        self.inner.latitude_rad
    }

    #[getter]
    fn altitude_km(&self) -> f64 {
        self.inner.altitude_km
    }

    #[getter]
    fn longitude_sense(&self) -> PyResult<PyPositiveLongitudeSense> {
        self.inner.longitude_sense.try_into()
    }

    #[getter]
    fn longitude_deg(&self) -> f64 {
        self.inner.longitude_deg()
    }

    #[getter]
    fn latitude_deg(&self) -> f64 {
        self.inner.latitude_deg()
    }

    fn __repr__(&self) -> String {
        format!(
            "PlanetographicPosition(longitude_rad={}, latitude_rad={}, altitude_km={}, longitude_sense={:?})",
            self.inner.longitude_rad,
            self.inner.latitude_rad,
            self.inner.altitude_km,
            self.inner.longitude_sense
        )
    }
}

/// Method for defining the sub-observer point on a body's reference ellipsoid.
#[pyclass(
    module = "sidereon._sidereon",
    name = "SubPointMethod",
    eq,
    eq_int,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[allow(non_camel_case_types)]
pub enum PySubPointMethod {
    NEAR_POINT,
    INTERCEPT,
}

#[pymethods]
impl PySubPointMethod {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl From<PySubPointMethod> for SubPointMethod {
    fn from(value: PySubPointMethod) -> Self {
        match value {
            PySubPointMethod::NEAR_POINT => Self::NearPoint,
            PySubPointMethod::INTERCEPT => Self::Intercept,
        }
    }
}

/// Result of a sub-observer point computation on a reference ellipsoid.
#[pyclass(module = "sidereon._sidereon", name = "SubPointResult", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PySubPointResult {
    inner: SubPointResult,
}

impl From<SubPointResult> for PySubPointResult {
    fn from(inner: SubPointResult) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySubPointResult {
    #[getter]
    fn surface_point(&self) -> PyBodyFixedPositionKm {
        self.inner.surface_point.into()
    }

    #[getter]
    fn observer_to_surface_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.observer_to_surface_km)
    }

    #[getter]
    fn range_km(&self) -> f64 {
        self.inner.range_km
    }

    #[getter]
    fn altitude_km(&self) -> f64 {
        self.inner.altitude_km
    }

    #[getter]
    fn surface_normal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.surface_normal)
    }

    fn __repr__(&self) -> String {
        format!(
            "SubPointResult(range_km={}, altitude_km={})",
            self.inner.range_km, self.inner.altitude_km
        )
    }
}

/// Surface illumination angles (phase, incidence, and emission).
#[pyclass(module = "sidereon._sidereon", name = "IlluminationAngles", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyIlluminationAngles {
    inner: IlluminationAngles,
}

impl From<IlluminationAngles> for PyIlluminationAngles {
    fn from(inner: IlluminationAngles) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyIlluminationAngles {
    #[getter]
    fn phase_rad(&self) -> f64 {
        self.inner.phase_rad
    }

    #[getter]
    fn incidence_rad(&self) -> f64 {
        self.inner.incidence_rad
    }

    #[getter]
    fn emission_rad(&self) -> f64 {
        self.inner.emission_rad
    }

    #[getter]
    fn phase_deg(&self) -> f64 {
        self.inner.phase_deg()
    }

    #[getter]
    fn incidence_deg(&self) -> f64 {
        self.inner.incidence_deg()
    }

    #[getter]
    fn emission_deg(&self) -> f64 {
        self.inner.emission_deg()
    }

    #[getter]
    fn illuminator_elevation_deg(&self) -> f64 {
        self.inner.illuminator_elevation_deg()
    }

    fn __repr__(&self) -> String {
        format!(
            "IlluminationAngles(phase_deg={}, incidence_deg={}, emission_deg={})",
            self.inner.phase_deg(),
            self.inner.incidence_deg(),
            self.inner.emission_deg()
        )
    }
}

/// Local East-North-Up (ENU) orthonormal basis at a surface observer site.
#[pyclass(module = "sidereon._sidereon", name = "LocalEnuBasis", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyLocalEnuBasis {
    inner: LocalEnuBasis,
}

impl From<LocalEnuBasis> for PyLocalEnuBasis {
    fn from(inner: LocalEnuBasis) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLocalEnuBasis {
    #[getter]
    fn east<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.east)
    }

    #[getter]
    fn north<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.north)
    }

    #[getter]
    fn up<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.up)
    }

    fn __repr__(&self) -> String {
        format!(
            "LocalEnuBasis(east={:?}, north={:?}, up={:?})",
            self.inner.east, self.inner.north, self.inner.up
        )
    }
}

/// Topocentric look angle from a `BodySurfaceObserver` to a target.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BodySurfaceLookAngle",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodySurfaceLookAngle {
    inner: BodySurfaceLookAngle,
}

impl From<BodySurfaceLookAngle> for PyBodySurfaceLookAngle {
    fn from(inner: BodySurfaceLookAngle) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodySurfaceLookAngle {
    #[getter]
    fn azimuth_deg(&self) -> f64 {
        self.inner.azimuth_deg
    }

    #[getter]
    fn elevation_deg(&self) -> f64 {
        self.inner.elevation_deg
    }

    #[getter]
    fn range_km(&self) -> f64 {
        self.inner.range_km
    }

    #[getter]
    fn azimuth_rad(&self) -> f64 {
        self.inner.azimuth_rad
    }

    #[getter]
    fn elevation_rad(&self) -> f64 {
        self.inner.elevation_rad
    }

    #[getter]
    fn topocentric_enu_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.topocentric_enu_km)
    }

    fn __repr__(&self) -> String {
        format!(
            "BodySurfaceLookAngle(azimuth_deg={}, elevation_deg={}, range_km={})",
            self.inner.azimuth_deg, self.inner.elevation_deg, self.inner.range_km
        )
    }
}

/// An observer located on or above the surface of a solar-system body.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BodySurfaceObserver",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodySurfaceObserver {
    inner: BodySurfaceObserver,
}

impl From<BodySurfaceObserver> for PyBodySurfaceObserver {
    fn from(inner: BodySurfaceObserver) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodySurfaceObserver {
    /// Construct a surface observer from a tagged body-fixed Cartesian position.
    #[staticmethod]
    fn from_body_fixed(
        py: Python<'_>,
        position: &PyBodyFixedPositionKm,
        ellipsoid: &PyBodyEllipsoid,
    ) -> PyResult<Self> {
        BodySurfaceObserver::from_body_fixed(position.inner, ellipsoid.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct a surface observer from planetographic coordinates on `ellipsoid`.
    #[staticmethod]
    fn from_planetographic(
        py: Python<'_>,
        frame: &PyBodyFixedFrame,
        ellipsoid: &PyBodyEllipsoid,
        coords: &PyPlanetographicPosition,
    ) -> PyResult<Self> {
        BodySurfaceObserver::from_planetographic(frame.inner, ellipsoid.inner, coords.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Construct a surface observer from planetocentric coordinates.
    #[staticmethod]
    fn from_planetocentric(
        py: Python<'_>,
        frame: &PyBodyFixedFrame,
        ellipsoid: &PyBodyEllipsoid,
        coords: &PyPlanetocentricPosition,
    ) -> PyResult<Self> {
        BodySurfaceObserver::from_planetocentric(frame.inner, ellipsoid.inner, coords.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    #[getter]
    fn frame(&self) -> PyBodyFixedFrame {
        self.inner.frame.into()
    }

    #[getter]
    fn ellipsoid(&self) -> PyBodyEllipsoid {
        self.inner.ellipsoid.into()
    }

    #[getter]
    fn position_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.position_km)
    }

    /// Tagged body-fixed position of this observer.
    #[getter]
    fn position(&self) -> PyBodyFixedPositionKm {
        self.inner.position().into()
    }

    /// Outward unit surface normal at the observer's sub-observer point.
    fn surface_normal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let normal = self
            .inner
            .surface_normal()
            .map_err(|err| to_body_frame_err(py, err))?;
        Ok(np_array(py, &normal))
    }

    /// Local East-North-Up orthonormal basis at the observer's site.
    fn local_enu_basis(&self, py: Python<'_>) -> PyResult<PyLocalEnuBasis> {
        self.inner
            .local_enu_basis()
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    /// Geometric topocentric azimuth, elevation, and range to `target` in the same frame.
    fn look_angle_from_body_fixed(
        &self,
        py: Python<'_>,
        target: &PyBodyFixedPositionKm,
    ) -> PyResult<PyBodySurfaceLookAngle> {
        self.inner
            .look_angle_from_body_fixed(target.inner)
            .map(Into::into)
            .map_err(|err| to_body_frame_err(py, err))
    }

    fn __repr__(&self) -> String {
        format!(
            "BodySurfaceObserver(frame={:?}, position_km={:?})",
            self.inner.frame, self.inner.position_km
        )
    }
}

/// Options controlling light time, solar deflection, and stellar aberration in
/// `observe_from_body_surface`.
#[pyclass(module = "sidereon._sidereon", name = "BodyObserveOptions", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PyBodyObserveOptions {
    inner: BodyObserveOptions,
}

#[pymethods]
impl PyBodyObserveOptions {
    #[new]
    #[pyo3(signature = (*, light_time=sidereon_core::astro::body_frames::BodyObserveOptions::default().light_time, deflection=sidereon_core::astro::body_frames::BodyObserveOptions::default().deflection, aberration=sidereon_core::astro::body_frames::BodyObserveOptions::default().aberration), text_signature = "(*, light_time=True, deflection=True, aberration=True)")]
    fn new(light_time: bool, deflection: bool, aberration: bool) -> Self {
        Self {
            inner: BodyObserveOptions::default()
                .with_light_time(light_time)
                .with_deflection(deflection)
                .with_aberration(aberration),
        }
    }

    /// Pure geometric observation (no light time, no deflection, no aberration).
    #[staticmethod]
    fn geometric() -> Self {
        Self {
            inner: BodyObserveOptions::geometric(),
        }
    }

    /// Astrometric observation (light time only; no deflection or aberration).
    #[staticmethod]
    fn astrometric() -> Self {
        Self {
            inner: BodyObserveOptions::astrometric(),
        }
    }

    fn with_light_time(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_light_time(enabled),
        }
    }

    fn with_deflection(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_deflection(enabled),
        }
    }

    fn with_aberration(&self, enabled: bool) -> Self {
        Self {
            inner: self.inner.with_aberration(enabled),
        }
    }

    #[getter]
    fn light_time(&self) -> bool {
        self.inner.light_time
    }

    #[getter]
    fn deflection(&self) -> bool {
        self.inner.deflection
    }

    #[getter]
    fn aberration(&self) -> bool {
        self.inner.aberration
    }

    fn __repr__(&self) -> String {
        format!(
            "BodyObserveOptions(light_time={}, deflection={}, aberration={})",
            self.inner.light_time, self.inner.deflection, self.inner.aberration
        )
    }
}

enum PyBodyTargetKind {
    Spk {
        kernel: Py<PySpk>,
        naif_id: i32,
    },
    SpkKernels {
        kernels: Py<PySpkKernels>,
        naif_id: i32,
    },
    BarycentricState {
        kernel: Py<PySpk>,
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
    },
    DirectBarycentricStates {
        observer_body_position_km: [f64; 3],
        observer_body_velocity_km_s: [f64; 3],
        target_position_km: [f64; 3],
        target_velocity_km_s: [f64; 3],
        sun_position_km: Option<[f64; 3]>,
    },
}

/// Target specification for `observe_from_body_surface`.
#[pyclass(module = "sidereon._sidereon", name = "BodyTarget", frozen)]
pub struct PyBodyTarget {
    kind: PyBodyTargetKind,
}

#[pymethods]
impl PyBodyTarget {
    /// Target body queried from a single SPK kernel by NAIF ID.
    #[staticmethod]
    fn spk(kernel: Py<PySpk>, naif_id: i32) -> Self {
        Self {
            kind: PyBodyTargetKind::Spk { kernel, naif_id },
        }
    }

    /// Target body queried from a multi-kernel `SpkKernels` stack by NAIF ID.
    #[staticmethod]
    fn spk_kernels(kernels: Py<PySpkKernels>, naif_id: i32) -> Self {
        Self {
            kind: PyBodyTargetKind::SpkKernels { kernels, naif_id },
        }
    }

    /// Caller-supplied target SSB ICRF/J2000 state with an SPK kernel for the
    /// observer host body and Sun.
    #[staticmethod]
    fn barycentric_state(
        kernel: Py<PySpk>,
        position_km: &Bound<'_, PyAny>,
        velocity_km_s: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self {
            kind: PyBodyTargetKind::BarycentricState {
                kernel,
                position_km: extract_vec3("position_km", position_km)?,
                velocity_km_s: extract_vec3("velocity_km_s", velocity_km_s)?,
            },
        })
    }

    /// Fully caller-supplied SSB ICRF/J2000 states at the observation epoch.
    #[staticmethod]
    #[pyo3(signature = (observer_body_position_km, observer_body_velocity_km_s, target_position_km, target_velocity_km_s, *, sun_position_km=None))]
    fn direct_barycentric_states(
        observer_body_position_km: &Bound<'_, PyAny>,
        observer_body_velocity_km_s: &Bound<'_, PyAny>,
        target_position_km: &Bound<'_, PyAny>,
        target_velocity_km_s: &Bound<'_, PyAny>,
        sun_position_km: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let sun_position_km = sun_position_km
            .map(|value| extract_vec3("sun_position_km", value))
            .transpose()?;
        Ok(Self {
            kind: PyBodyTargetKind::DirectBarycentricStates {
                observer_body_position_km: extract_vec3(
                    "observer_body_position_km",
                    observer_body_position_km,
                )?,
                observer_body_velocity_km_s: extract_vec3(
                    "observer_body_velocity_km_s",
                    observer_body_velocity_km_s,
                )?,
                target_position_km: extract_vec3("target_position_km", target_position_km)?,
                target_velocity_km_s: extract_vec3("target_velocity_km_s", target_velocity_km_s)?,
                sun_position_km,
            },
        })
    }

    fn __repr__(&self) -> &'static str {
        match self.kind {
            PyBodyTargetKind::Spk { .. } => "BodyTarget.spk(...)",
            PyBodyTargetKind::SpkKernels { .. } => "BodyTarget.spk_kernels(...)",
            PyBodyTargetKind::BarycentricState { .. } => "BodyTarget.barycentric_state(...)",
            PyBodyTargetKind::DirectBarycentricStates { .. } => {
                "BodyTarget.direct_barycentric_states(...)"
            }
        }
    }
}

/// Full result of `observe_from_body_surface`.
#[pyclass(
    module = "sidereon._sidereon",
    name = "BodySurfaceObservation",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PyBodySurfaceObservation {
    inner: BodySurfaceObservation,
}

impl From<BodySurfaceObservation> for PyBodySurfaceObservation {
    fn from(inner: BodySurfaceObservation) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyBodySurfaceObservation {
    #[getter]
    fn look_angle(&self) -> PyBodySurfaceLookAngle {
        self.inner.look_angle.into()
    }

    #[getter]
    fn light_time_s(&self) -> f64 {
        self.inner.light_time_s
    }

    #[getter]
    fn astrometric_icrf_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.astrometric_icrf_km)
    }

    #[getter]
    fn apparent_icrf_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.apparent_icrf_km)
    }

    #[getter]
    fn apparent_body_fixed_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        np_array(py, &self.inner.apparent_body_fixed_km)
    }

    fn __repr__(&self) -> String {
        format!(
            "BodySurfaceObservation(azimuth_deg={}, elevation_deg={}, range_km={}, light_time_s={})",
            self.inner.look_angle.azimuth_deg,
            self.inner.look_angle.elevation_deg,
            self.inner.look_angle.range_km,
            self.inner.light_time_s
        )
    }
}

/// Evaluate IAU WGCCRE 2015 pole angles, prime meridian, and rates for `body`.
#[pyfunction]
fn iau_orientation_angles(
    py: Python<'_>,
    body: PyIauBody,
    et_tdb_s: f64,
) -> PyResult<PyIauOrientationAngles> {
    core_iau_orientation_angles(body.into(), et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Evaluate the ICRF-to-body-fixed `BodyOrientation` for `body` at `et_tdb_s`.
#[pyfunction]
fn iau_orientation(py: Python<'_>, body: PyIauBody, et_tdb_s: f64) -> PyResult<PyBodyOrientation> {
    core_iau_orientation(body.into(), et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Look up `naif_body_id` in `IauBody` and evaluate `iau_orientation`.
#[pyfunction]
fn iau_orientation_by_naif_id(
    py: Python<'_>,
    naif_body_id: i32,
    et_tdb_s: f64,
) -> PyResult<PyBodyOrientation> {
    core_iau_orientation_by_naif_id(naif_body_id, et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Parse the DAF/PCK file record and segment directory from bytes.
#[pyfunction]
fn parse_daf_pck(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<PyDafPck> {
    let bytes = bytes_from_source(data, "parse_daf_pck")?;
    core_parse_daf_pck(&bytes)
        .map(Into::into)
        .map_err(|err| to_pck_err(py, err))
}

/// Constant 3x3 rotation matrix transforming vectors from lunar ME into lunar PA.
#[pyfunction]
fn moon_me_to_pa_matrix<'py>(
    py: Python<'py>,
    series: PyMoonFrameSeries,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    mat3_to_py(py, &core_moon_me_to_pa_matrix(series.into()))
}

/// Constant 3x3 rotation matrix transforming vectors from lunar PA into lunar ME.
#[pyfunction]
fn moon_pa_to_me_matrix<'py>(
    py: Python<'py>,
    series: PyMoonFrameSeries,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    mat3_to_py(py, &core_moon_pa_to_me_matrix(series.into()))
}

/// Rotate a lunar Principal-Axis position into the matching Mean-Earth frame.
#[pyfunction]
fn moon_pa_to_me_position(
    py: Python<'_>,
    position: &PyBodyFixedPositionKm,
) -> PyResult<PyBodyFixedPositionKm> {
    core_moon_pa_to_me_position(position.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Rotate a lunar Mean-Earth position into the matching Principal-Axis frame.
#[pyfunction]
fn moon_me_to_pa_position(
    py: Python<'_>,
    position: &PyBodyFixedPositionKm,
) -> PyResult<PyBodyFixedPositionKm> {
    core_moon_me_to_pa_position(position.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Rotate a lunar Principal-Axis state into the matching Mean-Earth frame.
#[pyfunction]
fn moon_pa_to_me_state(py: Python<'_>, state: &PyBodyFixedStateKm) -> PyResult<PyBodyFixedStateKm> {
    core_moon_pa_to_me_state(state.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Rotate a lunar Mean-Earth state into the matching Principal-Axis frame.
#[pyfunction]
fn moon_me_to_pa_state(py: Python<'_>, state: &PyBodyFixedStateKm) -> PyResult<PyBodyFixedStateKm> {
    core_moon_me_to_pa_state(state.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Compose an ICRF-to-`MoonPa` orientation into ICRF-to-`MoonMe`.
#[pyfunction]
fn moon_pa_to_me_orientation(
    py: Python<'_>,
    pa_orientation: &PyBodyOrientation,
) -> PyResult<PyBodyOrientation> {
    core_moon_pa_to_me_orientation(&pa_orientation.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Compose an ICRF-to-`MoonMe` orientation into ICRF-to-`MoonPa`.
#[pyfunction]
fn moon_me_to_pa_orientation(
    py: Python<'_>,
    me_orientation: &PyBodyOrientation,
) -> PyResult<PyBodyOrientation> {
    core_moon_me_to_pa_orientation(&me_orientation.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Evaluate ICRF-to-`MoonPa` orientation from a lunar binary PCK kernel.
#[pyfunction]
fn moon_pa_orientation_from_pck(
    py: Python<'_>,
    pck: &PyBinaryPck,
    series: PyMoonFrameSeries,
    et_tdb_s: f64,
) -> PyResult<PyBodyOrientation> {
    core_moon_pa_orientation_from_pck(&pck.inner, series.into(), et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_pck_err(py, err))
}

/// Evaluate ICRF-to-`MoonMe` orientation from a lunar binary PCK kernel.
#[pyfunction]
fn moon_me_orientation_from_pck(
    py: Python<'_>,
    pck: &PyBinaryPck,
    series: PyMoonFrameSeries,
    et_tdb_s: f64,
) -> PyResult<PyBodyOrientation> {
    core_moon_me_orientation_from_pck(&pck.inner, series.into(), et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_pck_err(py, err))
}

/// Evaluate ICRF-to-`MoonPa` orientation from a binary PCK kernel pool.
#[pyfunction]
fn moon_pa_orientation_from_kernels(
    py: Python<'_>,
    kernels: &PyBinaryPckKernels,
    series: PyMoonFrameSeries,
    et_tdb_s: f64,
) -> PyResult<PyBodyOrientation> {
    core_moon_pa_orientation_from_kernels(&kernels.inner, series.into(), et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_pck_err(py, err))
}

/// Evaluate ICRF-to-`MoonMe` orientation from a binary PCK kernel pool.
#[pyfunction]
fn moon_me_orientation_from_kernels(
    py: Python<'_>,
    kernels: &PyBinaryPckKernels,
    series: PyMoonFrameSeries,
    et_tdb_s: f64,
) -> PyResult<PyBodyOrientation> {
    core_moon_me_orientation_from_kernels(&kernels.inner, series.into(), et_tdb_s)
        .map(Into::into)
        .map_err(|err| to_pck_err(py, err))
}

/// Convert planetocentric coordinates to a tagged body-fixed Cartesian position.
#[pyfunction]
fn planetocentric_to_body_fixed(
    py: Python<'_>,
    frame: &PyBodyFixedFrame,
    coords: &PyPlanetocentricPosition,
) -> PyResult<PyBodyFixedPositionKm> {
    core_planetocentric_to_body_fixed(frame.inner, coords.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Convert a tagged body-fixed Cartesian position to planetocentric coordinates.
#[pyfunction]
fn body_fixed_to_planetocentric(
    py: Python<'_>,
    position: &PyBodyFixedPositionKm,
) -> PyResult<PyPlanetocentricPosition> {
    core_body_fixed_to_planetocentric(position.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Convert planetocentric surface `(longitude_east_rad, latitude_rad)` on `ellipsoid`
/// to a tagged body-fixed Cartesian position.
#[pyfunction]
fn planetocentric_surface_to_body_fixed(
    py: Python<'_>,
    frame: &PyBodyFixedFrame,
    ellipsoid: &PyBodyEllipsoid,
    longitude_east_rad: f64,
    latitude_rad: f64,
) -> PyResult<PyBodyFixedPositionKm> {
    core_planetocentric_surface_to_body_fixed(
        frame.inner,
        ellipsoid.inner,
        longitude_east_rad,
        latitude_rad,
    )
    .map(Into::into)
    .map_err(|err| to_body_frame_err(py, err))
}

/// Convert planetographic coordinates on `ellipsoid` to a tagged body-fixed Cartesian position.
#[pyfunction]
fn planetographic_to_body_fixed(
    py: Python<'_>,
    frame: &PyBodyFixedFrame,
    ellipsoid: &PyBodyEllipsoid,
    coords: &PyPlanetographicPosition,
) -> PyResult<PyBodyFixedPositionKm> {
    core_planetographic_to_body_fixed(frame.inner, ellipsoid.inner, coords.inner)
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Convert a tagged body-fixed Cartesian position to planetographic coordinates on `ellipsoid`.
#[pyfunction]
fn body_fixed_to_planetographic(
    py: Python<'_>,
    position: &PyBodyFixedPositionKm,
    ellipsoid: &PyBodyEllipsoid,
    longitude_sense: PyPositiveLongitudeSense,
) -> PyResult<PyPlanetographicPosition> {
    core_body_fixed_to_planetographic(position.inner, ellipsoid.inner, longitude_sense.into())
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Compute the geometric sub-observer point on `ellipsoid` for `observer_position`.
#[pyfunction]
fn sub_observer_point_on_body(
    py: Python<'_>,
    ellipsoid: &PyBodyEllipsoid,
    observer_position: &PyBodyFixedPositionKm,
    method: PySubPointMethod,
) -> PyResult<PySubPointResult> {
    core_sub_observer_point_on_body(ellipsoid.inner, observer_position.inner, method.into())
        .map(Into::into)
        .map_err(|err| to_body_frame_err(py, err))
}

/// Compute geometric surface illumination angles (phase, incidence, emission).
#[pyfunction]
fn surface_illumination_angles(
    py: Python<'_>,
    ellipsoid: &PyBodyEllipsoid,
    surface_point: &PyBodyFixedPositionKm,
    observer_position: &PyBodyFixedPositionKm,
    illuminator_position: &PyBodyFixedPositionKm,
) -> PyResult<PyIlluminationAngles> {
    core_surface_illumination_angles(
        ellipsoid.inner,
        surface_point.inner,
        observer_position.inner,
        illuminator_position.inner,
    )
    .map(Into::into)
    .map_err(|err| to_body_frame_err(py, err))
}

/// Observe `target` from `observer` at `orientation.et_tdb_s` with light time,
/// solar gravitational deflection, and special-relativistic stellar aberration.
#[pyfunction]
#[pyo3(signature = (observer, orientation, target, options=None))]
fn observe_from_body_surface(
    py: Python<'_>,
    observer: &PyBodySurfaceObserver,
    orientation: &PyBodyOrientation,
    target: &PyBodyTarget,
    options: Option<&PyBodyObserveOptions>,
) -> PyResult<PyBodySurfaceObservation> {
    let options = options.map_or_else(BodyObserveOptions::default, |opt| opt.inner);
    let result = match &target.kind {
        PyBodyTargetKind::Spk { kernel, naif_id } => {
            let spk = kernel.borrow(py);
            core_observe_from_body_surface(
                &observer.inner,
                &orientation.inner,
                BodyTarget::Spk {
                    kernel: &spk.inner,
                    naif_id: *naif_id,
                },
                options,
            )
        }
        PyBodyTargetKind::SpkKernels { kernels, naif_id } => {
            let stack = kernels.borrow(py);
            core_observe_from_body_surface(
                &observer.inner,
                &orientation.inner,
                BodyTarget::SpkKernels {
                    kernels: &stack.inner,
                    naif_id: *naif_id,
                },
                options,
            )
        }
        PyBodyTargetKind::BarycentricState {
            kernel,
            position_km,
            velocity_km_s,
        } => {
            let spk = kernel.borrow(py);
            core_observe_from_body_surface(
                &observer.inner,
                &orientation.inner,
                BodyTarget::BarycentricState {
                    kernel: &spk.inner,
                    position_km: *position_km,
                    velocity_km_s: *velocity_km_s,
                },
                options,
            )
        }
        PyBodyTargetKind::DirectBarycentricStates {
            observer_body_position_km,
            observer_body_velocity_km_s,
            target_position_km,
            target_velocity_km_s,
            sun_position_km,
        } => core_observe_from_body_surface(
            &observer.inner,
            &orientation.inner,
            BodyTarget::DirectBarycentricStates {
                observer_body_position_km: *observer_body_position_km,
                observer_body_velocity_km_s: *observer_body_velocity_km_s,
                target_position_km: *target_position_km,
                target_velocity_km_s: *target_velocity_km_s,
                sun_position_km: *sun_position_km,
            },
            options,
        ),
    };
    result
        .map(Into::into)
        .map_err(|err| to_body_observe_err(py, err))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("BodyFrameError", body_frame_error_type(py)?)?;
    let pck_error = py.get_type::<PckError>();
    pck_error.setattr("detail", py.None())?;
    m.add("PckError", &pck_error)?;
    let observe_error = py.get_type::<BodyObserveError>();
    observe_error.setattr("detail", py.None())?;
    m.add("BodyObserveError", &observe_error)?;

    m.add("NAIF_MOON_ID", NAIF_MOON_ID)?;
    m.add("MOON_MEAN_RADIUS_KM", MOON_MEAN_RADIUS_KM)?;
    m.add("MOON_PA_DE421_FRAME_ID", MOON_PA_DE421_FRAME_ID)?;
    m.add("MOON_ME_DE421_FRAME_ID", MOON_ME_DE421_FRAME_ID)?;
    m.add("MOON_PA_DE440_FRAME_ID", MOON_PA_DE440_FRAME_ID)?;
    m.add("MOON_ME_DE440_ME421_FRAME_ID", MOON_ME_DE440_ME421_FRAME_ID)?;

    m.add_class::<PyIauBody>()?;
    m.add_class::<PyMoonFrameSeries>()?;
    m.add_class::<PyBodyFixedFrame>()?;
    m.add_class::<PyBodyFixedPositionKm>()?;
    m.add_class::<PyBodyFixedStateKm>()?;
    m.add_class::<PyBodyInertialPositionKm>()?;
    m.add_class::<PyBodyInertialStateKm>()?;
    m.add_class::<PyBodyOrientation>()?;
    m.add_class::<PyIauOrientationAngles>()?;
    m.add_class::<PyDafByteOrder>()?;
    m.add_class::<PyDafFileRecord>()?;
    m.add_class::<PyPckSegmentDescriptor>()?;
    m.add_class::<PyDafPck>()?;
    m.add_class::<PyPckTransform>()?;
    m.add_class::<PyBinaryPck>()?;
    m.add_class::<PyBinaryPckKernels>()?;
    m.add_class::<PyBodyEllipsoid>()?;
    m.add_class::<PyPositiveLongitudeSense>()?;
    m.add_class::<PyPlanetocentricPosition>()?;
    m.add_class::<PyPlanetographicPosition>()?;
    m.add_class::<PySubPointMethod>()?;
    m.add_class::<PySubPointResult>()?;
    m.add_class::<PyIlluminationAngles>()?;
    m.add_class::<PyLocalEnuBasis>()?;
    m.add_class::<PyBodySurfaceLookAngle>()?;
    m.add_class::<PyBodySurfaceObserver>()?;
    m.add_class::<PyBodyObserveOptions>()?;
    m.add_class::<PyBodyTarget>()?;
    m.add_class::<PyBodySurfaceObservation>()?;

    m.add_function(wrap_pyfunction!(iau_orientation_angles, m)?)?;
    m.add_function(wrap_pyfunction!(iau_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(iau_orientation_by_naif_id, m)?)?;
    m.add_function(wrap_pyfunction!(parse_daf_pck, m)?)?;
    m.add_function(wrap_pyfunction!(moon_me_to_pa_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(moon_pa_to_me_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(moon_pa_to_me_position, m)?)?;
    m.add_function(wrap_pyfunction!(moon_me_to_pa_position, m)?)?;
    m.add_function(wrap_pyfunction!(moon_pa_to_me_state, m)?)?;
    m.add_function(wrap_pyfunction!(moon_me_to_pa_state, m)?)?;
    m.add_function(wrap_pyfunction!(moon_pa_to_me_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(moon_me_to_pa_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(moon_pa_orientation_from_pck, m)?)?;
    m.add_function(wrap_pyfunction!(moon_me_orientation_from_pck, m)?)?;
    m.add_function(wrap_pyfunction!(moon_pa_orientation_from_kernels, m)?)?;
    m.add_function(wrap_pyfunction!(moon_me_orientation_from_kernels, m)?)?;
    m.add_function(wrap_pyfunction!(planetocentric_to_body_fixed, m)?)?;
    m.add_function(wrap_pyfunction!(body_fixed_to_planetocentric, m)?)?;
    m.add_function(wrap_pyfunction!(planetocentric_surface_to_body_fixed, m)?)?;
    m.add_function(wrap_pyfunction!(planetographic_to_body_fixed, m)?)?;
    m.add_function(wrap_pyfunction!(body_fixed_to_planetographic, m)?)?;
    m.add_function(wrap_pyfunction!(sub_observer_point_on_body, m)?)?;
    m.add_function(wrap_pyfunction!(surface_illumination_angles, m)?)?;
    m.add_function(wrap_pyfunction!(observe_from_body_surface, m)?)?;
    Ok(())
}
