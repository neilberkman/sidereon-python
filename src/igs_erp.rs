//! IGS Earth rotation parameters and zonal-tide restoration.

use std::sync::Arc;

use numpy::PyArray1;
use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use sidereon_core::igs_erp as core;

use crate::earth_orientation::{PyIers2010EarthOrientationProvider, PyIers2010EopSample};
use crate::eop::PyMissingFieldPolicy;
use crate::eop::PyPolarMotionSample;
use crate::rinex_clock::PyClockInstant;
use crate::{binding_error, np_array};

create_exception!(
    _sidereon,
    ErpError,
    PyValueError,
    "An IGS ERP file could not be read, converted, or evaluated."
);

fn erp_error(error: core::ErpError) -> PyErr {
    use core::ErpError as Error;
    let exception = ErpError::new_err(error.to_string());
    match error {
        Error::EmptyInput => binding_error(exception, "empty_input", |_| Ok(())),
        Error::InvalidUtf8 => binding_error(exception, "invalid_utf8", |_| Ok(())),
        Error::UnsupportedVersion { line, reason } => {
            binding_error(exception, "unsupported_version", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", reason)
            })
        }
        Error::InvalidHeader { line, reason } => {
            binding_error(exception, "invalid_header", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", reason)
            })
        }
        Error::MixedConventions { line } => {
            binding_error(exception, "mixed_conventions", |detail| {
                detail.set_item("line", line)
            })
        }
        Error::MalformedLine { line, reason } => {
            binding_error(exception, "malformed_line", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", reason)
            })
        }
        Error::MalformedField { line, error } => {
            binding_error(exception, "malformed_field", |detail| {
                detail.set_item("line", line)?;
                detail.set_item("reason", error.to_string())
            })
        }
        Error::ZonalTidesRemoved { ut1, lod } => {
            binding_error(exception, "zonal_tides_removed", |detail| {
                detail.set_item("ut1", PyErpUt1Convention::try_from(ut1)?)?;
                detail.set_item("lod", PyErpLodConvention::try_from(lod)?)
            })
        }
        Error::OutOfCoverage {
            requested_mjd,
            first_mjd,
            last_mjd,
        } => binding_error(exception, "out_of_coverage", |detail| {
            detail.set_item("requested_mjd", requested_mjd)?;
            detail.set_item("first_mjd", first_mjd)?;
            detail.set_item("last_mjd", last_mjd)
        }),
        Error::InvalidInput { field, reason } => {
            binding_error(exception, "invalid_input", |detail| {
                detail.set_item("field", field)?;
                detail.set_item("reason", reason)
            })
        }
        Error::ProviderError(error) => binding_error(exception, "provider_error", |detail| {
            detail.set_item("reason", error.to_string())
        }),
        _ => exception,
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ErpEvalOptions", frozen)]
struct PyErpEvalOptions {
    options: core::ErpEvalOptions,
    zonal_tide_policy: PyErpZonalTidePolicy,
    out_of_range_policy: PyErpOutOfRangePolicy,
}

#[pymethods]
impl PyErpEvalOptions {
    #[new]
    #[pyo3(signature = (*, zonal_tide_policy=PyErpZonalTidePolicy::default(), out_of_range_policy=PyErpOutOfRangePolicy::default()))]
    fn new(
        zonal_tide_policy: PyErpZonalTidePolicy,
        out_of_range_policy: PyErpOutOfRangePolicy,
    ) -> Self {
        Self {
            options: core::ErpEvalOptions::new()
                .with_zonal_tide_policy(zonal_tide_policy.into())
                .with_out_of_range_policy(out_of_range_policy.into()),
            zonal_tide_policy,
            out_of_range_policy,
        }
    }

    #[staticmethod]
    fn rtklib_compatible() -> Self {
        Self::new(
            PyErpZonalTidePolicy::REFUSE_REGULARIZED,
            PyErpOutOfRangePolicy::EXTRAPOLATE_RTKLIB,
        )
    }

    #[getter]
    fn zonal_tide_policy(&self) -> PyErpZonalTidePolicy {
        self.zonal_tide_policy
    }

    #[getter]
    fn out_of_range_policy(&self) -> PyErpOutOfRangePolicy {
        self.out_of_range_policy
    }
}

#[pyclass(module = "sidereon._sidereon", name = "IgsErpFile", frozen)]
struct PyIgsErpFile(core::IgsErpFile);

#[pymethods]
impl PyIgsErpFile {
    #[staticmethod]
    fn parse(text: &str) -> PyResult<Self> {
        core::IgsErpFile::parse(text).map(Self).map_err(erp_error)
    }

    #[staticmethod]
    fn parse_bytes(data: &[u8]) -> PyResult<Self> {
        core::IgsErpFile::parse_bytes(data)
            .map(Self)
            .map_err(erp_error)
    }

    #[getter]
    fn header(&self) -> PyIgsErpHeader {
        PyIgsErpHeader(self.0.header.clone())
    }

    #[getter]
    fn records(&self) -> Vec<PyIgsErpRecord> {
        self.0.records.iter().cloned().map(PyIgsErpRecord).collect()
    }

    #[getter]
    fn has_zonal_tides_removed(&self) -> bool {
        self.0.has_zonal_tides_removed()
    }

    fn restore_zonal_tides(&self) -> PyResult<Self> {
        self.0.restore_zonal_tides().map(Self).map_err(erp_error)
    }

    #[pyo3(signature = (epoch, *, options=None))]
    fn evaluate(
        &self,
        epoch: &PyClockInstant,
        options: Option<&PyErpEvalOptions>,
    ) -> PyResult<PyErpValue> {
        let options = options.map_or_else(core::ErpEvalOptions::default, |options| options.options);
        self.0
            .evaluate_with_options(epoch.to_core(), options)
            .map(PyErpValue)
            .map_err(erp_error)
    }

    #[pyo3(signature = (mjd_utc, *, options=None))]
    fn evaluate_at_utc_mjd(
        &self,
        mjd_utc: f64,
        options: Option<&PyErpEvalOptions>,
    ) -> PyResult<PyErpValue> {
        let options = options.map_or_else(core::ErpEvalOptions::default, |options| options.options);
        self.0
            .evaluate_at_utc_mjd(mjd_utc, options)
            .map(PyErpValue)
            .map_err(erp_error)
    }

    /// `missing_celestial_pole` says what happens to a day without `dX`/`dY`, as
    /// in most IGS files: `KEEP` marks it as missing, `ZERO`
    /// reads 0 and `SKIP_ROW` leaves the day out.
    #[pyo3(signature = (tide_policy=PyErpZonalTidePolicy::default(), *, missing_celestial_pole=PyMissingFieldPolicy::default()))]
    fn to_iers2010_eop_samples(
        &self,
        tide_policy: PyErpZonalTidePolicy,
        missing_celestial_pole: PyMissingFieldPolicy,
    ) -> PyResult<Vec<PyIers2010EopSample>> {
        self.0
            .to_iers2010_eop_samples_with_policy(tide_policy.into(), missing_celestial_pole.into())
            .map(|samples| samples.into_iter().map(PyIers2010EopSample).collect())
            .map_err(erp_error)
    }

    /// `missing_celestial_pole` says what happens to a day without `dX`/`dY`, as
    /// in most IGS files: `KEEP` marks it as missing, and the provider
    /// refuses the epochs next to it, `ZERO`
    /// reads 0 and `SKIP_ROW` leaves the day out.
    #[pyo3(signature = (tide_policy=PyErpZonalTidePolicy::default(), *, missing_celestial_pole=PyMissingFieldPolicy::default()))]
    fn to_iers2010_provider(
        &self,
        tide_policy: PyErpZonalTidePolicy,
        missing_celestial_pole: PyMissingFieldPolicy,
    ) -> PyResult<PyIers2010EarthOrientationProvider> {
        self.0
            .to_iers2010_provider_with_policy(tide_policy.into(), missing_celestial_pole.into())
            .map(Arc::new)
            .map(PyIers2010EarthOrientationProvider)
            .map_err(erp_error)
    }

    fn to_polar_motion_samples(&self) -> PyResult<Vec<PyPolarMotionSample>> {
        self.0
            .to_polar_motion_samples()
            .map(|samples| samples.into_iter().map(PyPolarMotionSample).collect())
            .map_err(erp_error)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ErpNutationOffset", frozen)]
struct PyErpNutationOffset(core::ErpNutationOffset);

#[pymethods]
impl PyErpNutationOffset {
    #[getter]
    fn convention(&self) -> &'static str {
        match self.0 {
            core::ErpNutationOffset::DpsiDeps { .. } => "dpsi_deps",
            core::ErpNutationOffset::DxDy { .. } => "dx_dy",
            _ => "unknown",
        }
    }

    #[getter]
    fn offsets_rad(&self) -> Option<(f64, f64)> {
        match self.0 {
            core::ErpNutationOffset::DpsiDeps {
                dpsi_rad, deps_rad, ..
            } => Some((dpsi_rad, deps_rad)),
            core::ErpNutationOffset::DxDy { dx_rad, dy_rad, .. } => Some((dx_rad, dy_rad)),
            _ => None,
        }
    }

    #[getter]
    fn sigma_rad(&self) -> Option<(Option<f64>, Option<f64>)> {
        match self.0 {
            core::ErpNutationOffset::DpsiDeps {
                dpsi_sigma_rad,
                deps_sigma_rad,
                ..
            } => Some((dpsi_sigma_rad, deps_sigma_rad)),
            core::ErpNutationOffset::DxDy {
                dx_sigma_rad,
                dy_sigma_rad,
                ..
            } => Some((dx_sigma_rad, dy_sigma_rad)),
            _ => None,
        }
    }
}

#[pyfunction]
fn lunisolar_fundamental_arguments(
    py: Python<'_>,
    t_jc: f64,
) -> PyResult<Bound<'_, PyArray1<f64>>> {
    let arguments = core::lunisolar_fundamental_arguments(t_jc).map_err(erp_error)?;
    Ok(np_array(py, &arguments))
}

#[pyfunction]
fn zonal_tide_ut1r_correction(t_jc: f64) -> PyResult<PyZonalTideCorrection> {
    core::zonal_tide_ut1r_correction(t_jc)
        .map(PyZonalTideCorrection)
        .map_err(erp_error)
}

#[pyfunction]
fn zonal_tide_ut1s_correction(t_jc: f64) -> PyResult<PyZonalTideCorrection> {
    core::zonal_tide_ut1s_correction(t_jc)
        .map(PyZonalTideCorrection)
        .map_err(erp_error)
}

#[pyclass(module = "sidereon._sidereon", name = "ErpUt1Convention", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyErpUt1Convention {
    UT1_MINUS_UTC,
    UT1_MINUS_TAI,
    UT1R_MINUS_UTC,
    UT1R_MINUS_TAI,
    UT1S_MINUS_UTC,
    UT1S_MINUS_TAI,
}

#[pymethods]
impl PyErpUt1Convention {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::ErpUt1Convention> for PyErpUt1Convention {
    type Error = PyErr;

    fn try_from(value: core::ErpUt1Convention) -> PyResult<Self> {
        match value {
            core::ErpUt1Convention::Ut1MinusUtc => Ok(Self::UT1_MINUS_UTC),
            core::ErpUt1Convention::Ut1MinusTai => Ok(Self::UT1_MINUS_TAI),
            core::ErpUt1Convention::Ut1rMinusUtc => Ok(Self::UT1R_MINUS_UTC),
            core::ErpUt1Convention::Ut1rMinusTai => Ok(Self::UT1R_MINUS_TAI),
            core::ErpUt1Convention::Ut1sMinusUtc => Ok(Self::UT1S_MINUS_UTC),
            core::ErpUt1Convention::Ut1sMinusTai => Ok(Self::UT1S_MINUS_TAI),
            _ => Err(ErpError::new_err("unrecognized ERP convention")),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ErpLodConvention", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyErpLodConvention {
    LOD,
    LODR,
    LODS,
}

#[pymethods]
impl PyErpLodConvention {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

impl TryFrom<core::ErpLodConvention> for PyErpLodConvention {
    type Error = PyErr;

    fn try_from(value: core::ErpLodConvention) -> PyResult<Self> {
        match value {
            core::ErpLodConvention::Lod => Ok(Self::LOD),
            core::ErpLodConvention::LodR => Ok(Self::LODR),
            core::ErpLodConvention::LodS => Ok(Self::LODS),
            _ => Err(ErpError::new_err("unrecognized ERP convention")),
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ErpZonalTidePolicy", eq, eq_int)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyErpZonalTidePolicy {
    REFUSE_REGULARIZED,
    RESTORE_IERS2010,
}

#[pymethods]
impl PyErpZonalTidePolicy {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyErpZonalTidePolicy: sidereon_core::igs_erp::ErpZonalTidePolicy = sidereon_core::igs_erp::ErpZonalTidePolicy::default(), [REFUSE_REGULARIZED, RESTORE_IERS2010]);

impl From<PyErpZonalTidePolicy> for core::ErpZonalTidePolicy {
    fn from(value: PyErpZonalTidePolicy) -> Self {
        match value {
            PyErpZonalTidePolicy::REFUSE_REGULARIZED => Self::RefuseRegularized,
            PyErpZonalTidePolicy::RESTORE_IERS2010 => Self::RestoreIers2010,
        }
    }
}

#[pyclass(
    module = "sidereon._sidereon",
    name = "ErpOutOfRangePolicy",
    eq,
    eq_int
)]
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum PyErpOutOfRangePolicy {
    STRICT,
    EXTRAPOLATE_RTKLIB,
}

#[pymethods]
impl PyErpOutOfRangePolicy {
    /// Hash as the integer that the member equals.
    fn __hash__(&self) -> isize {
        *self as isize
    }
}

crate::engine_default!(PyErpOutOfRangePolicy: sidereon_core::igs_erp::ErpOutOfRangePolicy = sidereon_core::igs_erp::ErpOutOfRangePolicy::default(), [STRICT, EXTRAPOLATE_RTKLIB]);

impl From<PyErpOutOfRangePolicy> for core::ErpOutOfRangePolicy {
    fn from(value: PyErpOutOfRangePolicy) -> Self {
        match value {
            PyErpOutOfRangePolicy::STRICT => Self::Strict,
            PyErpOutOfRangePolicy::EXTRAPOLATE_RTKLIB => Self::ExtrapolateRtklib,
        }
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ErpCorrelations", frozen)]
struct PyErpCorrelations(core::ErpCorrelations);

#[pymethods]
impl PyErpCorrelations {
    #[getter]
    fn xy(&self) -> f64 {
        self.0.xy
    }

    #[getter]
    fn x_ut1(&self) -> f64 {
        self.0.x_ut1
    }

    #[getter]
    fn y_ut1(&self) -> Option<f64> {
        self.0.y_ut1
    }
}

#[pyclass(module = "sidereon._sidereon", name = "IgsErpHeader", frozen)]
struct PyIgsErpHeader(core::IgsErpHeader);

#[pymethods]
impl PyIgsErpHeader {
    #[getter]
    fn version(&self) -> u8 {
        self.0.version
    }

    #[getter]
    fn comments(&self) -> Vec<String> {
        self.0.comments.clone()
    }

    #[getter]
    fn ut1_convention(&self) -> PyResult<PyErpUt1Convention> {
        self.0.ut1_convention.try_into()
    }

    #[getter]
    fn lod_convention(&self) -> PyResult<PyErpLodConvention> {
        self.0.lod_convention.try_into()
    }
}

#[pyclass(module = "sidereon._sidereon", name = "IgsErpRecord", frozen)]
struct PyIgsErpRecord(core::IgsErpRecord);

#[pymethods]
impl PyIgsErpRecord {
    #[getter]
    fn mjd_utc(&self) -> f64 {
        self.0.mjd_utc
    }

    #[getter]
    fn xp_rad(&self) -> f64 {
        self.0.xp_rad
    }

    #[getter]
    fn yp_rad(&self) -> f64 {
        self.0.yp_rad
    }

    #[getter]
    fn ut1_s(&self) -> f64 {
        self.0.ut1_s
    }

    #[getter]
    fn lod_s_d(&self) -> f64 {
        self.0.lod_s_d
    }

    #[getter]
    fn xp_sigma_rad(&self) -> Option<f64> {
        self.0.xp_sigma_rad
    }

    #[getter]
    fn yp_sigma_rad(&self) -> Option<f64> {
        self.0.yp_sigma_rad
    }

    #[getter]
    fn ut1_sigma_s(&self) -> Option<f64> {
        self.0.ut1_sigma_s
    }

    #[getter]
    fn lod_sigma_s_d(&self) -> Option<f64> {
        self.0.lod_sigma_s_d
    }

    #[getter]
    fn xpr_rad_d(&self) -> Option<f64> {
        self.0.xpr_rad_d
    }

    #[getter]
    fn ypr_rad_d(&self) -> Option<f64> {
        self.0.ypr_rad_d
    }

    #[getter]
    fn xpr_sigma_rad_d(&self) -> Option<f64> {
        self.0.xpr_sigma_rad_d
    }

    #[getter]
    fn ypr_sigma_rad_d(&self) -> Option<f64> {
        self.0.ypr_sigma_rad_d
    }

    #[getter]
    fn nr(&self) -> Option<u32> {
        self.0.nr
    }

    #[getter]
    fn nf(&self) -> Option<u32> {
        self.0.nf
    }

    #[getter]
    fn nt(&self) -> Option<u32> {
        self.0.nt
    }

    #[getter]
    fn correlations(&self) -> Option<PyErpCorrelations> {
        self.0.correlations.map(PyErpCorrelations)
    }

    #[getter]
    fn nutation(&self) -> Option<PyErpNutationOffset> {
        self.0.nutation.map(PyErpNutationOffset)
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ErpValue", frozen)]
struct PyErpValue(core::ErpValue);

#[pymethods]
impl PyErpValue {
    #[getter]
    fn mjd_utc(&self) -> f64 {
        self.0.mjd_utc
    }

    #[getter]
    fn xp_rad(&self) -> f64 {
        self.0.xp_rad
    }

    #[getter]
    fn yp_rad(&self) -> f64 {
        self.0.yp_rad
    }

    #[getter]
    fn ut1_minus_utc_s(&self) -> f64 {
        self.0.ut1_minus_utc_s
    }

    #[getter]
    fn ut1_minus_tai_s(&self) -> f64 {
        self.0.ut1_minus_tai_s
    }

    #[getter]
    fn lod_s_d(&self) -> f64 {
        self.0.lod_s_d
    }

    #[getter]
    fn xpr_rad_d(&self) -> Option<f64> {
        self.0.xpr_rad_d
    }

    #[getter]
    fn ypr_rad_d(&self) -> Option<f64> {
        self.0.ypr_rad_d
    }

    #[getter]
    fn extrapolated(&self) -> bool {
        self.0.extrapolated
    }

    #[getter]
    fn zonal_tides_restored(&self) -> bool {
        self.0.zonal_tides_restored
    }
}

#[pyclass(module = "sidereon._sidereon", name = "ZonalTideCorrection", frozen)]
struct PyZonalTideCorrection(core::ZonalTideCorrection);

#[pymethods]
impl PyZonalTideCorrection {
    #[getter]
    fn dut1_s(&self) -> f64 {
        self.0.dut1_s
    }

    #[getter]
    fn dlod_s_d(&self) -> f64 {
        self.0.dlod_s_d
    }

    #[getter]
    fn domega_rad_s(&self) -> f64 {
        self.0.domega_rad_s
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ErpError", m.py().get_type::<ErpError>())?;
    m.add_class::<PyErpUt1Convention>()?;
    m.add_class::<PyErpLodConvention>()?;
    m.add_class::<PyErpZonalTidePolicy>()?;
    m.add_class::<PyErpOutOfRangePolicy>()?;
    m.add_class::<PyErpCorrelations>()?;
    m.add_class::<PyIgsErpHeader>()?;
    m.add_class::<PyIgsErpRecord>()?;
    m.add_class::<PyErpValue>()?;
    m.add_class::<PyZonalTideCorrection>()?;
    m.add_class::<PyIgsErpFile>()?;
    m.add_class::<PyErpNutationOffset>()?;
    m.add_class::<PyErpEvalOptions>()?;
    m.add_function(wrap_pyfunction!(lunisolar_fundamental_arguments, m)?)?;
    m.add_function(wrap_pyfunction!(zonal_tide_ut1r_correction, m)?)?;
    m.add_function(wrap_pyfunction!(zonal_tide_ut1s_correction, m)?)?;
    Ok(())
}
