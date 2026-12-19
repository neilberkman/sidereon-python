//! Galileo HAS Message Type 1 (MT1) codec and correction structures.
//!
//! Thin marshaling over [`sidereon::has`].

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};

use sidereon::has::{
    dcm_multiplier as core_dcm_multiplier,
    has_mt1_reference_j2000_s as core_has_mt1_reference_j2000_s,
    has_validity_interval_s as core_has_validity_interval_s, HasClockBlock, HasClockCorrection,
    HasClockSystem, HasCodeBias, HasCodeBiasBlock, HasGnssMask, HasMaskBlock, HasMt1Context,
    HasMt1Header, HasMt1Message, HasOrbitBlock, HasOrbitCorrection, HasPhaseBias,
    HasPhaseBiasBlock, HasPhaseBiasConversion, HAS_CLOCK_DO_NOT_USE, HAS_CLOCK_INVALID,
    HAS_CODE_BIAS_INVALID, HAS_ORBIT_ALONG_CROSS_INVALID, HAS_ORBIT_RADIAL_INVALID,
    HAS_PHASE_BIAS_INVALID,
};
use sidereon_core::GnssSatelliteId;

use crate::core_error_detail::attach_core_error_detail;
use crate::frames::PyGnssWeekTow;
use crate::marshal::PyGnssSystem;
use crate::ParseError;

fn parse_satellite(token: &str) -> PyResult<GnssSatelliteId> {
    token
        .parse::<GnssSatelliteId>()
        .map_err(|err| PyValueError::new_err(format!("invalid satellite token {token:?}: {err}")))
}

fn to_has_err(err: sidereon::CoreError) -> PyErr {
    let py_err = match &err {
        sidereon::CoreError::InvalidInput(_) => PyValueError::new_err(err.to_string()),
        _ => ParseError::new_err(err.to_string()),
    };
    attach_core_error_detail(py_err, &err)
}

/// HAS MT1 header.
#[pyclass(module = "sidereon._sidereon", name = "HasMt1Header", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyHasMt1Header {
    pub(crate) inner: HasMt1Header,
}

#[pymethods]
impl PyHasMt1Header {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        toh_s,
        mask=false,
        orbit=false,
        clock_full_set=false,
        clock_subset=false,
        code_bias=false,
        phase_bias=false,
        reserved=0,
        mask_id=0,
        iod_set_id=0,
    ))]
    fn new(
        toh_s: u16,
        mask: bool,
        orbit: bool,
        clock_full_set: bool,
        clock_subset: bool,
        code_bias: bool,
        phase_bias: bool,
        reserved: u8,
        mask_id: u8,
        iod_set_id: u8,
    ) -> Self {
        Self {
            inner: HasMt1Header {
                toh_s,
                mask,
                orbit,
                clock_full_set,
                clock_subset,
                code_bias,
                phase_bias,
                reserved,
                mask_id,
                iod_set_id,
            },
        }
    }

    #[getter]
    fn toh_s(&self) -> u16 {
        self.inner.toh_s
    }

    #[getter]
    fn mask(&self) -> bool {
        self.inner.mask
    }

    #[getter]
    fn orbit(&self) -> bool {
        self.inner.orbit
    }

    #[getter]
    fn clock_full_set(&self) -> bool {
        self.inner.clock_full_set
    }

    #[getter]
    fn clock_subset(&self) -> bool {
        self.inner.clock_subset
    }

    #[getter]
    fn code_bias(&self) -> bool {
        self.inner.code_bias
    }

    #[getter]
    fn phase_bias(&self) -> bool {
        self.inner.phase_bias
    }

    #[getter]
    fn reserved(&self) -> u8 {
        self.inner.reserved
    }

    #[getter]
    fn mask_id(&self) -> u8 {
        self.inner.mask_id
    }

    #[getter]
    fn iod_set_id(&self) -> u8 {
        self.inner.iod_set_id
    }

    fn __repr__(&self) -> String {
        format!(
            "HasMt1Header(toh_s={}, mask={}, orbit={}, clock_full_set={}, clock_subset={}, code_bias={}, phase_bias={}, mask_id={}, iod_set_id={})",
            self.inner.toh_s,
            self.inner.mask,
            self.inner.orbit,
            self.inner.clock_full_set,
            self.inner.clock_subset,
            self.inner.code_bias,
            self.inner.phase_bias,
            self.inner.mask_id,
            self.inner.iod_set_id,
        )
    }
}

/// One GNSS constellation mask inside an HAS MT1 mask block.
#[pyclass(module = "sidereon._sidereon", name = "HasGnssMask", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyHasGnssMask {
    pub(crate) inner: HasGnssMask,
}

#[pymethods]
impl PyHasGnssMask {
    #[new]
    #[pyo3(signature = (system, satellites, signals, cell_mask=None, nav_message=0))]
    fn new(
        system: PyGnssSystem,
        satellites: Vec<u8>,
        signals: Vec<u8>,
        cell_mask: Option<Vec<bool>>,
        nav_message: u8,
    ) -> Self {
        Self {
            inner: HasGnssMask {
                system: system.into(),
                satellites,
                signals,
                cell_mask,
                nav_message,
            },
        }
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system.into()
    }

    #[getter]
    fn satellites(&self) -> Vec<u8> {
        self.inner.satellites.clone()
    }

    #[getter]
    fn signals(&self) -> Vec<u8> {
        self.inner.signals.clone()
    }

    #[getter]
    fn cell_mask(&self) -> Option<Vec<bool>> {
        self.inner.cell_mask.clone()
    }

    #[getter]
    fn nav_message(&self) -> u8 {
        self.inner.nav_message
    }

    fn __repr__(&self) -> String {
        format!(
            "HasGnssMask(system={:?}, satellites={:?}, signals={:?}, nav_message={})",
            self.inner.system, self.inner.satellites, self.inner.signals, self.inner.nav_message,
        )
    }
}

/// HAS MT1 mask block.
#[pyclass(module = "sidereon._sidereon", name = "HasMaskBlock", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyHasMaskBlock {
    pub(crate) inner: HasMaskBlock,
}

#[pymethods]
impl PyHasMaskBlock {
    #[new]
    #[pyo3(signature = (systems, reserved=0))]
    fn new(systems: Vec<PyHasGnssMask>, reserved: u8) -> Self {
        Self {
            inner: HasMaskBlock {
                systems: systems.into_iter().map(|s| s.inner).collect(),
                reserved,
            },
        }
    }

    #[getter]
    fn systems(&self) -> Vec<PyHasGnssMask> {
        self.inner
            .systems
            .iter()
            .cloned()
            .map(|inner| PyHasGnssMask { inner })
            .collect()
    }

    #[getter]
    fn reserved(&self) -> u8 {
        self.inner.reserved
    }

    fn __repr__(&self) -> String {
        format!(
            "HasMaskBlock(systems={}, reserved={})",
            self.inner.systems.len(),
            self.inner.reserved,
        )
    }
}

/// HAS orbit correction for one satellite.
#[pyclass(module = "sidereon._sidereon", name = "HasOrbitCorrection", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyHasOrbitCorrection {
    pub(crate) inner: HasOrbitCorrection,
}

#[pymethods]
impl PyHasOrbitCorrection {
    #[new]
    #[pyo3(signature = (sat, nav_message, iode, radial_m=None, along_m=None, cross_m=None))]
    fn new(
        sat: &str,
        nav_message: u8,
        iode: u32,
        radial_m: Option<f64>,
        along_m: Option<f64>,
        cross_m: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: HasOrbitCorrection {
                sat: parse_satellite(sat)?,
                nav_message,
                iode,
                radial_m,
                along_m,
                cross_m,
            },
        })
    }

    #[getter]
    fn sat(&self) -> String {
        self.inner.sat.to_string()
    }

    #[getter]
    fn nav_message(&self) -> u8 {
        self.inner.nav_message
    }

    #[getter]
    fn iode(&self) -> u32 {
        self.inner.iode
    }

    #[getter]
    fn radial_m(&self) -> Option<f64> {
        self.inner.radial_m
    }

    #[getter]
    fn along_m(&self) -> Option<f64> {
        self.inner.along_m
    }

    #[getter]
    fn cross_m(&self) -> Option<f64> {
        self.inner.cross_m
    }

    fn __repr__(&self) -> String {
        format!(
            "HasOrbitCorrection(sat={:?}, nav_message={}, iode={}, radial_m={:?}, along_m={:?}, cross_m={:?})",
            self.inner.sat.to_string(),
            self.inner.nav_message,
            self.inner.iode,
            self.inner.radial_m,
            self.inner.along_m,
            self.inner.cross_m,
        )
    }
}

/// HAS MT1 orbit correction block.
#[pyclass(module = "sidereon._sidereon", name = "HasOrbitBlock", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyHasOrbitBlock {
    pub(crate) inner: HasOrbitBlock,
}

#[pymethods]
impl PyHasOrbitBlock {
    #[new]
    #[pyo3(signature = (validity_interval, records))]
    fn new(validity_interval: u8, records: Vec<PyHasOrbitCorrection>) -> Self {
        Self {
            inner: HasOrbitBlock {
                validity_interval,
                records: records.into_iter().map(|r| r.inner).collect(),
            },
        }
    }

    #[getter]
    fn validity_interval(&self) -> u8 {
        self.inner.validity_interval
    }

    #[getter]
    fn records(&self) -> Vec<PyHasOrbitCorrection> {
        self.inner
            .records
            .iter()
            .copied()
            .map(|inner| PyHasOrbitCorrection { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "HasOrbitBlock(validity_interval={}, records={})",
            self.inner.validity_interval,
            self.inner.records.len(),
        )
    }
}

/// HAS per-GNSS clock metadata record.
#[pyclass(module = "sidereon._sidereon", name = "HasClockSystem", eq, frozen)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PyHasClockSystem {
    pub(crate) inner: HasClockSystem,
}

#[pymethods]
impl PyHasClockSystem {
    #[new]
    #[pyo3(signature = (system, multiplier_index))]
    fn new(system: PyGnssSystem, multiplier_index: u8) -> Self {
        Self {
            inner: HasClockSystem {
                system: system.into(),
                multiplier_index,
            },
        }
    }

    #[getter]
    fn system(&self) -> PyGnssSystem {
        self.inner.system.into()
    }

    #[getter]
    fn multiplier_index(&self) -> u8 {
        self.inner.multiplier_index
    }

    fn __repr__(&self) -> String {
        format!(
            "HasClockSystem(system={:?}, multiplier_index={})",
            self.inner.system, self.inner.multiplier_index,
        )
    }
}

/// HAS clock correction for one satellite.
#[pyclass(module = "sidereon._sidereon", name = "HasClockCorrection", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyHasClockCorrection {
    pub(crate) inner: HasClockCorrection,
}

#[pymethods]
impl PyHasClockCorrection {
    #[new]
    #[pyo3(signature = (sat, nav_message, correction_m=None, do_not_use=false))]
    fn new(
        sat: &str,
        nav_message: u8,
        correction_m: Option<f64>,
        do_not_use: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: HasClockCorrection {
                sat: parse_satellite(sat)?,
                nav_message,
                correction_m,
                do_not_use,
            },
        })
    }

    #[getter]
    fn sat(&self) -> String {
        self.inner.sat.to_string()
    }

    #[getter]
    fn nav_message(&self) -> u8 {
        self.inner.nav_message
    }

    #[getter]
    fn correction_m(&self) -> Option<f64> {
        self.inner.correction_m
    }

    #[getter]
    fn do_not_use(&self) -> bool {
        self.inner.do_not_use
    }

    fn __repr__(&self) -> String {
        format!(
            "HasClockCorrection(sat={:?}, nav_message={}, correction_m={:?}, do_not_use={})",
            self.inner.sat.to_string(),
            self.inner.nav_message,
            self.inner.correction_m,
            self.inner.do_not_use,
        )
    }
}

/// HAS MT1 clock full-set or subset correction block.
#[pyclass(module = "sidereon._sidereon", name = "HasClockBlock", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyHasClockBlock {
    pub(crate) inner: HasClockBlock,
}

#[pymethods]
impl PyHasClockBlock {
    #[new]
    #[pyo3(signature = (validity_interval, systems, records))]
    fn new(
        validity_interval: u8,
        systems: Vec<PyHasClockSystem>,
        records: Vec<PyHasClockCorrection>,
    ) -> Self {
        Self {
            inner: HasClockBlock {
                validity_interval,
                systems: systems.into_iter().map(|s| s.inner).collect(),
                records: records.into_iter().map(|r| r.inner).collect(),
            },
        }
    }

    #[getter]
    fn validity_interval(&self) -> u8 {
        self.inner.validity_interval
    }

    #[getter]
    fn systems(&self) -> Vec<PyHasClockSystem> {
        self.inner
            .systems
            .iter()
            .copied()
            .map(|inner| PyHasClockSystem { inner })
            .collect()
    }

    #[getter]
    fn records(&self) -> Vec<PyHasClockCorrection> {
        self.inner
            .records
            .iter()
            .copied()
            .map(|inner| PyHasClockCorrection { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "HasClockBlock(validity_interval={}, systems={}, records={})",
            self.inner.validity_interval,
            self.inner.systems.len(),
            self.inner.records.len(),
        )
    }
}

/// HAS code bias for one satellite signal.
#[pyclass(module = "sidereon._sidereon", name = "HasCodeBias", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyHasCodeBias {
    pub(crate) inner: HasCodeBias,
}

#[pymethods]
impl PyHasCodeBias {
    #[new]
    #[pyo3(signature = (sat, signal_id, bias_m=None))]
    fn new(sat: &str, signal_id: u8, bias_m: Option<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: HasCodeBias {
                sat: parse_satellite(sat)?,
                signal_id,
                bias_m,
            },
        })
    }

    #[getter]
    fn sat(&self) -> String {
        self.inner.sat.to_string()
    }

    #[getter]
    fn signal_id(&self) -> u8 {
        self.inner.signal_id
    }

    #[getter]
    fn bias_m(&self) -> Option<f64> {
        self.inner.bias_m
    }

    fn __repr__(&self) -> String {
        format!(
            "HasCodeBias(sat={:?}, signal_id={}, bias_m={:?})",
            self.inner.sat.to_string(),
            self.inner.signal_id,
            self.inner.bias_m,
        )
    }
}

/// HAS MT1 code-bias block.
#[pyclass(module = "sidereon._sidereon", name = "HasCodeBiasBlock", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyHasCodeBiasBlock {
    pub(crate) inner: HasCodeBiasBlock,
}

#[pymethods]
impl PyHasCodeBiasBlock {
    #[new]
    #[pyo3(signature = (validity_interval, records))]
    fn new(validity_interval: u8, records: Vec<PyHasCodeBias>) -> Self {
        Self {
            inner: HasCodeBiasBlock {
                validity_interval,
                records: records.into_iter().map(|r| r.inner).collect(),
            },
        }
    }

    #[getter]
    fn validity_interval(&self) -> u8 {
        self.inner.validity_interval
    }

    #[getter]
    fn records(&self) -> Vec<PyHasCodeBias> {
        self.inner
            .records
            .iter()
            .copied()
            .map(|inner| PyHasCodeBias { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "HasCodeBiasBlock(validity_interval={}, records={})",
            self.inner.validity_interval,
            self.inner.records.len(),
        )
    }
}

/// Result of converting a HAS phase bias from cycles to metres.
#[pyclass(
    module = "sidereon._sidereon",
    name = "HasPhaseBiasConversion",
    eq,
    frozen
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyHasPhaseBiasConversion {
    inner: HasPhaseBiasConversion,
}

#[pymethods]
impl PyHasPhaseBiasConversion {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            HasPhaseBiasConversion::Available { .. } => "available",
            HasPhaseBiasConversion::TransmittedUnavailable => "transmitted_unavailable",
            HasPhaseBiasConversion::UnknownSignal => "unknown_signal",
            HasPhaseBiasConversion::InvalidInput => "invalid_input",
        }
    }

    #[getter]
    fn bias_m(&self) -> Option<f64> {
        match self.inner {
            HasPhaseBiasConversion::Available { bias_m, .. } => Some(bias_m),
            _ => None,
        }
    }

    #[getter]
    fn frequency_hz(&self) -> Option<f64> {
        match self.inner {
            HasPhaseBiasConversion::Available { frequency_hz, .. } => Some(frequency_hz),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            HasPhaseBiasConversion::Available {
                bias_m,
                frequency_hz,
            } => format!(
                "HasPhaseBiasConversion(kind='available', bias_m={bias_m}, frequency_hz={frequency_hz})"
            ),
            _ => format!("HasPhaseBiasConversion(kind={:?})", self.kind()),
        }
    }
}

/// HAS phase bias for one satellite signal.
#[pyclass(module = "sidereon._sidereon", name = "HasPhaseBias", eq, frozen)]
#[derive(Clone, Copy, PartialEq)]
pub struct PyHasPhaseBias {
    pub(crate) inner: HasPhaseBias,
}

#[pymethods]
impl PyHasPhaseBias {
    #[new]
    #[pyo3(signature = (sat, signal_id, bias_cycles=None, discontinuity_indicator=0))]
    fn new(
        sat: &str,
        signal_id: u8,
        bias_cycles: Option<f64>,
        discontinuity_indicator: u8,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: HasPhaseBias {
                sat: parse_satellite(sat)?,
                signal_id,
                bias_cycles,
                discontinuity_indicator,
            },
        })
    }

    #[getter]
    fn sat(&self) -> String {
        self.inner.sat.to_string()
    }

    #[getter]
    fn signal_id(&self) -> u8 {
        self.inner.signal_id
    }

    #[getter]
    fn bias_cycles(&self) -> Option<f64> {
        self.inner.bias_cycles
    }

    #[getter]
    fn discontinuity_indicator(&self) -> u8 {
        self.inner.discontinuity_indicator
    }

    /// Conversion status and derived metres/frequency for this phase bias.
    fn conversion(&self) -> PyHasPhaseBiasConversion {
        PyHasPhaseBiasConversion {
            inner: self.inner.conversion(),
        }
    }

    /// Derived phase bias in metres, or `None` when unavailable or unknown.
    fn bias_m(&self) -> Option<f64> {
        self.inner.bias_m()
    }

    fn __repr__(&self) -> String {
        format!(
            "HasPhaseBias(sat={:?}, signal_id={}, bias_cycles={:?}, discontinuity_indicator={})",
            self.inner.sat.to_string(),
            self.inner.signal_id,
            self.inner.bias_cycles,
            self.inner.discontinuity_indicator,
        )
    }
}

/// HAS MT1 phase-bias block.
#[pyclass(module = "sidereon._sidereon", name = "HasPhaseBiasBlock", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyHasPhaseBiasBlock {
    pub(crate) inner: HasPhaseBiasBlock,
}

#[pymethods]
impl PyHasPhaseBiasBlock {
    #[new]
    #[pyo3(signature = (validity_interval, records))]
    fn new(validity_interval: u8, records: Vec<PyHasPhaseBias>) -> Self {
        Self {
            inner: HasPhaseBiasBlock {
                validity_interval,
                records: records.into_iter().map(|r| r.inner).collect(),
            },
        }
    }

    #[getter]
    fn validity_interval(&self) -> u8 {
        self.inner.validity_interval
    }

    #[getter]
    fn records(&self) -> Vec<PyHasPhaseBias> {
        self.inner
            .records
            .iter()
            .copied()
            .map(|inner| PyHasPhaseBias { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "HasPhaseBiasBlock(validity_interval={}, records={})",
            self.inner.validity_interval,
            self.inner.records.len(),
        )
    }
}

/// Immutable validated HAS MT1 mask context produced by inline decoding.
#[pyclass(module = "sidereon._sidereon", name = "HasMt1Context", eq, frozen)]
#[derive(Clone, PartialEq, Eq)]
pub struct PyHasMt1Context {
    inner: HasMt1Context,
}

#[pymethods]
impl PyHasMt1Context {
    #[getter]
    fn mask_id(&self) -> u8 {
        self.inner.mask_id()
    }

    #[getter]
    fn iod_set_id(&self) -> u8 {
        self.inner.iod_set_id()
    }

    #[getter]
    fn mask(&self) -> PyHasMaskBlock {
        PyHasMaskBlock {
            inner: self.inner.mask().clone(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "HasMt1Context(mask_id={}, iod_set_id={})",
            self.inner.mask_id(),
            self.inner.iod_set_id(),
        )
    }
}

/// Decoded Galileo HAS MT1 payload.
#[pyclass(module = "sidereon._sidereon", name = "HasMt1Message", eq, frozen)]
#[derive(Clone, PartialEq)]
pub struct PyHasMt1Message {
    pub(crate) inner: HasMt1Message,
}

#[pymethods]
impl PyHasMt1Message {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        header,
        mask=None,
        orbit=None,
        clock_full_set=None,
        clock_subset=None,
        code_bias=None,
        phase_bias=None,
        padding_bits=None,
    ))]
    fn new(
        header: PyHasMt1Header,
        mask: Option<PyHasMaskBlock>,
        orbit: Option<PyHasOrbitBlock>,
        clock_full_set: Option<PyHasClockBlock>,
        clock_subset: Option<PyHasClockBlock>,
        code_bias: Option<PyHasCodeBiasBlock>,
        phase_bias: Option<PyHasPhaseBiasBlock>,
        padding_bits: Option<Vec<bool>>,
    ) -> Self {
        Self {
            inner: HasMt1Message {
                header: header.inner,
                mask: mask.map(|v| v.inner),
                orbit: orbit.map(|v| v.inner),
                clock_full_set: clock_full_set.map(|v| v.inner),
                clock_subset: clock_subset.map(|v| v.inner),
                code_bias: code_bias.map(|v| v.inner),
                phase_bias: phase_bias.map(|v| v.inner),
                padding_bits: padding_bits.unwrap_or_default(),
            },
        }
    }

    /// Decode a self-contained HAS MT1 payload carrying an inline mask.
    #[staticmethod]
    fn decode(body: &[u8]) -> PyResult<Self> {
        HasMt1Message::decode(body)
            .map(|inner| Self { inner })
            .map_err(to_has_err)
    }

    /// Decode an HAS MT1 payload with an optional prior mask context.
    #[staticmethod]
    #[pyo3(signature = (body, context=None))]
    fn decode_with_context(
        body: &[u8],
        context: Option<&PyHasMt1Context>,
    ) -> PyResult<(Self, Option<PyHasMt1Context>)> {
        HasMt1Message::decode_with_context(body, context.map(|ctx| &ctx.inner))
            .map(|(msg, ctx)| {
                (
                    Self { inner: msg },
                    ctx.map(|inner| PyHasMt1Context { inner }),
                )
            })
            .map_err(to_has_err)
    }

    /// Encode this HAS MT1 message to bytes.
    fn encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.encode().map_err(to_has_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Encode this HAS MT1 message using an optional prior mask context.
    #[pyo3(signature = (context=None))]
    fn encode_with_context<'py>(
        &self,
        py: Python<'py>,
        context: Option<&PyHasMt1Context>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .inner
            .encode_with_context(context.map(|ctx| &ctx.inner))
            .map_err(to_has_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[getter]
    fn header(&self) -> PyHasMt1Header {
        PyHasMt1Header {
            inner: self.inner.header,
        }
    }

    #[getter]
    fn mask(&self) -> Option<PyHasMaskBlock> {
        self.inner
            .mask
            .clone()
            .map(|inner| PyHasMaskBlock { inner })
    }

    #[getter]
    fn orbit(&self) -> Option<PyHasOrbitBlock> {
        self.inner
            .orbit
            .clone()
            .map(|inner| PyHasOrbitBlock { inner })
    }

    #[getter]
    fn clock_full_set(&self) -> Option<PyHasClockBlock> {
        self.inner
            .clock_full_set
            .clone()
            .map(|inner| PyHasClockBlock { inner })
    }

    #[getter]
    fn clock_subset(&self) -> Option<PyHasClockBlock> {
        self.inner
            .clock_subset
            .clone()
            .map(|inner| PyHasClockBlock { inner })
    }

    #[getter]
    fn code_bias(&self) -> Option<PyHasCodeBiasBlock> {
        self.inner
            .code_bias
            .clone()
            .map(|inner| PyHasCodeBiasBlock { inner })
    }

    #[getter]
    fn phase_bias(&self) -> Option<PyHasPhaseBiasBlock> {
        self.inner
            .phase_bias
            .clone()
            .map(|inner| PyHasPhaseBiasBlock { inner })
    }

    #[getter]
    fn padding_bits(&self) -> Vec<bool> {
        self.inner.padding_bits.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "HasMt1Message(toh_s={}, mask_id={}, iod_set_id={})",
            self.inner.header.toh_s, self.inner.header.mask_id, self.inner.header.iod_set_id,
        )
    }
}

/// Resolve an HAS MT1 time-of-hour to J2000 seconds using the GST reception epoch.
#[pyfunction]
#[pyo3(signature = (reception_gst, toh_s))]
fn has_mt1_reference_j2000_s(reception_gst: &PyGnssWeekTow, toh_s: u16) -> PyResult<f64> {
    core_has_mt1_reference_j2000_s(reception_gst.inner, toh_s).map_err(to_has_err)
}

/// HAS validity interval in seconds for a validity-interval index.
#[pyfunction]
#[pyo3(signature = (index))]
fn has_validity_interval_s(index: u8) -> Option<f64> {
    core_has_validity_interval_s(index)
}

/// Delta clock multiplier factor for a 2-bit HAS DCM index.
#[pyfunction]
#[pyo3(signature = (value))]
fn dcm_multiplier(value: u8) -> f64 {
    core_dcm_multiplier(value)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HAS_ORBIT_RADIAL_INVALID", HAS_ORBIT_RADIAL_INVALID)?;
    m.add(
        "HAS_ORBIT_ALONG_CROSS_INVALID",
        HAS_ORBIT_ALONG_CROSS_INVALID,
    )?;
    m.add("HAS_CLOCK_INVALID", HAS_CLOCK_INVALID)?;
    m.add("HAS_CLOCK_DO_NOT_USE", HAS_CLOCK_DO_NOT_USE)?;
    m.add("HAS_CODE_BIAS_INVALID", HAS_CODE_BIAS_INVALID)?;
    m.add("HAS_PHASE_BIAS_INVALID", HAS_PHASE_BIAS_INVALID)?;
    m.add_class::<PyHasMt1Header>()?;
    m.add_class::<PyHasGnssMask>()?;
    m.add_class::<PyHasMaskBlock>()?;
    m.add_class::<PyHasOrbitCorrection>()?;
    m.add_class::<PyHasOrbitBlock>()?;
    m.add_class::<PyHasClockSystem>()?;
    m.add_class::<PyHasClockCorrection>()?;
    m.add_class::<PyHasClockBlock>()?;
    m.add_class::<PyHasCodeBias>()?;
    m.add_class::<PyHasCodeBiasBlock>()?;
    m.add_class::<PyHasPhaseBiasConversion>()?;
    m.add_class::<PyHasPhaseBias>()?;
    m.add_class::<PyHasPhaseBiasBlock>()?;
    m.add_class::<PyHasMt1Context>()?;
    m.add_class::<PyHasMt1Message>()?;
    m.add_function(wrap_pyfunction!(has_mt1_reference_j2000_s, m)?)?;
    m.add_function(wrap_pyfunction!(has_validity_interval_s, m)?)?;
    m.add_function(wrap_pyfunction!(dcm_multiplier, m)?)?;
    Ok(())
}
