"""Results at the end of the range of binary64, and inputs outside the stated limits."""

import math

import numpy as np
import pytest
import sidereon as s


def test_dop_beyond_the_range_is_zero():
    def low(elevation):
        return [(q * math.pi / 2, elevation * (1 + q % 2)) for q in range(4)]

    assert 8e307 < s.dop_rtklib(low(2.0**-1023), 0.0).gdop < math.inf
    dop = s.dop_rtklib(low(2.0**-1024), 0.0)
    assert (dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop) == (0.0,) * 5
    with pytest.raises(s.DopError):
        s.try_dop_rtklib(low(2.0**-1024), 0.0)


def test_the_add_model_refuses_values_outside_its_limits():
    def model(ura=0.75, ure=0.5, bias=0.5, p_sat=1e-5):
        return s.SatelliteIsmModel.add_v3_0(
            s.GnssSystem.GPS, math.pi / 2, ura, ure, bias, p_sat
        )

    assert model(ura=1e30, ure=1e30, bias=1e30).effective_sigma_int_m == 1e30
    assert model(p_sat=0.0).p_sat == 0.0
    for values in (
        {"ura": 1.1e30},
        {"ure": 1.1e30},
        {"ura": -1.0},
        {"bias": 1.1e30},
        {"bias": -1.0},
        {"p_sat": 1e-101},
        {"p_sat": 1.0},
        {"p_sat": math.nan},
    ):
        with pytest.raises(ValueError) as caught:
            model(**values)
        assert caught.value.detail["kind"] == "invalid_ism"


def test_a_reliability_beyond_the_range_is_refused():
    largest = s.ReliabilityOptions(lambda0_override=1.7976931348623157e308)

    def report(sigma_m):
        rows = [s.RangeReliabilityRow(name, [1.0], sigma_m) for name in "ab"]
        return s.reliability_design(rows, largest)

    assert math.isfinite(report(1.0).per_observation[0].mdb_m)
    with pytest.raises(s.QualityError) as caught:
        report(1e154)
    assert caught.value.kind == "invalid_reliability_parameter"


def test_a_station_displacement_beyond_the_range_is_refused():
    amplitude, phase = np.zeros((3, 11)), np.zeros((3, 11))
    amplitude[2][0], phase[2][0] = 1.79e308, 24.0
    loading = s.OceanLoadingBlq(amplitude.tolist(), phase.tolist())

    def displacement(pole_tide):
        return s.station_displacement_ecef_m(
            np.array([6_378_137.0, 1.0, 1000.0]),
            *(2020, 1, 1, 12, 0, 0.0),
            solid_earth_tide=False,
            pole_tide=pole_tide,
            ocean_loading=loading,
            polar_motion_arcsec=(-1.79e308, 0.0),
        )

    assert np.all(np.isfinite(displacement(False).ecef_m))
    with pytest.raises(s.TideEvaluationError) as caught:
        displacement(True)
    assert caught.value.kind == "invalid_input"
    assert caught.value.details["field"] == "displacement"


def test_sun_fixed_axes_exist_beside_the_radial_direction():
    position = [3_427_801.6978253075, -25_034_173.14672099, -8_183_761.383396977]
    sun = [20_315_911_228.613575, -148_372_655_178.15408, -48_503_555_467.263214]
    dyb = s.dyb_axes(position, sun)
    axes = np.array([dyb.d, dyb.y, dyb.b])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-12)
    with pytest.raises(s.GnssAttitudeError):
        s.dyb_axes(position, [8192.0 * x for x in position])
