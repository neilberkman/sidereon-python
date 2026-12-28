"""Geometry, predictions and precise point epochs take every ephemeris source."""

import numpy as np
import pytest
import sidereon as s
from test_ephemeris_sources import (
    ZERO_STORES,
    Refusal,
    function_of,
    precise_sources,
    states_of,
)
from test_ppp import _epochs, _float_config, _load_fixture, _state
from test_ppp import _load_sp3 as _load_ppp_sp3
from test_solve_limits import config, nav, sp3

C_M_S = 299_792_458.0
OMEGA_RAD_S = 7.2921151467e-5
L1_HZ = 1_575_420_000.0


def station():
    return np.asarray(config().initial_guess[:3], dtype=float)


def time():
    return config().t_rx_j2000_s


def satellites():
    return ["G07", "G08", "G09", "G13", "G27", "G28", "G30"]


def media():
    return {
        "troposphere": s.ObservableTroposphereCorrection(),
        "ionosphere": s.ObservableIonosphereCorrection.klobuchar(
            [1.2e-8, 7.5e-9, -6e-8, 0.0], [9e4, 0.0, -2e5, 0.0]
        ),
    }


def requests():
    return [s.RangePredictionRequest(sat, station(), time()) for sat in satellites()]


def dop_values(dop):
    return [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop]


def batch_arguments():
    names = satellites()
    return names, np.tile(station(), (len(names), 1)), np.full(len(names), time())


# Every call gives floats that can be compared between sources.
CALLS = {
    "visible": lambda source, **k: [
        value
        for row in s.visible(source, station(), time(), 5.0, ["G"], **k)
        for value in (row.elevation_deg, row.azimuth_deg)
    ],
    "visibility_series": lambda source, **k: [
        point.n_visible
        for point in s.visibility_series(
            source, station(), time(), time() + 1800.0, 300, 5.0, ["G"], **k
        )
    ],
    "passes": lambda source, **k: [
        value
        for found in s.passes(
            source, station(), time(), time() + 3600.0, 300, 5.0, ["G"], **k
        )
        for value in (found.rise_step_index, found.peak_elevation_deg)
    ],
    "gnss_dop_at_epoch": lambda source, **k: dop_values(
        s.gnss_dop_at_epoch(source, station(), time(), systems=["G"], **k).dop
    ),
    "gnss_dop_series": lambda source, **k: (
        s.gnss_dop_series(
            source, station(), np.array([time()]), systems=["G"], **k
        ).pdop
    ),
    "gnss_dop_series_uniform": lambda source, **k: [
        point.geometry.dop.pdop
        for point in s.gnss_dop_series_uniform(
            source, station(), time(), time() + 600.0, 300, systems=["G"], **k
        )
    ],
}

PREDICTIONS = {
    "observe": lambda source: (
        s.observe(source, "G07", station(), time(), L1_HZ).sat_pos_ecef_m
    ),
    "observe_batch": lambda source: [
        p.geometric_range_m for p in s.observe_batch(source, *batch_arguments(), L1_HZ)
    ],
    "predict_batch": lambda source: [
        p.geometric_range_m for p in s.predict_batch(source, *batch_arguments(), L1_HZ)
    ],
    "predict_with_media": lambda source: [
        s.predict_with_media(source, "G07", station(), time(), L1_HZ, **media()).range_m
    ],
    "predict_batch_with_media": lambda source: [
        p.range_m
        for p in s.predict_batch_with_media(
            source, *batch_arguments(), L1_HZ, **media()
        )
    ],
    "predict_ranges": lambda source: [
        p.geometric_range_m for p in s.predict_ranges(source, requests())
    ],
    "predict_ranges_with_media": lambda source: [
        p.range_m
        for p in s.predict_ranges_with_media(
            source, requests(), carrier_hz=L1_HZ, **media()
        )
    ],
    "observable_states_at_j2000_s": lambda source: (
        s.observable_states_at_j2000_s(
            source, satellites(), np.full(len(satellites()), time())
        ).positions_ecef_m
    ),
    "observable_states_at_shared_j2000_s": lambda source: (
        s.observable_states_at_shared_j2000_s(
            source, satellites(), time()
        ).positions_ecef_m
    ),
    "ephemeris_sample": lambda source: [
        row.position_ecef_m
        for row in s.ephemeris_sample(source, ["G07"], time(), time() + 60.0, 30.0)
    ],
    "emission_media_batch_at_j2000_s": lambda source: (
        s.emission_media_batch_at_j2000_s(
            source,
            satellites(),
            np.full(len(satellites()), time()),
            station(),
            troposphere=True,
        ).troposphere_delays_m
    ),
    "transmit_time_satellite_state": lambda source: (
        s.transmit_time_satellite_state(
            source, "G07", station(), time()
        ).position_ecef_m
    ),
    "pseudorange_transmit_state": lambda source: (
        s.pseudorange_transmit_state(
            source, "G07", station(), time(), 2.2e7
        ).position_ecef_m
    ),
}


@pytest.mark.parametrize("name", [*CALLS, *PREDICTIONS])
def test_a_call_takes_every_source(name):
    geometry = name in CALLS

    def call(source, **stated):
        if not geometry:
            return np.asarray(PREDICTIONS[name](source))
        if isinstance(source, s.EphemerisFunctionSource):
            stated = {"satellites": [t for t in sp3().satellites if t[0] == "G"]}
        return np.asarray(CALLS[name](source, **stated))

    precise = call(sp3())
    assert precise.size and np.all(np.isfinite(precise))
    for kind, source in precise_sources().items():
        np.testing.assert_allclose(call(source), precise, atol=1e-4, err_msg=kind)
    np.testing.assert_array_equal(call(precise_sources()["selection"]), precise)

    broadcast = call(nav())
    assert broadcast.size and np.all(np.isfinite(broadcast))
    for kind, source in ZERO_STORES.items():
        np.testing.assert_allclose(call(source()), broadcast, atol=1e-6, err_msg=kind)

    with pytest.raises(TypeError, match="source must be Sp3, .* not int"):
        call(3)


@pytest.mark.parametrize("name", CALLS)
def test_satellites_may_be_stated(name):
    call = CALLS[name]
    stated = [t for t in sp3().satellites if t[0] == "G"]
    np.testing.assert_allclose(call(sp3(), satellites=stated), call(sp3()), rtol=1e-12)
    with pytest.raises(ValueError, match="^satellites must not be empty"):
        call(sp3(), satellites=[])
    with pytest.raises(ValueError, match="satellites is required"):
        call(function_of(sp3()))


@pytest.mark.parametrize("name", PREDICTIONS)
def test_an_exception_of_the_function_ends_the_call(name):
    calls = []

    def state(satellite, t_j2000_s, remainder_s):
        calls.append(satellite)
        raise Refusal(satellite)

    with pytest.raises(Refusal):
        PREDICTIONS[name](s.EphemerisFunctionSource(state))
    assert len(calls) == 1


def test_the_transmission_of_a_signal():
    predicted = s.observe(sp3(), "G07", station(), time(), L1_HZ)
    state = s.transmit_time_satellite_state(sp3(), "G07", station(), time())
    np.testing.assert_array_equal(state.position_ecef_m, predicted.sat_pos_ecef_m)
    np.testing.assert_array_equal(state.velocity_m_s, predicted.sat_velocity_m_s)
    np.testing.assert_array_equal(state.los_unit, predicted.los_unit)
    assert state.geometric_range_m == predicted.geometric_range_m
    assert state.transmit_time_j2000_s == predicted.transmit_time_j2000_s
    assert state.transmit_offset_us == predicted.transmit_offset_us
    assert state.clock_s == predicted.sat_clock_s
    np.testing.assert_allclose(
        s.sagnac_rotate_ecef_m(
            state.transmit_position_ecef_m, state.signal_flight_time_s
        ),
        state.position_ecef_m,
        atol=1e-6,
    )

    still = s.transmit_time_satellite_state(
        sp3(), "G07", station(), time(), sagnac=False
    )
    np.testing.assert_array_equal(still.position_ecef_m, still.transmit_position_ecef_m)
    at_reception = s.transmit_time_satellite_state(
        sp3(), "G07", station(), time(), light_time=False
    )
    assert at_reception.transmit_time_j2000_s == time()


def test_the_transmission_of_a_pseudorange():
    observed = {o.satellite_id: o.pseudorange_m for o in config().observations}
    pseudorange = observed["G07"]
    state = s.pseudorange_transmit_state(sp3(), "G07", station(), time(), pseudorange)
    assert state.transmit_time_j2000_s == pytest.approx(
        time() - pseudorange / C_M_S - state.clock_s, abs=1e-6
    )
    np.testing.assert_array_equal(state.position_ecef_m, state.transmit_position_ecef_m)
    assert state.geometric_range_m == pytest.approx(
        s.sagnac_range_m(state.position_ecef_m, station()), abs=1e-6
    )
    unrotated = s.pseudorange_transmit_state(
        sp3(), "G07", station(), time(), pseudorange, sagnac=False
    )
    assert unrotated.geometric_range_m == pytest.approx(
        np.linalg.norm(state.position_ecef_m - station()), abs=1e-6
    )
    with pytest.raises(ValueError, match="pseudorange_m"):
        s.pseudorange_transmit_state(sp3(), "G07", station(), time(), 0.0)
    without_clock = s.EphemerisFunctionSource(
        lambda *_: s.EphemerisFunctionState([2.6e7, 0.0, 0.0])
    )
    with pytest.raises(s.SolveError):
        s.pseudorange_transmit_state(
            without_clock, "G07", station(), time(), pseudorange
        )


def test_the_rotation_of_the_earth():
    satellite = np.array([1.5e7, -2.0e7, 9.0e6])
    receiver = station()
    flight = 0.075
    angle = OMEGA_RAD_S * flight
    turn = np.array(
        [
            [np.cos(angle), np.sin(angle), 0.0],
            [-np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(
        s.sagnac_rotate_ecef_m(satellite, flight), turn @ satellite, atol=1e-6
    )
    np.testing.assert_array_equal(
        s.sagnac_rotate_ecef_m(satellite, flight, earth_rotation_rate_rad_s=0.0),
        satellite,
    )
    cross = satellite[0] * receiver[1] - satellite[1] * receiver[0]
    plain = np.linalg.norm(satellite - receiver)
    assert s.sagnac_range_m(satellite, receiver) == pytest.approx(
        plain + OMEGA_RAD_S * cross / C_M_S, abs=1e-4
    )
    assert s.sagnac_range_m(
        satellite, receiver, speed_of_light_m_s=C_M_S / 2.0
    ) == pytest.approx(plain + 2 * OMEGA_RAD_S * cross / C_M_S, abs=1e-4)
    with pytest.raises(ValueError, match="position_ecef_m must be finite"):
        s.sagnac_rotate_ecef_m([np.nan, 0.0, 0.0], flight)
    with pytest.raises(ValueError, match="speed_of_light_m_s"):
        s.sagnac_range_m(satellite, receiver, speed_of_light_m_s=0.0)


def test_ranges_with_media_delays():
    plain = s.predict_ranges(sp3(), requests())
    both = s.predict_ranges_with_media(sp3(), requests(), carrier_hz=L1_HZ, **media())
    whole = s.predict_batch_with_media(sp3(), *batch_arguments(), L1_HZ, **media())
    for geometric, row, observed in zip(plain, both, whole, strict=True):
        assert row.prediction.geometric_range_m == geometric.geometric_range_m
        assert row.media == observed.media
        assert row.range_m == observed.range_m
        assert row.media.troposphere_m > 0.0 and row.media.ionosphere_m > 0.0
    nothing = s.predict_ranges_with_media(sp3(), requests())
    assert [row.range_m for row in nothing] == [row.geometric_range_m for row in plain]
    with pytest.raises(ValueError, match="carrier_hz is required"):
        s.predict_ranges_with_media(sp3(), requests(), ionosphere=media()["ionosphere"])
    with pytest.raises(ValueError, match="carrier_hz is not used"):
        s.predict_ranges_with_media(
            sp3(), requests(), troposphere=True, carrier_hz=L1_HZ
        )


def test_media_delays_of_a_stated_direction():
    seen = s.predict_with_media(sp3(), "G07", station(), time(), L1_HZ, **media())
    delays = s.observable_media_corrections(
        receiver(),
        np.radians(seen.prediction.elevation_deg),
        np.radians(seen.prediction.azimuth_deg),
        time(),
        L1_HZ,
        **media(),
    )
    assert delays.troposphere_m == pytest.approx(seen.media.troposphere_m, abs=1e-6)
    assert delays.ionosphere_m == pytest.approx(seen.media.ionosphere_m, abs=1e-6)
    assert delays.total_m == delays.troposphere_m + delays.ionosphere_m
    none = s.observable_media_corrections(receiver(), 0.5, 1.0, time(), L1_HZ)
    assert none.total_m == 0.0
    with pytest.raises(ValueError):
        s.observable_media_corrections(
            receiver(), np.nan, 1.0, time(), L1_HZ, troposphere=True
        )


def receiver():
    return s.itrf_to_geodetic(s.ItrfPositionM(*station()))


def test_the_assumed_carriers():
    system = s.GnssSystem
    assert {
        found: s.default_spp_carrier(getattr(system, found))
        for found in ("GPS", "QZSS", "GALILEO", "BEIDOU", "NAVIC", "GLONASS", "SBAS")
    } == {
        "GPS": s.CarrierBand.L1,
        "QZSS": s.CarrierBand.L1,
        "GALILEO": s.CarrierBand.E1,
        "BEIDOU": s.CarrierBand.B1I,
        "NAVIC": s.CarrierBand.L5,
        "GLONASS": None,
        "SBAS": None,
    }
    assert s.default_spp_frequency_hz(system.GPS) == L1_HZ
    assert s.default_spp_frequency_hz(system.BEIDOU) == 1_561_098_000.0
    assert s.default_spp_frequency_hz(system.GLONASS) is None


def ppp_sources():
    fixture = _load_fixture()
    product = _load_ppp_sp3(fixture)
    interpolant = s.PreciseEphemerisInterpolant.from_sp3(product)
    return fixture, product, (interpolant, function_of(product))


def test_a_precise_epoch_with_fault_exclusion_takes_every_source():
    fixture, product, others = ppp_sources()
    start = _state(fixture)
    epoch = _epochs(fixture)[0]
    state = s.PppFloatState(
        start.position_m, start.clocks_m[:1], start.ambiguities_m, start.ztd_m
    )
    options = _float_config(fixture), s.PppRaimConfig()
    plain = s.fde_float_epoch(product, epoch, state, *options)
    for source in others:
        for solve in (s.fde_float_epoch, s.solve_float_epoch_with_raim):
            found = solve(source, epoch, state, *options)
            assert found.excluded_sats == plain.excluded_sats
            np.testing.assert_allclose(
                found.solution.position, plain.solution.position, atol=1e-3
            )


def known_kinematic_state(start):
    state = s.PppKinematicState(
        start.position_m, start.clocks_m[0], ambiguities_m=start.ambiguities_m
    )
    return state, (100.0 * np.eye(state.dimension())).tolist()


def test_a_kinematic_arc_takes_every_source():
    fixture, product, others = ppp_sources()
    start = _state(fixture)
    state = s.PppKinematicState(start.position_m, start.clocks_m[0])
    settings = s.PppKinematicConfig(initial_state=state)
    epochs = _epochs(fixture)[:5]
    plain = [row.position_m for row in s.solve_kinematic_ppp(product, epochs, settings)]
    assert len(plain) == 5
    for source in others:
        found = s.solve_kinematic_ppp(source, epochs, settings)
        np.testing.assert_allclose([r.position_m for r in found], plain, atol=1e-3)
        corrected, covariance = known_kinematic_state(start)
        s.correct_kinematic_state(source, 0, epochs[0], corrected, covariance, settings)
        assert corrected.position_m != start.position_m


def test_an_exception_of_the_function_leaves_the_state_as_it_was():
    fixture, product, _ = ppp_sources()
    known = states_of(product)
    calls = []

    def state(satellite, t_j2000_s, remainder_s):
        calls.append(satellite)
        if len(set(calls)) > 5:
            raise Refusal(satellite)
        return known(satellite, t_j2000_s, remainder_s)

    start = _state(fixture)
    settings = s.PppKinematicConfig()
    kinematic, covariance = known_kinematic_state(start)
    with pytest.raises(Refusal):
        s.correct_kinematic_state(
            s.EphemerisFunctionSource(state),
            0,
            _epochs(fixture)[0],
            kinematic,
            covariance,
            settings,
        )
    assert kinematic == known_kinematic_state(start)[0]
