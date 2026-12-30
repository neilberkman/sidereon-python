"""Exact value, equality, and refusal tests for reference-model compatibility APIs."""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES, FIXTURES, hex_to_f64


@pytest.fixture(scope="module")
def goldens():
    path = Path(FIXTURES) / "core_goldens.json"
    return json.loads(path.read_text())["reference_models"]


def exact(actual, expected):
    if isinstance(expected, list):
        assert len(actual) == len(expected)
        for item, ref in zip(actual, expected, strict=True):
            exact(item, ref)
    elif isinstance(expected, str) and expected.startswith("0x"):
        assert "0x" + struct.pack(">d", float(actual)).hex() == expected
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("kind", "evaluate", "result_type", "fields"),
    [
        (
            "D",
            s.geodesic_direct_detailed,
            s.GeodesicDirectResult,
            (
                "lat2_deg",
                "lon2_deg",
                "azi2_deg",
                "s12_m",
                "a12_deg",
                "m12_m",
                "scale12",
                "scale21",
            ),
        ),
        (
            "I",
            s.geodesic_inverse_detailed,
            s.GeodesicInverseResult,
            ("s12_m", "azi1_deg", "azi2_deg", "a12_deg", "m12_m", "scale12", "scale21"),
        ),
    ],
)
def test_detailed_geodesics_match_geographiclib(kind, evaluate, result_type, fields):
    path = Path(CORE_FIXTURES) / "geodesic" / "geographiclib.bits"
    cases = [
        line.split()[1:]
        for line in path.read_text().splitlines()
        if line.startswith(kind + " ")
    ]
    assert cases
    for name, *bits in cases:
        result = evaluate(*(hex_to_f64(value) for value in bits[:4]))
        assert isinstance(result, result_type)
        actual = [struct.pack(">d", getattr(result, field)).hex() for field in fields]
        assert actual == bits[4:], name


def test_detailed_geodesic_rejects_invalid_latitude():
    with pytest.raises(s.GeodesicError):
        s.geodesic_direct_detailed(91, 0, 0, 0)


def test_split_utc_and_tai_match_erfa():
    fx = json.loads((Path(CORE_FIXTURES) / "erfa_utc.json").read_text())
    for evaluate, key in ((s.utc_to_tai_jd, "utctai"), (s.tai_to_utc_jd, "taiutc")):
        assert fx[key]
        for a, b, x, y in fx[key]:
            result = evaluate((hex_to_f64(a), hex_to_f64(b)))
            exact(result, ["0x" + x, "0x" + y])

    for _, _, _, fraction_hex, mjd_hex, offset_hex, _ in fx["dat"]:
        fraction = hex_to_f64(fraction_hex)
        if fraction in (0.0, 0.125, 0.25, 0.5, 0.75):
            jd = 2400000.5 + hex_to_f64(mjd_hex) + fraction
            exact(s.try_find_leap_seconds(jd), "0x" + offset_hex)


def test_split_utc_and_tai_reject_invalid_dates():
    for func, arg, reason in (
        (s.try_find_leap_seconds, 2400000.5, "out_of_range"),
        (s.utc_to_tai_jd, (2400000.5, 0), "out_of_range"),
        (s.tai_to_utc_jd, (2457753.5, math.inf), "non_finite"),
    ):
        with pytest.raises(s.CoverageError) as caught:
            func(arg)
        assert caught.value.detail["reason"] == reason


def test_rtcm_glonass_broadcast_record(goldens):
    fx = goldens["rtcm_glonass_record"]
    ephemeris = s.decode_rtcm_message(bytes(fx["body"])).glonass_ephemeris
    assert ephemeris is not None
    record = ephemeris.to_broadcast_record(fx["reception_gpst_j2000_s"])
    assert isinstance(record, s.GlonassRecord)
    for field, expected in fx["record"].items():
        exact(getattr(record, field), expected)
    with pytest.raises(s.RtcmConversionError) as caught:
        ephemeris.to_broadcast_record(math.nan)
    assert caught.value.kind == "time_not_representable"
    assert caught.value.details == {"field": "GLONASS reception time"}


@pytest.mark.parametrize("order", ["C", "F", "strided"])
def test_ppp_filter_update(goldens, order):
    fx = goldens["rtklib"]
    strided = order == "strided"
    if strided:
        order = "C"
    x = np.array([2.5, -0.0, -1.25])
    p = np.array([[4, 0.2, 0.125], [0.2, 1, 0.3], [0.125, 0.3, 2]], order=order)
    h = np.array([[1, -0.5], [0, 0], [-0.25, 1]], order=order)
    v = np.array([1.1, -2.3])
    r = np.array([[1, 0.15], [0.15, 0.75]], order=order)
    if strided:
        x = x[::-1].copy()[::-1]
        p = p[:, ::-1].copy()[:, ::-1]
        h = h[::-1].copy()[::-1]
    s.ppp_filter_update(x, p, h, v, r)
    exact(x, fx["ppp_state"])
    exact(p.ravel(order="F"), fx["ppp_covariance"])
    for design, noise, kind in (
        (h.T, r, "dimensions"),
        (h, r * math.inf, "non_finite_input"),
        (np.zeros_like(h), np.zeros_like(r), "singular_innovation"),
    ):
        with pytest.raises(s.PppFilterError) as caught:
            s.ppp_filter_update(x, p, design, v, noise)
        assert caught.value.detail["kind"] == kind
        exact(x, fx["ppp_state"])
        exact(p.ravel(order="F"), fx["ppp_covariance"])


def test_ppp_filter_dependent_innovations():
    # The two noiseless measurements require incompatible corrections.
    # Their covariance has determinant 9 * 289 - 51**2 = 0.
    x, p = np.ones(1), np.eye(1)
    h, v, r = np.array([[3.0, 17.0]]), np.ones(2), np.zeros((2, 2))
    before = x.tobytes(), p.tobytes()
    with pytest.raises(s.PppFilterError) as caught:
        s.ppp_filter_update(x, p, h, v, r)
    assert caught.value.detail["kind"] == "singular_innovation"
    assert (x.tobytes(), p.tobytes()) == before


def test_ppp_filter_negative_posterior_variance_preserves_prior():
    x, p = np.ones(1), np.eye(1)
    h, v = np.array([[3.0, 17.0]]), np.ones(2)
    r = np.diag([0.0, math.ulp(0.0)])
    before = x.tobytes(), p.tobytes()
    with pytest.raises(s.PppFilterError) as caught:
        s.ppp_filter_update(x, p, h, v, r)
    assert caught.value.detail["kind"] == "negative_posterior_variance"
    assert caught.value.detail["state_index"] == 0
    assert (x.tobytes(), p.tobytes()) == before


def test_ppp_filter_inactive_state_uses_noise_only():
    x, p = np.array([-0.0]), np.eye(1)
    h, v = np.full((1, 2), math.nan), np.full(2, math.nan)
    r = np.array([[9.0, 51.0], [51.0, 289.0]])
    before = x.tobytes(), p.tobytes()
    with pytest.raises(s.PppFilterError) as caught:
        s.ppp_filter_update(x, p, h, v, r)
    assert caught.value.detail["kind"] == "singular_innovation"
    assert (x.tobytes(), p.tobytes()) == before


def test_ppp_filter_inactive_state_preserves_prior_for_invertible_noise():
    x, p = np.array([-0.0]), np.eye(1)
    h, v = np.full((1, 2), math.nan), np.full(2, math.nan)
    r = np.array([[9.0, 51.0], [51.0, 289.0]])
    before = x.tobytes(), p.tobytes()
    for variance in (math.nextafter(289.0, math.inf), 289.0 + (2**31 - 1)):
        r[1, 1] = variance
        s.ppp_filter_update(x, p, h, v, r)
        assert (x.tobytes(), p.tobytes()) == before


def test_ppp_filter_non_finite_result_keeps_both_outputs():
    x = np.full(2, np.finfo(np.float64).max)
    p = np.eye(2)
    before = x.tobytes(), p.tobytes()
    with pytest.raises(s.PppFilterError) as caught:
        s.ppp_filter_update(x, p, np.ones((2, 1)), x[:1].copy(), np.eye(1))
    assert caught.value.detail["kind"] == "non_finite_result"
    assert (x.tobytes(), p.tobytes()) == before


def test_ppp_filter_buffer_errors_leave_prior_intact():
    x, p = np.array([2.0, 1.0]), np.eye(2)
    before = x.copy(), p.copy()
    storage = bytearray(p.tobytes())
    prior = bytes(storage)
    for state, covariance in (
        (np.broadcast_to(x, (2,)), p),
        (x, np.broadcast_to(p, (2, 2))),
        (p[0], p),
        (x, np.lib.stride_tricks.as_strided(p, (2, 2), (8, 8))),
        (np.frombuffer(storage, count=2), np.frombuffer(storage).reshape(2, 2)),
    ):
        with pytest.raises(s.PppFilterError) as caught:
            s.ppp_filter_update(state, covariance, np.eye(2), np.ones(2), np.eye(2))
        assert caught.value.detail["kind"] == "invalid_buffer"
        np.testing.assert_array_equal(x, before[0])
        np.testing.assert_array_equal(p, before[1])
        assert storage == prior

    # Input views read the state and covariance as they were before the update.
    expected_x, expected_p = x.copy(), p.copy()
    s.ppp_filter_update(expected_x, expected_p, np.eye(2), x.copy(), p.copy())
    s.ppp_filter_update(x, p, np.eye(2), x, p)
    np.testing.assert_array_equal(x.view(np.uint64), expected_x.view(np.uint64))
    np.testing.assert_array_equal(p.view(np.uint64), expected_p.view(np.uint64))


def test_ppp_filter_disjoint_columns():
    a = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
    x, p = a[:, 2], a[:, :2]
    prior = a.tobytes()
    with pytest.raises(s.PppFilterError) as caught:
        s.ppp_filter_update(x, p, np.zeros((2, 2)), np.ones(2), np.zeros((2, 2)))
    assert caught.value.detail["kind"] == "singular_innovation"
    assert a.tobytes() == prior
    expected_x, expected_p = x.copy(), p.copy()
    measurements = np.eye(2), np.ones(2), np.eye(2)
    s.ppp_filter_update(expected_x, expected_p, *measurements)
    s.ppp_filter_update(x, p, *measurements)
    assert x.tobytes() == expected_x.tobytes()
    assert p.tobytes() == expected_p.tobytes()


@pytest.mark.parametrize("index", [0, 1, 2], ids=["design", "innovation", "noise"])
def test_ppp_filter_packed_measurements(index):
    x, p = np.array([2.0, 3.0]), np.eye(2)
    expected_x, expected_p = x.copy(), p.copy()
    measurements = [np.array([[1.0, 0.5], [0.0, 1.0]]), np.ones(2), np.eye(2)]
    s.ppp_filter_update(expected_x, expected_p, *measurements)
    source = measurements[index]
    packed = np.frombuffer(b"x" + source.tobytes(), offset=1).reshape(source.shape)
    assert not packed.flags.aligned and not packed.flags.writeable
    measurements[index] = packed
    s.ppp_filter_update(x, p, *measurements)
    assert x.tobytes() == expected_x.tobytes()
    assert p.tobytes() == expected_p.tobytes()


@pytest.mark.parametrize("output", [0, 1], ids=["state", "covariance"])
@pytest.mark.parametrize("layout", ["packed", "unaligned"])
def test_ppp_filter_refuses_outputs_that_are_not_aligned(output, layout):
    outputs = [np.array([2.0, 3.0]), np.eye(2)]
    prior = outputs[output]
    if layout == "packed":
        table = np.zeros(prior.shape, [("value", "f8"), ("other", "i4")])
        view = table["value"]
    else:
        table = np.zeros(prior.nbytes + 1, np.uint8)
        view = np.frombuffer(memoryview(table)[1:]).reshape(prior.shape)
    view[...] = prior
    outputs[output] = view
    before = table.tobytes(), outputs[1 - output].tobytes()
    with pytest.raises(s.PppFilterError, match="aligned") as caught:
        s.ppp_filter_update(*outputs, np.eye(2), np.ones(2), np.eye(2))
    assert caught.value.detail["kind"] == "invalid_buffer"
    assert (table.tobytes(), outputs[1 - output].tobytes()) == before


def test_galileo_ionosphere_selection(goldens):
    fx = goldens["rtklib"]
    obs = s.load_rinex_obs(
        Path(FIXTURES) / "obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
    )
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    corrections = s.SppCorrections(ionosphere=True, troposphere=True)
    default = s.RinexSppOptions(obs, corrections=corrections)
    model = s.GalileoIonosphereModel.NEQUICK_G
    gps = s.GalileoIonosphereModel.GPS_KLOBUCHAR
    selected = default.with_galileo_ionosphere(model)
    assert default.galileo_ionosphere == s.GalileoIonosphereModel.BROADCAST
    assert selected.galileo_ionosphere == model
    assert fx["gps_klobuchar"] != fx["nequick_g"]
    for options, key in (
        (default.with_galileo_ionosphere(gps), "gps_klobuchar"),
        (default, "nequick_g"),
        (selected, "nequick_g"),
    ):
        result = s.solve_spp_from_rinex_obs(nav, obs, options)[0]
        exact(result.solution.position, fx[key])
        config = s.spp_inputs_from_rinex_obs(nav, obs, options)[0].inputs
        coefficients = config.galileo_nequick
        if key == "nequick_g":
            exact(
                [coefficients.ai0, coefficients.ai1, coefficients.ai2],
                fx["galileo_msm"]["coefficients"],
            )
        else:
            assert coefficients == gps
        models = dict(result.solution.ionosphere_models)
        assert models[s.GnssSystem.GALILEO].label == key
    precise = s.load_sp3(
        Path(FIXTURES) / "sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"
    )
    explicit = s.RinexSppOptions(obs, corrections=corrections, galileo_ionosphere=model)
    with pytest.raises(ValueError) as caught:
        s.spp_inputs_from_rinex_obs(precise, obs, explicit)
    assert caught.value.detail["kind"] == "missing_galileo_nequick_coefficients"
    assert caught.value.detail["epoch_index"] == 0


@pytest.mark.parametrize(
    "clock",
    [
        (-1, 0, 0),
        (0, 256, 0),
        (1 << 100, 0, 0),
        (0, 0, 10**400),
        (24, 0, 0),
        (23, 60, 0),
        (0, 0, -0.1),
        (23, 59, 60),
        (2, 59, 60),
        (0, 0, math.nan),
    ],
)
def test_observation_clock_bounds(clock):
    with pytest.raises(ValueError, match="civil observation epoch"):
        s.ObsEpochTime(2020, 6, 25, *clock)


@pytest.mark.parametrize("date", [(2020, -1, 25), (2020, 6, 256), (1 << 100, 6, 25)])
def test_observation_date_bounds(date):
    with pytest.raises(ValueError, match="civil observation epoch"):
        s.ObsEpochTime(*date)


def test_observation_leap_second():
    utc = s.ObsEpochTime(2016, 12, 31, 23, 59, 60.5)
    assert (utc.day, utc.hour, utc.minute, utc.second) == (31, 23, 59, 60.5)
    glo = s.ObsEpochTime(2017, 1, 1, 2, 59, 60.5)
    assert (glo.day, glo.hour, glo.minute, glo.second) == (1, 2, 59, 60.5)
    with pytest.raises(ValueError, match="civil observation epoch"):
        s.ObsEpochTime(2016, 12, 31, 23, 59, 61.0)


def _galileo_msm(station_id, satellite_id, number=1094, system="E"):
    return s.RtcmMsmMessage(
        number,
        system,
        "msm4",
        s.RtcmMsmHeader(station_id, 345600000, False, 0, 0, 0, 0, False, 0),
        [s.RtcmMsmSatellite(satellite_id, 80, 200)],
        [s.RtcmMsmSignal(satellite_id, 2, 100, 200, 5, False, 30)],
    )


def test_galileo_rtcm_epoch_inputs(goldens):
    expected = goldens["rtklib"]["galileo_msm"]
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    precise = s.load_sp3(
        Path(FIXTURES) / "sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"
    )
    message = _galileo_msm(1, 5)
    default = s.RinexSppOptions(
        signal_policy=s.SignalPolicy.default_for(3.05),
        corrections=s.SppCorrections(ionosphere=True),
    )
    selected = default.with_galileo_ionosphere(s.GalileoIonosphereModel.NEQUICK_G)
    label = s.ObsEpochTime(2020, 6, 25)

    def epoch(system, time):
        assert system == s.GnssSystem.GALILEO and time == 345600000
        return 646272000.0, label

    assemble = s.spp_inputs_from_rtcm_msm
    assert assemble(nav, [message], selected, lambda *_: None) == []
    config = assemble(nav, [message], default, epoch)[0].inputs
    exact(config.galileo_nequick.ai0, expected["coefficients"][0])
    without = assemble(precise, [message], default, epoch)[0].inputs
    assert without.galileo_nequick is None
    with pytest.raises(ValueError) as caught:
        assemble(precise, [message], selected, epoch)
    assert caught.value.detail["kind"] == "missing_galileo_nequick_coefficients"
    assert caught.value.detail["epoch_index"] == 0
    for rows in (
        assemble(nav, [message], selected, epoch),
        assemble(precise, [message], selected, epoch, broadcast_context=nav),
    ):
        (row,) = rows
        assert isinstance(row, s.RtcmSppEpochInputs)
        assert row.epoch_index == 0 and row.epoch == label
        config = row.inputs
        assert config.t_rx_j2000_s == epoch(s.GnssSystem.GALILEO, 345600000)[0]
        exact(config.day_of_year, expected["day_of_year"])
        coeffs = config.galileo_nequick
        exact([coeffs.ai0, coeffs.ai1, coeffs.ai2], expected["coefficients"])
        (obs,) = config.observations
        assert obs.satellite_id == "E05"
        exact(obs.pseudorange_m, expected["pseudorange_m"])

    def missing_time(*_):
        raise LookupError("epoch unavailable")

    with pytest.raises(LookupError, match="epoch unavailable"):
        assemble(nav, [message], selected, missing_time)
    with pytest.raises(ValueError, match="finite"):
        assemble(nav, [message], selected, lambda *_: (math.nan, label))
    with pytest.raises(ValueError, match="civil observation epoch"):
        assemble(
            nav,
            [message],
            selected,
            lambda *_: (646272000.0, s.ObsEpochTime(2020, 6, 25, 25, 1, 1)),
        )


def test_rtcm_msm_keeps_receivers_separate():
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    options = s.RinexSppOptions(signal_policy=s.SignalPolicy.default_for(3.05))
    messages = [_galileo_msm(1, 5), _galileo_msm(2, 6), _galileo_msm(1, 7)]
    calls = []

    def epoch(system, time):
        calls.append((system, time))
        return 646315200.0, s.ObsEpochTime(2020, 6, 25)

    rows = s.spp_inputs_from_rtcm_msm(nav, messages, options, epoch)
    assert [row.epoch_index for row in rows] == [0, 1]
    assert [[obs.satellite_id for obs in row.inputs.observations] for row in rows] == [
        ["E05", "E07"],
        ["E06"],
    ]
    assert calls == [(s.GnssSystem.GALILEO, 345600000)] * 2


@pytest.mark.parametrize(
    ("field", "stated", "of_options"),
    [
        ("qzss_clock", s.QzssClock.GPS, s.QzssClock.SEPARATE),
        (
            "troposphere_model",
            s.TroposphereModel.RTKLIB,
            s.TroposphereModel.SAASTAMOINEN_NIELL,
        ),
    ],
)
def test_assembled_inputs_keep_the_models_that_were_stated(field, stated, of_options):
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    obs = s.load_rinex_obs(
        Path(FIXTURES) / "obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
    )
    label = (646315200.0, s.ObsEpochTime(2020, 6, 25))

    # The clock matters only with a QZSS pseudorange, which the file does not have.
    message = _galileo_msm(1, 5)
    if field == "qzss_clock":
        message = _galileo_msm(1, 2, 1114, "J")
    policy = s.SignalPolicy.default_for(3.05)
    policy = policy.with_override(s.GnssSystem.QZSS, ["C1C"])

    def configs(**models):
        options = s.RinexSppOptions(obs, **models)
        # A copy with another model keeps what was stated.
        copy = options.with_galileo_ionosphere(s.GalileoIonosphereModel.NEQUICK_G)
        if field != "qzss_clock":
            yield s.spp_inputs_from_rinex_obs(nav, obs, options)[0].inputs
            yield s.spp_inputs_from_rinex_obs(nav, obs, copy)[0].inputs
        options = s.RinexSppOptions(signal_policy=policy, **models)
        copy = options.with_galileo_ionosphere(s.GalileoIonosphereModel.NEQUICK_G)
        for assembly in (options, copy):
            (row,) = s.spp_inputs_from_rtcm_msm(
                nav, [message], assembly, lambda *_: label
            )
            yield row.inputs

    def refused(config):
        options = s.StaticSolveOptions(**{field: of_options})
        try:
            s.solve_static(nav, [s.StaticEpoch(config)], options)
        except (ValueError, s.SolveError) as error:
            return f"epoch 0: the config states {field}" in str(error)
        return False

    expected = 2 if field == "qzss_clock" else 4
    stating = [refused(config) for config in configs(**{field: stated})]
    assert stating == [True] * expected
    assert [refused(config) for config in configs()] == [False] * expected


def test_rtcm_msm_uses_seconds_before_midnight():
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    options = s.RinexSppOptions(signal_policy=s.SignalPolicy.default_for(3.05))
    label = s.ObsEpochTime(2020, 6, 25, 23, 59, math.nextafter(60.0, 0.0))
    receive_seconds = math.nextafter(646401600.0, 0.0)
    (row,) = s.spp_inputs_from_rtcm_msm(
        nav, [_galileo_msm(1, 5)], options, lambda *_: (receive_seconds, label)
    )
    assert row.epoch == label
    assert row.inputs.t_rx_second_of_day_s == math.nextafter(86400.0, 0.0)


def test_rtcm_msm_validates_utc_receive_labels():
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    options = s.RinexSppOptions(signal_policy=s.SignalPolicy.default_for(3.05))
    messages = [_galileo_msm(1, 5)]

    def assemble(label):
        return s.spp_inputs_from_rtcm_msm(
            nav, messages, options, lambda *_: (1.0, label)
        )

    skipped = s.ObsEpochTime(1961, 7, 31, 23, 59, 59.97)
    with pytest.raises(ValueError) as caught:
        assemble(skipped)
    assert caught.value.detail["kind"] == "observation"
    assert caught.value.detail["cause"]["kind"] == "invalid_input"

    ordinary = s.ObsEpochTime(1961, 7, 31, 23, 59, 59.94)
    leap = s.ObsEpochTime(2016, 12, 31, 23, 59, 60.5)
    for label in (ordinary, leap):
        (row,) = assemble(label)
        assert row.epoch == label
        assert row.inputs.t_rx_j2000_s == 1.0
    assert row.inputs.t_rx_second_of_day_s == math.nextafter(86400.0, 0.0)
    assert row.inputs.day_of_year == math.nextafter(367.0, 0.0)


@pytest.mark.parametrize("masked_direction", [[], [(2.0, 0.05)]])
def test_checked_dop_single_azimuth(masked_direction):
    directions = [(1.0, el) for el in (0.1, 0.3, 0.5, 0.7)]
    with pytest.raises(s.DopError) as caught:
        s.try_dop_rtklib(masked_direction + directions, 0.1)
    assert caught.value.detail["kind"] == "singular"


def test_checked_dop_adjacent_azimuths():
    directions = [(1.0, el) for el in (0.1, 0.3, 0.5, 0.7)]
    # A single bit of azimuth separates the horizontal projections.
    directions[2] = (math.nextafter(1.0, 2.0), 0.5)
    checked = s.try_dop_rtklib(directions, 0.1)
    reference = s.dop_rtklib(directions, 0.1)
    for field in ("gdop", "pdop", "hdop", "vdop", "tdop"):
        assert getattr(checked, field).hex() == getattr(reference, field).hex()


DOP_REPEATED = [(0.0, 0.4), (0.0, 0.4), (1.0, 0.6), (2.0, 0.8)]


@pytest.mark.parametrize(
    ("rows", "mask"),
    [
        pytest.param([(az, 0.6) for az in range(4)], 0.0, id="equal-elevation"),
        pytest.param(DOP_REPEATED, 0.0, id="three-distinct"),
        pytest.param(DOP_REPEATED + [(3.0, 0.3)], 0.4, id="masked-fourth"),
    ],
)
def test_checked_dop_exact_rank(rows, mask):
    with pytest.raises(s.DopError) as caught:
        s.try_dop_rtklib(rows, mask)
    assert caught.value.detail["kind"] == "singular"


def test_checked_dop_ignores_rows_beyond_satellite_limit():
    rows = DOP_REPEATED * (s.RTKLIB_MAXSAT // 4) + [(3.0, 1.0)]
    with pytest.raises(s.DopError) as caught:
        s.try_dop_rtklib(rows, 0.4)
    assert caught.value.detail["kind"] == "singular"


def test_checked_dop_independent_fourth_direction():
    # An extra independent direction or one bit of separation suffices.
    for rows in (
        DOP_REPEATED + [(3.0, 1.0)],
        [(0.0, math.nextafter(0.4, 1.0)), *DOP_REPEATED[1:]],
    ):
        checked = s.try_dop_rtklib(rows, 0.4)
        reference = s.dop_rtklib(rows, 0.4)
        for field in ("gdop", "pdop", "hdop", "vdop", "tdop"):
            assert getattr(checked, field).hex() == getattr(reference, field).hex()


def test_checked_dop_parallel_chords():
    rows = [(0.0, 0.1), (0.0, 0.3), (0.1, 0.1), (0.1, 0.3)]
    with pytest.raises(s.DopError) as caught:
        s.try_dop_rtklib(rows, 0.0)
    assert caught.value.detail["kind"] == "singular"


def test_checked_dop_distinct_elevations_with_identical_sines():
    rows = [(0.0, math.nextafter(0.54, 1.0)), (1.0, 0.54), (2.0, 0.54), (3.0, 0.54)]
    checked = s.try_dop_rtklib(rows, 0.0)
    reference = s.dop_rtklib(rows, 0.0)
    for field in ("gdop", "pdop", "hdop", "vdop", "tdop"):
        value = getattr(checked, field)
        assert math.isfinite(value) and value > 0.0
        assert value.hex() == getattr(reference, field).hex()


def test_rtklib_epoch_sp3_dop_azel_and_ocean_tides(goldens):
    fx = goldens["rtklib"]

    # RtklibEpoch arithmetic, civil construction, equality, repr, and refusals.
    e0 = s.RtklibEpoch(646_272_000, 0.25)
    e1 = e0.checked_add_seconds(1.875)
    e_civil = s.RtklibEpoch.from_civil(2020, 6, 25, 0, 0, 12.5)
    assert e0 == s.RtklibEpoch(646_272_000, 0.25)
    assert e0 != e1
    assert "RtklibEpoch" in repr(e0)
    exact(list(e0.parts()), fx["epoch"]["e0_parts"])
    exact(list(e1.parts()), fx["epoch"]["e1_parts"])
    exact(list(e_civil.parts()), fx["epoch"]["e_civil_parts"])
    exact(e1.seconds_since(e0), fx["epoch"]["seconds_since"])

    with pytest.raises(ValueError):
        s.RtklibEpoch(0, -0.1)
    with pytest.raises(ValueError):
        s.RtklibEpoch(0, 1.0)
    with pytest.raises(ValueError):
        s.RtklibEpoch(0, float("nan"))
    with pytest.raises(ValueError):
        s.RtklibEpoch.from_civil(2020, 2, 30, 0, 0, 0.0)
    with pytest.raises(ValueError):
        e0.checked_add_seconds(float("inf"))

    # Sp3.position_rtklib and Sp3.transmit_state_rtklib.
    sp3 = s.load_sp3(Path(FIXTURES) / "sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3")
    sp3_epoch = s.RtklibEpoch.from_civil(2026, 4, 30, 11, 0, 0.25)
    pos_state = sp3.position_rtklib("G01", sp3_epoch)
    exact(pos_state.position_m.tolist(), fx["sp3"]["position_m"])
    exact(pos_state.velocity_m_s.tolist(), fx["sp3"]["velocity_m_s"])
    exact(pos_state.clock_s, fx["sp3"]["clock_s"])
    exact(pos_state.clock_rate_s_s, fx["sp3"]["clock_rate_s_s"])

    tx_epoch, tx_state = sp3.transmit_state_rtklib("G01", sp3_epoch, 21_500_000.0)
    exact(list(tx_epoch.parts()), fx["sp3"]["tx_epoch_parts"])
    exact(tx_state.position_m.tolist(), fx["sp3"]["tx_position_m"])
    exact(tx_state.clock_s, fx["sp3"]["tx_clock_s"])

    with pytest.raises(s.SolveError) as caught:
        sp3.position_rtklib("G99", sp3_epoch)
    assert caught.value.detail == {
        "family": "CoreError",
        "kind": "unknown_satellite",
        "message": "unknown satellite: G99",
        "satellite_id": "G99",
    }
    with pytest.raises(s.SolveError) as caught:
        sp3.transmit_state_rtklib("G01", sp3_epoch, -1.0)
    assert caught.value.detail == {
        "family": "CoreError",
        "kind": "invalid_input",
        "message": "invalid input: pseudorange must be finite and positive",
        "input_message": "pseudorange must be finite and positive",
    }
    with pytest.raises(s.SolveError) as caught:
        sp3.position_rtklib("G01", s.RtklibEpoch.from_civil(2020, 1, 1, 0, 0, 0.0))
    assert caught.value.detail == {
        "family": "CoreError",
        "kind": "epoch_out_of_range",
        "message": "epoch out of range",
    }

    # azimuth_elevation_rtklib and dop_rtklib.
    receiver = [3_546_000.0, 527_000.0, 5_231_000.0]
    sat_positions = [
        [20_200_000.0, 13_000_000.0, 21_500_000.0],
        [-21_300_000.0, 14_500_000.0, 20_700_000.0],
        [15_200_000.0, -22_000_000.0, 19_500_000.0],
        [-18_200_000.0, -16_000_000.0, 21_000_000.0],
        [22_000_000.0, -12_000_000.0, 20_200_000.0],
        [-12_000_000.0, 23_000_000.0, 18_000_000.0],
    ]
    azels = [s.azimuth_elevation_rtklib(receiver, sat) for sat in sat_positions]
    exact([list(pair) for pair in azels], fx["azel"])
    exact(
        [list(s.try_azimuth_elevation_rtklib(receiver, sat)) for sat in sat_positions],
        fx["azel"],
    )

    dop_0 = s.dop_rtklib(azels, 0.0)
    exact([dop_0.gdop, dop_0.pdop, dop_0.hdop, dop_0.vdop, dop_0.tdop], fx["dop_0"])
    dop_10 = s.dop_rtklib(np.asarray(azels, dtype=np.float64), math.radians(10.0))
    exact(
        [dop_10.gdop, dop_10.pdop, dop_10.hdop, dop_10.vdop, dop_10.tdop], fx["dop_10"]
    )
    checked = s.try_dop_rtklib(azels, 0.0)
    exact(
        [checked.gdop, checked.pdop, checked.hdop, checked.vdop, checked.tdop],
        fx["dop_0"],
    )
    assert checked.system_tdops == []
    for rows, mask, kind in (
        (azels[:3], 0.0, "too_few_satellites"),
        (azels, math.nan, "invalid_input"),
        ([(0.0, 0.5)] * 4, 0.0, "singular"),
    ):
        with pytest.raises(s.DopError) as caught:
            s.try_dop_rtklib(rows, mask)
        assert caught.value.detail["kind"] == kind
    dop_empty = s.dop_rtklib(azels[:3], 0.0)
    assert [
        dop_empty.gdop,
        dop_empty.pdop,
        dop_empty.hdop,
        dop_empty.vdop,
        dop_empty.tdop,
    ] == [0.0] * 5

    amplitudes = [
        [
            0.00462,
            0.00171,
            0.00105,
            0.00046,
            0.00208,
            0.00109,
            0.00068,
            0.00029,
            0.00051,
            0.00028,
            0.00026,
        ],
        [
            0.00148,
            0.00046,
            0.00033,
            0.00013,
            0.00055,
            0.00044,
            0.00018,
            0.00011,
            0.00017,
            0.00009,
            0.00008,
        ],
        [
            0.00112,
            0.00039,
            0.00024,
            0.00011,
            0.00035,
            0.00022,
            0.00011,
            0.00006,
            0.00010,
            0.00005,
            0.00004,
        ],
    ]
    phases = [
        [-63.7, -33.2, -85.2, -31.1, -67.3, -152.9, -69.5, 160.2, 6.0, 3.1, 1.5],
        [57.1, 86.2, 34.0, 88.5, 92.3, 12.1, 89.4, -27.5, -173.4, -176.2, -178.1],
        [64.2, 95.3, 41.6, 97.2, 54.8, -45.2, 51.3, -98.1, 15.2, 9.8, 4.1],
    ]
    args = np.asarray(receiver), 2024, 6, 15, 12.5, amplitudes, phases
    exact(s.ocean_tide_loading_arg2(*args), fx["arg2_m"])
    with pytest.raises(s.TideEvaluationError) as caught:
        s.ocean_tide_loading_rtklib(receiver, 1969, 6, 15, 12.5, amplitudes, phases)
    assert caught.value.kind == "invalid_input"
    assert caught.value.details == {"field": "year", "reason": "OutOfRange"}
    with pytest.raises(s.TideEvaluationError) as caught:
        s.ocean_tide_loading_rtklib(
            [float("nan"), 0.0, 0.0], 2024, 6, 15, 12.5, amplitudes, phases
        )
    assert caught.value.kind == "invalid_input"
    assert caught.value.details == {"field": "station position", "reason": "NonFinite"}


@pytest.mark.parametrize("step", [1, -1])
def test_arg2_packed_station(step):
    station = np.zeros(3, dtype=[("xyz", "f8"), ("tag", "u1")])["xyz"][::step]
    station[:] = [4_500_000.0, 0.0, 4_500_000.0]
    args = (2024, 6, 15, 12.5, [[0.001] * 11] * 3, [[0.0] * 11] * 3)
    expected = s.ocean_tide_loading_arg2(station.copy(), *args)
    assert s.ocean_tide_loading_arg2(station, *args).tobytes() == expected.tobytes()


def test_arg2_finite_radius_with_overflowing_square():
    args = (2024, 6, 15, 12.5, [[0.001] * 11] * 3, [[0.0] * 11] * 3)
    expected = s.ocean_tide_loading_arg2([6_378_137.0, 0.0, 0.0], *args)
    assert s.ocean_tide_loading_arg2([1.4e154, 0.0, 0.0], *args).tobytes() == (
        expected.tobytes()
    )


@pytest.mark.parametrize(
    ("receiver", "satellite", "field", "reason"),
    [
        (
            [6_378_137.0, 0.0, 0.0],
            [6_378_137.0, 0.0, 0.0],
            "satellite",
            "coincident with receiver",
        ),
        ([float("nan"), 0.0, 0.0], [20_000_000.0, 0.0, 0.0], "receiver", "not finite"),
        ([6_378_137.0, 0.0, 0.0], [float("inf"), 0.0, 0.0], "satellite", "not finite"),
    ],
)
def test_try_azimuth_elevation_rtklib_refuses_undefined_angles(
    receiver, satellite, field, reason
):
    assert all(
        math.isnan(angle) for angle in s.azimuth_elevation_rtklib(receiver, satellite)
    )
    with pytest.raises(s.SolveError) as caught:
        s.try_azimuth_elevation_rtklib(receiver, satellite)
    assert caught.value.detail == {
        "kind": "invalid_input",
        "field": field,
        "reason": reason,
    }


def test_rtklib_spp_and_refusals(goldens):
    fx = goldens["rtklib"]["spp"]
    nav = s.load_rinex_nav(Path(FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx")
    observations = [
        s.SppObservation(sat, hex_to_f64(pr)) for sat, pr in fx["observations"]
    ]
    rx_epoch = s.RtklibEpoch(
        fx["rx_epoch_parts"][0], hex_to_f64(fx["rx_epoch_parts"][1])
    )
    config = s.SppConfig(
        observations=observations,
        t_rx_j2000_s=0.0,
        t_rx_second_of_day_s=0.0,
        day_of_year=0.0,
        initial_guess=[3_546_000.0, 527_000.0, 5_231_000.0, 0.0],
        corrections=s.SppCorrections(ionosphere=True, troposphere=True),
    )

    defaults = s.RtklibSppOptions.default()
    implicit = s.RtklibSppOptions()
    assert implicit.elevation_mask_rad == defaults.elevation_mask_rad
    assert implicit.fault_exclusion == defaults.fault_exclusion
    assert defaults.fault_exclusion == s.RtklibFaultExclusion.OFF
    assert defaults.elevation_mask_rad == pytest.approx(
        math.radians(10.0), rel=0, abs=1e-16
    )
    assert (
        len(
            {
                s.RtklibFaultExclusion.OFF,
                s.RtklibFaultExclusion.ON_FAILURE,
                s.RtklibFaultExclusion.ALWAYS,
            }
        )
        == 3
    )
    assert "RtklibSppOptions" in repr(defaults)

    sol = s.solve_rtklib(nav, config, rx_epoch)
    nom = fx["nominal"]
    exact(sol.position_m.tolist(), nom["position_m"])
    exact(sol.gps_clock_s, nom["gps_clock_s"])
    exact(sol.inter_system_clock_s, nom["inter_system_clock_s"])
    assert sol.iterations == nom["iterations"]
    exact(sol.chi_square, nom["chi_square"])
    assert sol.used_satellites == nom["used_satellites"]
    exact(sol.residuals_m, nom["residuals_m"])
    exact(sol.variances_m2, nom["variances_m2"])
    assert sol.excluded == nom["excluded"]
    exact(
        [sol.dop.gdop, sol.dop.pdop, sol.dop.hdop, sol.dop.vdop, sol.dop.tdop],
        nom["dop"],
    )
    assert "RtklibSppSolution" in repr(sol)

    # Fault exclusion with injected 500 m outlier.
    faulted_obs = [
        s.SppObservation(
            observations[0].satellite_id, observations[0].pseudorange_m + 500.0
        ),
        *observations[1:],
    ]
    faulted_cfg = s.SppConfig(
        observations=faulted_obs,
        t_rx_j2000_s=0.0,
        t_rx_second_of_day_s=0.0,
        day_of_year=0.0,
        initial_guess=[3_546_000.0, 527_000.0, 5_231_000.0, 0.0],
        corrections=s.SppCorrections(ionosphere=True, troposphere=True),
    )
    excl_opts = s.RtklibSppOptions(fault_exclusion=s.RtklibFaultExclusion.ALWAYS)
    excl_sol = s.solve_rtklib(nav, faulted_cfg, rx_epoch, excl_opts)
    ex = fx["excluded_always"]
    exact(excl_sol.position_m.tolist(), ex["position_m"])
    assert excl_sol.excluded == ex["excluded"]
    assert excl_sol.excluded is not None

    # Refusal paths.
    iono_free_cfg = s.SppConfig(
        observations=observations,
        t_rx_j2000_s=0.0,
        t_rx_second_of_day_s=0.0,
        day_of_year=0.0,
        initial_guess=[3_546_000.0, 527_000.0, 5_231_000.0, 0.0],
        corrections=s.SppCorrections(ionosphere=False),
        pseudorange_code=s.PseudorangeCode.IONOSPHERE_FREE,
    )
    with pytest.raises(s.RtklibSppError) as caught:
        s.solve_rtklib(nav, iono_free_cfg, rx_epoch)
    assert caught.value.detail == {"kind": "invalid_input"}

    with pytest.raises(s.RtklibSppError) as caught:
        s.solve_rtklib(
            nav, config, rx_epoch, s.RtklibSppOptions(elevation_mask_rad=float("nan"))
        )
    assert caught.value.detail == {"kind": "invalid_input"}

    few_cfg = s.SppConfig(
        observations=observations[:2],
        t_rx_j2000_s=0.0,
        t_rx_second_of_day_s=0.0,
        day_of_year=0.0,
        initial_guess=[3_546_000.0, 527_000.0, 5_231_000.0, 0.0],
    )
    with pytest.raises(s.RtklibSppError) as caught:
        s.solve_rtklib(nav, few_cfg, rx_epoch)
    assert caught.value.detail == {"kind": "singular"}

    obs_by_sat = {obs.satellite_id: obs for obs in observations}
    poor_gdop_cfg = s.SppConfig(
        observations=[obs_by_sat[sat] for sat in ("G02", "G05", "G09", "G30")],
        t_rx_j2000_s=0.0,
        t_rx_second_of_day_s=0.0,
        day_of_year=0.0,
        initial_guess=[3_546_000.0, 527_000.0, 5_231_000.0, 0.0],
        corrections=s.SppCorrections(ionosphere=True, troposphere=True),
    )
    with pytest.raises(s.RtklibSppError) as caught:
        s.solve_rtklib(
            nav,
            poor_gdop_cfg,
            rx_epoch,
            s.RtklibSppOptions(elevation_mask_rad=0.0),
        )
    assert caught.value.detail == {"kind": "gdop"}

    divergent_obs = [
        s.SppObservation(
            obs.satellite_id,
            obs.pseudorange_m + (2.0e6 if idx % 2 == 0 else -2.0e6),
        )
        for idx, obs in enumerate(observations)
    ]
    divergent_cfg = s.SppConfig(
        observations=divergent_obs,
        t_rx_j2000_s=0.0,
        t_rx_second_of_day_s=0.0,
        day_of_year=0.0,
        initial_guess=[3_546_000.0, 527_000.0, 5_231_000.0, 0.0],
        corrections=s.SppCorrections(ionosphere=False, troposphere=False),
    )
    with pytest.raises(s.RtklibSppError) as caught:
        s.solve_rtklib(
            nav,
            divergent_cfg,
            rx_epoch,
            s.RtklibSppOptions(elevation_mask_rad=-math.pi),
        )
    assert caught.value.detail == {"kind": "iteration_limit"}


def test_araim_algorithms_and_detailed_statuses(goldens):
    fx = goldens["araim"]
    assert s.AraimAlgorithm.default() == s.AraimAlgorithm.CONSERVATIVE
    assert s.AraimAlgorithm.CONSERVATIVE != s.AraimAlgorithm.ADD_FIRST_PASS
    assert len({s.AraimAlgorithm.CONSERVATIVE, s.AraimAlgorithm.ADD_FIRST_PASS}) == 2
    assert (
        len(
            {
                s.FaultModeStatus.MONITORED,
                s.FaultModeStatus.UNMONITORABLE,
                s.FaultModeStatus.REMOVED_IN_ALLOCATION,
            }
        )
        == 3
    )

    def unit(x, y, z):
        n = math.sqrt(x * x + y * y + z * z)
        return [x / n, y / n, z / n]

    receiver = s.Wgs84Geodetic(0.85, 0.15, 100.0)
    rows = [
        s.AraimRow("G01", unit(0.6, 0.3, 0.7), 0.7),
        s.AraimRow("G02", unit(-0.5, 0.5, 0.7), 0.65),
        s.AraimRow("G03", unit(0.2, -0.7, 0.68), 0.6),
        s.AraimRow("G04", unit(-0.6, -0.4, 0.68), 0.55),
        s.AraimRow("G05", unit(0.1, 0.1, 0.99), 1.2),
        s.AraimRow("E01", unit(0.7, -0.2, 0.68), 0.72),
        s.AraimRow("E02", unit(-0.3, 0.7, 0.65), 0.62),
        s.AraimRow("E03", unit(-0.7, -0.1, 0.7), 0.68),
        s.AraimRow("E04", unit(0.2, 0.65, 0.73), 0.75),
        s.AraimRow("E05", unit(-0.1, -0.7, 0.7), 0.66),
    ]
    geometry = s.AraimGeometry(rows, receiver, [s.GnssSystem.GPS, s.GnssSystem.GALILEO])
    sat_model = s.SatelliteIsmModel(1.0, 0.5, 0.75, 1.0e-5, 1.0, 0.5)
    ism = s.Ism(
        [
            s.ConstellationIsm(s.GnssSystem.GPS, 1.0e-4, sat_model),
            s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
        ],
        [],
    )
    allocation = s.IntegrityAllocation(
        1.0e-7, 9.8e-8, 2.0e-9, 3.9e-6, 9.0e-8, 8.0e-8, 2, 1.0e-5
    )
    capped_allocation = s.IntegrityAllocation(
        1.0e-7, 9.8e-8, 2.0e-9, 3.9e-6, 9.0e-8, 8.0e-8, 0, 1.0e-5
    )
    status_map = {
        "monitored": s.FaultModeStatus.MONITORED,
        "unmonitorable": s.FaultModeStatus.UNMONITORABLE,
        "removed_in_allocation": s.FaultModeStatus.REMOVED_IN_ALLOCATION,
    }
    assert s.AraimAlgorithm.default() == s.AraimAlgorithm.CONSERVATIVE
    assert len(fx["capped_default"]["mode_statuses"]) == 1
    assert len(fx["maast_automatic"]["mode_statuses"]) > 1
    for key, alg, alloc in [
        ("conservative", s.AraimAlgorithm.CONSERVATIVE, allocation),
        ("capped_default", s.AraimAlgorithm.CONSERVATIVE, capped_allocation),
        ("maast_automatic", s.AraimAlgorithm.MAAST_AUTOMATIC, capped_allocation),
        ("add_first_pass", s.AraimAlgorithm.ADD_FIRST_PASS, allocation),
    ]:
        expected = fx[key]
        res = s.araim_with_algorithm(geometry, ism, alloc, alg)
        if alg == s.AraimAlgorithm.CONSERVATIVE:
            assert s.araim(geometry, ism, alloc) == res
        detailed = s.araim_detailed(geometry, ism, alloc, alg)
        assert detailed.result == res
        with pytest.raises(TypeError):
            hash(res)
        assert detailed == s.araim_detailed(geometry, ism, alloc, alg)
        assert "AraimDetailedResult" in repr(detailed)
        exact(res.hpl_m, expected["hpl_m"])
        exact(res.vpl_m, expected["vpl_m"])
        exact(res.emt_m, expected["emt_m"])
        exact(res.p_unmonitored, expected["p_unmonitored"])
        assert res.available is expected["available"]
        assert detailed.mode_statuses == [
            status_map[label] for label in expected["mode_statuses"]
        ]

    # Verify UNMONITORABLE status on a 5-satellite dual-fault allocation.
    small_geom = s.AraimGeometry(rows[:5], receiver, [s.GnssSystem.GPS])
    small_ism = s.Ism([s.ConstellationIsm(s.GnssSystem.GPS, 1.0e-4, sat_model)], [])
    small_alloc = s.IntegrityAllocation(
        1.0e-4, 9.0e-5, 1.0e-5, 3.9e-6, 9.0e-8, 1.0e-12, 2, 1.0e-5
    )
    small_detailed = s.araim_detailed(
        small_geom, small_ism, small_alloc, s.AraimAlgorithm.CONSERVATIVE
    )
    assert small_detailed.mode_statuses == [
        status_map[label] for label in fx["small_statuses"]
    ]
    assert s.FaultModeStatus.UNMONITORABLE in small_detailed.mode_statuses

    # Refusal path.
    with pytest.raises(ValueError) as caught:
        s.araim_with_algorithm(
            s.AraimGeometry(rows[:2], receiver, [s.GnssSystem.GPS]),
            small_ism,
            small_alloc,
            s.AraimAlgorithm.ADD_FIRST_PASS,
        )
    assert caught.value.detail["kind"] == "insufficient_geometry"

    # The order of the satellites changes no bit.
    rev_geom = s.AraimGeometry(
        list(reversed(rows)), receiver, [s.GnssSystem.GPS, s.GnssSystem.GALILEO]
    )
    for alg in (s.AraimAlgorithm.CONSERVATIVE, s.AraimAlgorithm.ADD_FIRST_PASS):
        fwd_res = s.araim_with_algorithm(geometry, ism, allocation, alg)
        rev_res = s.araim_with_algorithm(rev_geom, ism, allocation, alg)
        assert rev_res.available == fwd_res.available
        assert len(rev_res.fault_modes) == len(fwd_res.fault_modes)
        for name in (
            "hpl_m",
            "vpl_m",
            "sigma_acc_h_m",
            "sigma_acc_v_m",
            "emt_m",
            "p_unmonitored",
        ):
            assert getattr(rev_res, name) == getattr(fwd_res, name), name

    # Newly enforced ISM limits: range error, sigma ratio, bias, fault probability.
    invalid_ism_cases = [
        # sigma below 1e-30 m
        s.Ism(
            [
                s.ConstellationIsm(
                    s.GnssSystem.GPS,
                    1.0e-4,
                    s.SatelliteIsmModel(
                        1.0e-31, 1.0e-31, 0.0, 1.0e-5, 1.0e-31, 1.0e-31
                    ),
                ),
                s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
            ],
            [],
        ),
        # sigma above 1e30 m
        s.Ism(
            [
                s.ConstellationIsm(
                    s.GnssSystem.GPS,
                    1.0e-4,
                    s.SatelliteIsmModel(1.0e31, 1.0, 0.0, 1.0e-5, 1.0e31, 1.0),
                ),
                s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
            ],
            [],
        ),
        # geometry sigma ratio above 1e15
        s.Ism(
            [
                s.ConstellationIsm(s.GnssSystem.GPS, 1.0e-4, sat_model),
                s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
            ],
            [s.SatelliteIsm("G01", 1.0e16, 0.5, 0.0, 1.0e-5, 1.0e16, 0.5)],
        ),
        # nominal bias above 1e30 m
        s.Ism(
            [
                s.ConstellationIsm(
                    s.GnssSystem.GPS,
                    1.0e-4,
                    s.SatelliteIsmModel(1.0, 0.5, 1.0e31, 1.0e-5, 1.0, 0.5),
                ),
                s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
            ],
            [],
        ),
        # nonzero fault probability below 1e-100
        s.Ism(
            [
                s.ConstellationIsm(
                    s.GnssSystem.GPS,
                    1.0e-120,
                    sat_model,
                ),
                s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
            ],
            [],
        ),
    ]
    for bad_ism in invalid_ism_cases:
        with pytest.raises(ValueError) as ism_err:
            s.araim(geometry, bad_ism, allocation)
        assert ism_err.value.detail == {"family": "AraimError", "kind": "invalid_ism"}
        with pytest.raises(ValueError) as alg_err:
            s.araim_with_algorithm(
                geometry, bad_ism, allocation, s.AraimAlgorithm.MAAST_AUTOMATIC
            )
        assert alg_err.value.detail == {"family": "AraimError", "kind": "invalid_ism"}
        with pytest.raises(ValueError) as det_err:
            s.araim_detailed(
                geometry, bad_ism, allocation, s.AraimAlgorithm.ADD_FIRST_PASS
            )
        assert det_err.value.detail == {"family": "AraimError", "kind": "invalid_ism"}

    # reliability_araim enforces per-row effective sigmas in [1e-30, 1e30] m
    # with sigma_acc_m <= sigma_int_m, plus ReliabilityOptions; it does not
    # validate sigma ratios, biases, or fault probabilities.
    acc_above_int_ism = s.Ism(
        [
            s.ConstellationIsm(
                s.GnssSystem.GPS,
                1.0e-4,
                s.SatelliteIsmModel(1.0, 2.0, 0.0, 1.0e-5, 1.0, 2.0),
            ),
            s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
        ],
        [],
    )
    for bad_rel_ism in (invalid_ism_cases[0], invalid_ism_cases[1], acc_above_int_ism):
        with pytest.raises(ValueError) as rel_err:
            s.reliability_araim(geometry, bad_rel_ism)
        assert rel_err.value.detail == {"family": "AraimError", "kind": "invalid_ism"}

    for bad_rel_opts in (
        s.ReliabilityOptions(alpha=0.0),
        s.ReliabilityOptions(min_redundancy=0.0),
        s.ReliabilityOptions(lambda0_override=-1.0),
    ):
        with pytest.raises(ValueError) as rel_opt_err:
            s.reliability_araim(geometry, ism, bad_rel_opts)
        assert rel_opt_err.value.detail == {
            "family": "AraimError",
            "kind": "invalid_allocation",
        }

    nan_bias_neg_psat_ism = s.Ism(
        [
            s.ConstellationIsm(
                s.GnssSystem.GPS,
                1.0e-120,
                s.SatelliteIsmModel(1.0, 0.5, float("nan"), -1.0, 1.0, 0.5),
            ),
            s.ConstellationIsm(s.GnssSystem.GALILEO, 1.0e-4, sat_model),
        ],
        [],
    )
    for accepted_rel_ism in (
        invalid_ism_cases[2],  # cross-row sigma ratio > 1e15
        invalid_ism_cases[3],  # nominal bias > 1e30 m
        invalid_ism_cases[4],  # p_const < 1e-100
        nan_bias_neg_psat_ism,
    ):
        report = s.reliability_araim(geometry, accepted_rel_ism)
        assert len(report.per_observation) == len(rows)

    rel_doc = s.reliability_araim.__doc__ or ""
    assert "[1e-30, 1e30]" in rel_doc
    assert "ReliabilityOptions" in rel_doc
    assert "1e15" not in rel_doc
    assert "1e-100" not in rel_doc

    # Newly enforced allocation limits.
    for bad_alloc in [
        # both phmi_vert and phmi_hor zero
        s.IntegrityAllocation(1.0e-7, 0.0, 0.0, 0.0, 0.0, 8.0e-8, 2, 1.0e-5),
        # nonzero probability below 1e-100
        s.IntegrityAllocation(
            1.0e-7, 1.0e-120, 2.0e-9, 3.9e-6, 9.0e-8, 8.0e-8, 2, 1.0e-5
        ),
    ]:
        with pytest.raises(ValueError) as alloc_err:
            s.araim(geometry, ism, bad_alloc)
        assert alloc_err.value.detail == {
            "family": "AraimError",
            "kind": "invalid_allocation",
        }

    # Zero pfa on an active axis is accepted when no fault modes are monitored.
    zero_pfa_alloc = s.IntegrityAllocation(
        1.0e-2, 9.0e-3, 1.0e-3, 0.0, 0.0, 5.0e-3, 0, 0.0
    )
    zero_pfa_res = s.araim(geometry, ism, zero_pfa_alloc)
    assert math.isfinite(zero_pfa_res.hpl_m) and math.isfinite(zero_pfa_res.vpl_m)

    # enumerate_fault_modes enforces ISM validation and p_threshold_unmonitored,
    # not the cross-row sigma ratio or other allocation fields.
    for bad_enum_ism in (
        invalid_ism_cases[0],
        invalid_ism_cases[1],
        invalid_ism_cases[3],
        invalid_ism_cases[4],
    ):
        with pytest.raises(ValueError) as enum_ism_err:
            s.enumerate_fault_modes(geometry, bad_enum_ism, allocation)
        assert enum_ism_err.value.detail == {
            "family": "AraimError",
            "kind": "invalid_ism",
        }
    assert len(s.enumerate_fault_modes(geometry, invalid_ism_cases[2], allocation)) >= 1
    unused_alloc_fields = s.IntegrityAllocation(
        1.0e-7, 0.0, 0.0, -1.0, -1.0, 8.0e-8, 2, 1.0e-5
    )
    assert len(s.enumerate_fault_modes(geometry, ism, unused_alloc_fields)) >= 1
    for bad_thresh in (-1.0e-6, 1.0, float("nan"), 1.0e-120):
        bad_enum_alloc = s.IntegrityAllocation(
            1.0e-7, 9.8e-8, 2.0e-9, 3.9e-6, 9.0e-8, bad_thresh, 2, 1.0e-5
        )
        with pytest.raises(ValueError) as enum_err:
            s.enumerate_fault_modes(geometry, ism, bad_enum_alloc)
        assert enum_err.value.detail == {
            "family": "AraimError",
            "kind": "invalid_allocation",
        }


def test_chi2_accurate_and_cephes(goldens):
    fx = goldens["chi2"]
    exact(s.chi2_inv_accurate(0.95, 4), fx["inv_acc_095_4"])
    exact(s.chi2_isf_accurate(0.05, 4), fx["isf_acc_005_4"])
    exact(s.chi2_inv_cephes(0.95, 4), fx["inv_ceph_095_4"])
    exact(s.chi2_isf_cephes(0.05, 4), fx["isf_ceph_005_4"])
    exact(s.chi2_isf_accurate(1.0e-300, 5), fx["isf_acc_tail"])
    exact(s.chi2_isf_cephes(1.0e-300, 5), fx["isf_ceph_tail"])
    exact(s.chi2_inv_accurate(1.0e-300, 5), fx["inv_acc_tail"])
    exact(s.chi2_inv_cephes(1.0e-300, 5), fx["inv_ceph_tail"])
    assert s.chi2_inv_accurate(0.0, 4) == 0.0
    assert s.chi2_inv_cephes(0.0, 4) == 0.0
    assert s.chi2_isf_accurate(1.0, 4) == 0.0
    assert s.chi2_isf_cephes(1.0, 4) == 0.0

    for fn in (
        s.chi2_inv_accurate,
        s.chi2_isf_accurate,
        s.chi2_inv_cephes,
        s.chi2_isf_cephes,
    ):
        with pytest.raises(s.QualityError) as caught:
            fn(0.5, 0)
        assert caught.value.kind == "invalid_dof"
        with pytest.raises(s.QualityError) as caught:
            fn(float("nan"), 4)
        assert caught.value.kind == "invalid_probability"
        with pytest.raises(s.QualityError) as caught:
            fn(-0.1, 4)
        assert caught.value.kind == "invalid_probability"


def test_gnss_attitude_turn_timing_and_stateful_provider(goldens):
    fx = goldens["attitude"]
    assert s.TurnTiming.default() == s.TurnTiming.GEOMETRIC
    assert s.TurnTiming.GEOMETRIC != s.TurnTiming.OREKIT_SINGLE_EPOCH
    assert len({s.TurnTiming.GEOMETRIC, s.TurnTiming.OREKIT_SINGLE_EPOCH}) == 2

    gal_law = s.GnssAttitudeLaw.galileo_iov_yaw_rate(0.002)
    assert gal_law.variant == "galileo_iov_yaw_rate"
    assert gal_law.yaw_rate_rad_s == 0.002
    assert gal_law == s.GnssAttitudeLaw.galileo_iov_yaw_rate(0.002)
    assert gal_law != s.GnssAttitudeLaw.galileo_iov_yaw_rate(0.003)

    gravity = s.ZonalHarmonics.earth()
    turn_orbit = s.EcksteinHechlerPropagator.from_mean_elements(
        0.0, s.CircularElements(26560.0, 0.0, 0.0, 0.409, 0.0, 4.9), gravity
    )
    traj = s.OrbitAttitudeTrajectory.from_eckstein_hechler(turn_orbit)
    gps_iir = s.GnssAttitudeLaw.for_block(s.GnssBlock.GPS_IIR)

    mode_map = {
        "nominal": s.AttitudeMode.NOMINAL,
        "noon_turn": s.AttitudeMode.NOON_TURN,
        "midnight_turn": s.AttitudeMode.MIDNIGHT_TURN,
        "shadow": s.AttitudeMode.SHADOW,
        "orbit_normal": s.AttitudeMode.ORBIT_NORMAL,
        "modified_yaw_steering": s.AttitudeMode.MODIFIED_YAW_STEERING,
    }

    def check_eval(actual, expected):
        assert actual.mode == mode_map[expected["mode"]]
        exact(actual.yaw_rad, expected["yaw_rad"])
        if expected["nominal_yaw_rad"] is None:
            assert actual.nominal_yaw_rad is None
        else:
            exact(actual.nominal_yaw_rad, expected["nominal_yaw_rad"])
        exact(actual.beta_rad, expected["beta_rad"])
        if expected["orbit_angle_rad"] is None:
            assert actual.orbit_angle_rad is None
        else:
            exact(actual.orbit_angle_rad, expected["orbit_angle_rad"])
        exact(actual.body_x, expected["body_x"])
        exact(actual.body_y, expected["body_y"])
        exact(actual.body_z, expected["body_z"])
        if expected["dyb"] is None:
            assert actual.dyb is None
        else:
            assert actual.dyb is not None
            exact(actual.dyb.d, expected["dyb"]["d"])
            exact(actual.dyb.y, expected["dyb"]["y"])
            exact(actual.dyb.b, expected["dyb"]["b"])

    geo = s.gnss_attitude_with_turn_timing(gps_iir, traj, 0.0, s.TurnTiming.GEOMETRIC)
    assert geo.dyb is not None
    single = s.gnss_attitude_with_turn_timing(
        gps_iir, traj, 0.0, s.TurnTiming.OREKIT_SINGLE_EPOCH
    )
    gal_eval = s.gnss_attitude_with_turn_timing(
        gal_law, traj, 0.0, s.TurnTiming.OREKIT_SINGLE_EPOCH
    )
    check_eval(geo, fx["geometric"])
    check_eval(single, fx["orekit_single"])
    check_eval(gal_eval, fx["galileo_iov_yaw_rate"])
    assert geo == s.gnss_attitude_with_turn_timing(
        gps_iir, traj, 0.0, s.TurnTiming.GEOMETRIC
    )
    assert geo != gal_eval

    # Stateful OrekitGnssAttitudeProvider retains turn spans across sequential calls.
    provider = s.OrekitGnssAttitudeProvider(gps_iir)
    assert "OrekitGnssAttitudeProvider" in repr(provider)
    seq_epochs = [hex_to_f64(v) for v in fx["seq_epochs"]]
    reused_evals = [provider.attitude(traj, t) for t in seq_epochs]
    single_evals = [
        s.gnss_attitude_with_turn_timing(
            gps_iir, traj, t, s.TurnTiming.OREKIT_SINGLE_EPOCH
        )
        for t in seq_epochs
    ]
    for actual, expected in zip(reused_evals, fx["seq_reused"], strict=True):
        check_eval(actual, expected)
    for actual, expected in zip(single_evals, fx["seq_single"], strict=True):
        check_eval(actual, expected)
    assert reused_evals != single_evals

    # Radial Sun under Orekit timing: nominal_yaw_rad and dyb are None while
    # OrbitNormal succeeds.
    r0 = [hex_to_f64(v) for v in fx["radial_sun_r0_km"]]
    v0 = [hex_to_f64(v) for v in fx["radial_sun_v0_km_s"]]
    radial_dense = (
        s.StatePropagator(
            s.CartesianState(0.0, r0, v0),
            s.ForceModelKind.two_body(),
            s.Integrator.DP54,
            options=s.IntegratorOptions(
                dense_output=True, method=s.IntegrationMethod.DORMAND_PRINCE_54
            ),
        )
        .propagate_to(300.0)
        .dense
    )
    assert radial_dense is not None
    radial_traj = s.OrbitAttitudeTrajectory.from_dense_output(radial_dense)
    radial_eval = s.gnss_attitude_with_turn_timing(
        s.GnssAttitudeLaw.orbit_normal(),
        radial_traj,
        0.0,
        s.TurnTiming.OREKIT_SINGLE_EPOCH,
    )
    assert radial_eval.nominal_yaw_rad is None
    assert radial_eval.dyb is None
    check_eval(radial_eval, fx["radial_sun_eval"])

    # Refusals.
    with pytest.raises(s.GnssAttitudeError) as caught:
        s.gnss_attitude_with_turn_timing(
            s.GnssAttitudeLaw.galileo_iov_yaw_rate(0.0),
            traj,
            0.0,
            s.TurnTiming.OREKIT_SINGLE_EPOCH,
        )
    assert caught.value.detail["kind"] == "invalid_parameter"
    with pytest.raises(s.GnssAttitudeError) as caught:
        provider.attitude(traj, float("nan"))
    assert caught.value.detail == {"kind": "non_finite", "field": "t_s"}


def test_orekit_eclipse_and_srp(goldens):
    fx = goldens["eclipse_srp"]
    sun = [149_597_870_700.0, 0.0, 0.0]
    sat_umbra = [-7_000_000.0, 0.0, 0.0]
    sat_penumbra = [-10_000_000.0, 6_410_000.0, 0.0]
    sat_sunlit = [7_000_000.0, 0.0, 0.0]
    moon_eclipse = [384_400_000.0, 0.0, 0.0]
    sat_lunar = [380_000_000.0, 1_500_000.0, 0.0]
    moon_overlap = [-7_000_000.0 + 384_400_000.0, 6_410_000.0, 0.0]

    exact(
        s.orekit_earth_lighting_ratio_m(sat_umbra, sun, s.EarthShadowModel.SPHERICAL),
        fx["earth_umbra_sph"],
    )
    exact(
        s.orekit_earth_lighting_ratio_m(
            sat_penumbra, sun, s.EarthShadowModel.WGS84_OBLATE
        ),
        fx["earth_penumbra_wgs84"],
    )
    exact(
        s.orekit_earth_lighting_ratio_m(sat_sunlit, sun, s.EarthShadowModel.SPHERICAL),
        fx["earth_sunlit_sph"],
    )
    exact(
        s.orekit_moon_lighting_ratio_m(sat_lunar, sun, moon_eclipse), fx["moon_partial"]
    )
    exact(
        s.orekit_earth_moon_lighting_ratio_m(
            sat_penumbra, sun, moon_overlap, s.EarthShadowModel.WGS84_OBLATE
        ),
        fx["earth_moon_lighting"],
    )
    exact(
        s.orekit_earth_moon_shadow_fraction_m(
            sat_penumbra, sun, moon_overlap, s.EarthShadowModel.WGS84_OBLATE
        ),
        fx["earth_moon_shadow"],
    )

    srp_moon = s.SolarRadiationPressure.with_pressure_and_spacecraft(
        1.25, 15.0, 1200.0, 4.56e-6, 149_597_870_700.0
    )
    srp_no_moon = srp_moon.with_moon_eclipse(False)
    exact(
        srp_moon.acceleration_with_orekit_eclipse_m(sat_penumbra, sun, moon_overlap),
        fx["srp_acc_moon"],
    )
    exact(
        srp_no_moon.acceleration_with_orekit_eclipse_m(sat_penumbra, sun, moon_overlap),
        fx["srp_acc_no_moon"],
    )

    # Refusals.
    with pytest.raises(s.SolveError) as caught:
        s.orekit_earth_lighting_ratio_m(
            [float("nan"), 0.0, 0.0], sun, s.EarthShadowModel.SPHERICAL
        )
    assert caught.value.detail["kind"] == "invalid_input"
    with pytest.raises(s.SolveError) as caught:
        s.SolarRadiationPressure.with_pressure_and_spacecraft(
            1.25, -1.0, 1200.0, 4.56e-6, 149_597_870_700.0
        )
    assert caught.value.detail["kind"] == "invalid_input"


def test_frames_iau2006_and_earth_orientation(goldens):
    fx = goldens["frames"]
    instant = s.Instant.from_utc(2020, 6, 24, 12, 0, 0.0)
    vec = [7000.0, -1200.0, 3400.0]
    to_mod = s.gcrs_to_mean_of_date_vector(vec, instant)
    exact(to_mod, fx["gcrs_to_mod"])
    back = s.mean_of_date_to_gcrs_vector(to_mod, instant)
    exact(back, fx["mod_to_gcrs"])

    topo = s.itrs_to_topocentric_skyfield(
        [4200.0, 1200.0, 5100.0], 51.4769, -0.0005, 0.05
    )
    exact(list(topo), fx["topocentric_skyfield"])

    rot_new = s.Iau2006Rotation(
        [2_459_024.5, 0.5], [2_459_024.5, 0.499_998], [1.0e-6, 1.5e-6]
    )
    exact(rot_new.gcrs_to_cirs_matrix().tolist(), fx["iau_new"]["gcrs_to_cirs"])
    exact(rot_new.cirs_to_itrs_matrix().tolist(), fx["iau_new"]["cirs_to_itrs"])
    exact(rot_new.to_itrs(vec), fx["iau_new"]["to_itrs"])
    exact(rot_new.to_gcrs(vec), fx["iau_new"]["to_gcrs"])
    assert "Iau2006Rotation" in repr(rot_new)

    before = s.Iers2010EopSample(59_024, 0.12, 0.34, -0.21, 0.0005, 0.0, 0.0)
    after = s.Iers2010EopSample(59_025, 0.13, 0.35, -0.211, 0.0005, 0.0, 0.0)
    rot_utc = s.Iau2006Rotation.from_utc([2_459_024.5, 0.5], before, after)
    rot_upper = s.Iau2006Rotation.from_utc([2_459_025.5, 0.0], before, after)
    pre72_lo = s.Iers2010EopSample(38_761, 0.05, 0.15, 0.01, 0.0, 0.0, 0.0)
    pre72_hi = s.Iers2010EopSample(38_762, 0.06, 0.16, 0.008, 0.0, 0.0, 0.0)
    rot_pre72 = s.Iau2006Rotation.from_utc([2_438_761.5, 0.25], pre72_lo, pre72_hi)
    exact(rot_utc.to_itrs(vec), fx["iau_utc_to_itrs"])
    exact(rot_upper.to_gcrs(vec), fx["iau_upper_to_gcrs"])
    exact(rot_pre72.to_itrs(vec), fx["iau_pre72_to_itrs"])

    eop = s.Iers2010EarthOrientationProvider([before, after])
    orient = eop.orientation_at_utc_mjd(59_024, 43_200.0)
    exact(
        orient.itrf_to_gcrf_position_m([4_500_000.0, 500_000.0, 4_500_000.0]),
        fx["itrf_to_gcrf_position_m"],
    )

    # Refusals.
    with pytest.raises(s.SolveError) as caught:
        s.gcrs_to_mean_of_date_vector([float("nan"), 0.0, 0.0], instant)
    assert caught.value.detail["kind"] == "invalid_input"
    with pytest.raises(s.SolveError) as caught:
        s.itrs_to_topocentric_skyfield([4200.0, 1200.0, 5100.0], 95.0, 0.0, 0.0)
    assert caught.value.detail["kind"] == "invalid_input"
    with pytest.raises(s.SolveError) as caught:
        s.Iau2006Rotation.from_utc([2_459_020.5, 0.0], before, after)
    assert caught.value.detail == {
        "kind": "invalid_input",
        "field": "UTC",
        "reason": "outside the Earth orientation interval",
    }
    with pytest.raises(s.SolveError) as caught:
        orient.itrf_to_gcrf_position_m([float("inf"), 0.0, 0.0])
    assert caught.value.detail["kind"] == "invalid_input"


def test_analytic_gravity_and_orbit_scoring(goldens):
    fx = goldens["analytic_gravity_scoring"]
    gravity = s.ZonalHarmonics.earth()
    mean_kep = s.AnalyticKeplerianElements(7000.0, 0.03, 0.7, 0.2, 0.3, 0.4)
    prop = s.BrouwerLyddanePropagator.from_mean_elements_with_orekit_terms(
        0.0, mean_kep, gravity, 1e-17
    )
    s0 = prop.propagate(0.0)
    s600 = prop.propagate(600.0)
    exact([s0.position_km, s0.velocity_km_s], fx["bl_orekit"]["s0"])
    exact([s600.position_km, s600.velocity_km_s], fx["bl_orekit"]["s600"])

    opts = s.MeanConversionOptions.BROUWER_LYDDANE_DEFAULT
    prop_from_state = s.BrouwerLyddanePropagator.new_with_orekit_terms(
        s0, gravity, 1e-17, opts
    )
    kep_fields = (
        "a_km",
        "e",
        "i_rad",
        "arg_perigee_rad",
        "raan_rad",
        "mean_anomaly_rad",
    )
    exact(
        [getattr(prop_from_state.mean_elements(), f) for f in kep_fields],
        fx["bl_orekit"]["from_state_mean"],
    )
    mean_conv = s.brouwer_lyddane_mean_elements_with_orekit_terms(s0, gravity, opts)
    assert mean_conv.iterations == fx["bl_orekit"]["mean_iterations"]
    exact(
        [getattr(mean_conv.elements, f) for f in kep_fields],
        fx["bl_orekit"]["mean_elements"],
    )
    osc_conv = s.brouwer_lyddane_osculating_elements_with_orekit_terms(
        mean_kep, gravity
    )
    exact([getattr(osc_conv, f) for f in kep_fields], fx["bl_orekit"]["osc_elements"])

    with pytest.raises(s.AnalyticPropagationError) as caught:
        s.brouwer_lyddane_osculating_elements_with_orekit_terms(
            s.AnalyticKeplerianElements(7000.0, 1.2, 0.7, 0.2, 0.3, 0.4), gravity
        )
    assert caught.value.detail["kind"] == "not_elliptic"

    # SphericalHarmonicGravity.body_fixed_perturbation_at_si.
    gfc = (
        "begin_of_head ================================================\n"
        "product_type               gravity_field\n"
        "modelname                  TEST_SI\n"
        "earth_gravity_constant     3.9860044150e+14\n"
        "radius                     6.3781363000e+06\n"
        "max_degree                 2\n"
        "errors                     no\n"
        "norm                       fully_normalized\n"
        "tide_system                tide_free\n"
        "end_of_head ==================================================\n"
        "gfc 0 0 1.0 0.0\n"
        "gfc 1 0 0.0 0.0\n"
        "gfc 1 1 0.0 0.0\n"
        "gfc 2 0 -4.84165371736e-04 0.0\n"
        "gfc 2 1 0.0 0.0\n"
        "gfc 2 2 2.43914352398e-06 -1.40016683654e-06\n"
    )
    shg = s.IcgemGravityField.parse(gfc).gravity(2, 2)
    pot, acc = shg.body_fixed_perturbation_at_si(
        [6_800_000.0, 1_200_000.0, 2_100_000.0], 0.0
    )
    exact(pot, fx["gravity_si"]["potential"])
    exact(acc, fx["gravity_si"]["acceleration"])
    with pytest.raises(s.SolveError) as caught:
        shg.body_fixed_perturbation_at_si([0.0, 0.0, 0.0], 0.0)
    assert caught.value.detail == {
        "kind": "numerical_failure",
        "message": "zero position magnitude",
    }
    with pytest.raises(s.SolveError) as caught:
        shg.body_fixed_perturbation_at_si([float("nan"), 0.0, 0.0], 0.0)
    assert caught.value.detail == {
        "kind": "invalid_input",
        "message": "position_body_fixed_m components must be finite",
    }

    # tnw_components.
    tnw = s.tnw_components(
        [1.5, -2.25, 0.75],
        [15_000_000.0, 20_000_000.0, 5_000_000.0],
        [-2_200.0, 1_900.0, 2_400.0],
    )
    exact(tnw, fx["tnw"])
    with pytest.raises(s.OrbitScoreError) as caught:
        s.tnw_components([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0])
    assert caught.value.detail["kind"] == "invalid_input"


@pytest.fixture(scope="module")
def scoring_products():
    reference = s.load_sp3(
        Path(FIXTURES) / "sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3"
    )
    origin = s.ClockInstant.from_civil(s.TimeScale.GPST, 2026, 4, 30, 9, 45, 0.0)
    samples = []
    for idx, epoch in enumerate(reference.epoch_instants):
        st = reference.state("G01", idx)
        pos = st.position_m.tolist()
        samples.append(
            s.TrajectorySample(
                "G01", epoch, [pos[0] + 1.0, pos[1] - 0.5, pos[2] + 0.25], st.clock_s
            )
        )
    source = s.OrbitTrajectory(reference.header.coordinate_system, origin, samples)
    return source, reference


def test_orbit_scoring_with_earth_orientation(goldens, scoring_products):
    source, reference = scoring_products
    expected = goldens["analytic_gravity_scoring"]["hermite_inertial_bin"]
    eop = s.Iers2010EarthOrientationProvider(
        [
            s.Iers2010EopSample(61_159, 0.13, 0.32, 0.085, 0.001, 0.00012, -0.00021),
            s.Iers2010EopSample(61_161, 0.14, 0.33, 0.083, 0.002, 0.00015, -0.00024),
        ]
    )
    options_inertial = s.OrbitScoreOptions([-1.0, 9000.0])
    report = s.score_orbit_with_earth_orientation(
        source, reference, ["G01"], options_inertial, eop
    )
    bin_in = report.per_satellite[0].bins[0]
    exact(bin_in.radial.rms_m, expected["radial_rms"])
    exact(bin_in.transverse.rms_m, expected["transverse_rms"])
    exact(bin_in.normal.rms_m, expected["normal_rms"])
    exact(bin_in.orbit_3d.rms_m, expected["rms_3d"])

    with pytest.raises(s.OrbitScoreError) as caught:
        s.score_orbit_with_earth_orientation(
            source,
            reference,
            ["G01"],
            options_inertial,
            s.Iers2010EarthOrientationProvider([]),
        )
    assert caught.value.detail == {
        "kind": "earth_orientation",
        "error": {"kind": "ut1_outside_coverage", "reason": "before_coverage"},
    }


def test_orbit_scoring_zero_eop_matches_default_bits(scoring_products):
    source, reference = scoring_products
    options = s.OrbitScoreOptions([-1.0, 9000.0])
    zero_eop = s.Iers2010EarthOrientationProvider([]).with_validity(
        s.ValidityMode.PERMISSIVE
    )
    expected = s.score_orbit(source, reference, ["G01"], options)
    actual = s.score_orbit_with_earth_orientation(
        source, reference, ["G01"], options, zero_eop
    )
    assert actual == expected
    assert actual.coverage.scored == reference.epoch_count

    def float_bits(report):
        values = list(report.horizon_bin_edges_s)
        for sat in report.per_satellite:
            values.append(sat.prediction_origin_j2000_s)
            if (weights := sat.sisre_weights) is not None:
                values.extend((weights.radial(), weights.transverse_normal_squared()))
        for score in [*report.per_satellite, *report.per_system]:
            for stats in score.bins:
                values.extend((stats.horizon_start_s, stats.horizon_end_s))
                for error in (
                    stats.radial,
                    stats.transverse,
                    stats.normal,
                    stats.orbit_3d,
                    stats.sisre_orbit,
                    stats.clock,
                    stats.sisre,
                ):
                    if error is not None:
                        values.extend((error.rms_m, error.mean_m, error.max_abs_m))
        return struct.pack(f">{len(values)}d", *values)

    assert float_bits(actual) == float_bits(expected)


def test_hermite_scoring_callback(goldens, scoring_products):
    source, reference = scoring_products
    fx = goldens["analytic_gravity_scoring"]
    options_inertial = s.OrbitScoreOptions([-1.0, 9000.0])
    eop = s.Iers2010EarthOrientationProvider([]).with_validity(
        s.ValidityMode.PERMISSIVE
    )
    orientation = eop.orientation_at_utc_mjd(61_160, 43_200.0)
    called_at = []

    def orientation_cb(epoch):
        called_at.append(epoch)
        return orientation

    s.score_orbit_with_hermite_reference(
        source, reference, ["G01"], options_inertial, orientation_cb
    )
    assert called_at == reference.epoch_instants

    options_ef = s.OrbitScoreOptions([-1.0, 9000.0], triad=s.TriadVelocity.EARTH_FIXED)
    rep_ef = s.score_orbit_with_hermite_reference(
        source, reference, ["G01"], options_ef, None
    )
    bin_ef = rep_ef.per_satellite[0].bins[0]
    exact(bin_ef.radial.rms_m, fx["hermite_ef_bin"]["radial_rms"])
    exact(bin_ef.transverse.rms_m, fx["hermite_ef_bin"]["transverse_rms"])
    exact(bin_ef.normal.rms_m, fx["hermite_ef_bin"]["normal_rms"])

    # Refusals including OrbitScoreError::EarthOrientation.
    with pytest.raises(s.OrbitScoreError) as caught:
        s.score_orbit_with_hermite_reference(
            source, reference, ["G01"], options_inertial, None
        )
    assert caught.value.detail == {
        "kind": "invalid_input",
        "field": "orientation_at",
        "reason": "required for an inertial frame",
    }
    with pytest.raises(TypeError):
        s.score_orbit_with_hermite_reference(
            source,
            reference,
            ["G01"],
            options_inertial,
            "not-callable",  # type: ignore[arg-type]
        )

    out_of_range_eop = s.Iers2010EarthOrientationProvider(
        [
            s.Iers2010EopSample(61_200, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            s.Iers2010EopSample(61_201, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ]
    )
    with pytest.raises(s.OrbitScoreError) as caught:
        s.score_orbit_with_hermite_reference(
            source,
            reference,
            ["G01"],
            options_inertial,
            lambda _epoch: out_of_range_eop.orientation_at_utc_mjd(61_160, 0.0),
        )
    assert caught.value.detail == {
        "kind": "earth_orientation",
        "error": {"kind": "ut1_outside_coverage", "reason": "before_coverage"},
    }


@pytest.fixture(scope="module")
def inertial_fit_samples(goldens):
    return [
        s.InertialPositionSample(
            s.ClockInstant.from_nanos(s.TimeScale.TDB, sec * 10**9),
            [hex_to_f64(v) for v in pos],
        )
        for sec, pos in zip(
            [0, 120, 240, 360, 480],
            goldens["fits_and_reduced_orbit"]["inertial_samples"],
            strict=True,
        )
    ]


@pytest.mark.parametrize(
    ("estimator", "default_method"),
    [
        (s.OrbitParameterEstimator.normalized_qr(), "dp853"),
        (s.OrbitParameterEstimator.column_scaled(), "dp54"),
    ],
    ids=["normalized_qr", "column_scaled"],
)
@pytest.mark.parametrize(
    ("integrator", "method", "expected_method"),
    [
        (s.Integrator.DP54, None, None),
        (s.Integrator.RK4, None, "rk4"),
        (s.Integrator.DP54, s.IntegrationMethod.RUNGE_KUTTA_4, "rk4"),
        (s.Integrator.RK4, s.IntegrationMethod.DORMAND_PRINCE_54, "dp54"),
        (s.Integrator.RK4, s.IntegrationMethod.DORMAND_PRINCE_853, "dp853"),
    ],
    ids=["default", "legacy_rk4", "explicit_rk4", "explicit_dp54", "explicit_dp853"],
)
def test_orbit_parameter_fit_integrator_selection(
    goldens,
    inertial_fit_samples,
    estimator,
    default_method,
    integrator,
    method,
    expected_method,
):
    options = s.OrbitParameterFitOptions(
        force_model=s.ForceModelKind.two_body(),
        estimator=estimator,
        integrator=integrator,
        # The general integrator controls, stated because a fit has its own.
        integrator_options=s.IntegratorOptions(
            method=method, abs_tol=1.0e-9, min_step=1.0e-6, max_step=3600.0
        ),
    )
    formal = s.fit_inertial_orbit_parameters_with_formal_covariance(
        inertial_fit_samples, "G01", None, options
    )
    fit = formal.fit
    expected = goldens["fits_and_reduced_orbit"]["integrator_fits"][estimator.kind][
        expected_method or default_method
    ]
    exact(
        [fit.initial_state.position_km, fit.initial_state.velocity_km_s],
        expected["state"],
    )
    exact(fit.residual_stats.rms_3d_m, expected["rms_3d_m"])
    assert fit.iterations == expected["iterations"]
    assert formal.evaluations == expected["evaluations"]
    if estimator.kind == "normalized_qr":
        assert formal.evaluations == fit.iterations + 1
    else:
        assert formal.evaluations is None


def test_orbit_parameter_formal_fits_and_reduced_orbit_gcrs(
    goldens, inertial_fit_samples
):
    fx = goldens["fits_and_reduced_orbit"]

    # IntegrationMethod and IntegratorOptions.method.
    assert (
        len(
            {
                s.IntegrationMethod.RUNGE_KUTTA_4,
                s.IntegrationMethod.DORMAND_PRINCE_54,
                s.IntegrationMethod.DORMAND_PRINCE_853,
            }
        )
        == 3
    )
    dp853_opts = s.IntegratorOptions(method=s.IntegrationMethod.DORMAND_PRINCE_853)
    assert dp853_opts.method == s.IntegrationMethod.DORMAND_PRINCE_853
    assert s.IntegratorOptions().method == s.IntegrationMethod.AUTOMATIC
    assert s.IntegratorOptions(method=None).method is None
    initial = s.CartesianState(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 0.5])
    prop_dp853 = s.StatePropagator(
        initial, s.ForceModelKind.two_body(), s.Integrator.DP54, options=dp853_opts
    )
    dp853_state = prop_dp853.propagate_to(300.0).final_state
    exact([dp853_state.position_km, dp853_state.velocity_km_s], fx["dp853_state"])

    automatic = (
        s.StatePropagator(
            initial,
            s.ForceModelKind.two_body(),
            s.Integrator.DP54,
            options=s.IntegratorOptions(method=s.IntegrationMethod.AUTOMATIC),
        )
        .propagate_to(300.0)
        .final_state
    )
    exact([automatic.position_km, automatic.velocity_km_s], fx["dp853_state"])
    arc = s.propagate_state(
        0.0,
        np.array([7000.0, 0.0, 0.0]),
        np.array([0.0, 7.5, 0.5]),
        np.array([300.0]),
        force_model="two_body",
    )
    exact([arc.position_km[0], arc.velocity_km_s[0]], fx["dp853_state"])

    # NormalizedQrOptions and OrbitParameterEstimator.
    qr_default = s.NormalizedQrOptions.default()
    assert qr_default == s.NormalizedQrOptions()
    qr_custom = s.NormalizedQrOptions(
        position_tolerance_m=1.0e-6, force_parameter_scales={"srp.cr": 0.1}
    )
    assert qr_custom.position_tolerance_m == 1.0e-6
    assert qr_custom.force_parameter_scales == {"srp.cr": 0.1}
    assert qr_custom != qr_default

    est_default = s.OrbitParameterEstimator.default()
    assert est_default.kind == "normalized_qr"
    assert est_default.normalized_qr_options == qr_default
    assert est_default == s.OrbitParameterEstimator.normalized_qr()
    est_col = s.OrbitParameterEstimator.column_scaled()
    assert est_col.kind == "column_scaled"
    assert est_col.normalized_qr_options is None
    assert est_col != est_default
    assert "ColumnScaled" in repr(est_col)

    # Inertial formal covariance fit.
    samples = inertial_fit_samples
    fit_opts = s.OrbitParameterFitOptions(
        force_model=s.ForceModelKind.two_body(),
        estimator=s.OrbitParameterEstimator.normalized_qr(
            s.NormalizedQrOptions(position_tolerance_m=1.0e-6)
        ),
    )
    formal = s.fit_inertial_orbit_parameters_with_formal_covariance(
        samples, "G01", None, fit_opts
    )
    formal_val, degraded = (
        s.fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
            samples, "G01", None, fit_opts, s.ValidityMode.STRICT
        )
    )
    assert degraded is None
    assert formal_val == formal
    assert (
        formal.evaluations
        == formal_val.evaluations
        == fx["inertial_formal"]["evaluations"]
    )
    cov = formal.formal_covariance
    assert cov is not None
    assert cov == formal_val.formal_covariance
    exact(cov.matrix.tolist(), fx["inertial_formal"]["matrix"])
    exact(cov.correlation.tolist(), fx["inertial_formal"]["correlation"])
    exact(cov.variance_factor, fx["inertial_formal"]["variance_factor"])
    assert cov.degrees_of_freedom == fx["inertial_formal"]["degrees_of_freedom"]
    exact(formal.sigma("x_km"), fx["inertial_formal"]["sigma_x_km"])
    exact(formal.correlation("x_km", "vx_km_s"), fx["inertial_formal"]["corr_x_vx"])
    assert formal.sigma("unknown") is None
    assert formal.correlation("x_km", "unknown") is None

    # Zero-DOF arc keeps formal_covariance with variance_factor=None while
    # fit.covariance is UNBOUNDED.
    zero_dof = s.fit_inertial_orbit_parameters_with_formal_covariance(
        samples[:2], "G01", None, fit_opts
    )
    assert zero_dof.fit.covariance == s.OrbitParameterCovariance.UNBOUNDED
    assert zero_dof.formal_covariance is not None
    assert zero_dof.formal_covariance.variance_factor is None
    assert zero_dof.formal_covariance.degrees_of_freedom == 0
    exact(zero_dof.sigma("x_km"), fx["zero_dof"]["sigma_x_km"])

    # SP3 ECEF formal covariance fit.
    sp3 = s.load_sp3(Path(FIXTURES) / "sp3/IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3")
    eop = s.Iers2010EarthOrientationProvider(
        [
            s.Iers2010EopSample(61_159, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            s.Iers2010EopSample(61_161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ]
    )
    sp3_opts = s.OrbitParameterFitOptions(force_model=s.ForceModelKind.two_body())
    sp3_formal = s.fit_sp3_ecef_orbit_parameters_with_formal_covariance(
        sp3, "G01", eop, None, sp3_opts
    )
    sp3_val, sp3_deg = (
        s.fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
            sp3, "G01", eop, None, sp3_opts, s.ValidityMode.STRICT
        )
    )
    assert sp3_deg is None
    assert sp3_val == sp3_formal
    assert (
        sp3_formal.evaluations == sp3_val.evaluations == fx["sp3_formal"]["evaluations"]
    )
    assert sp3_formal.formal_covariance is not None
    assert (
        sp3_formal.formal_covariance.degrees_of_freedom
        == fx["sp3_formal"]["degrees_of_freedom"]
    )
    exact(
        sp3_formal.formal_covariance.variance_factor,
        fx["sp3_formal"]["variance_factor"],
    )
    exact(sp3_formal.sigma("x_km"), fx["sp3_formal"]["sigma_x_km"])
    exact(sp3_formal.correlation("x_km", "y_km"), fx["sp3_formal"]["corr_x_y"])

    # ReducedOrbitElements, fit_gcrs_trust_region, and
    # position_velocity_gcrs_at_offset.
    ref_epoch = s.CalendarEpoch(2026, 4, 30, 10, 0, 0.0)
    truth_el = s.ReducedOrbitElements(
        s.ReducedOrbitModel.ECCENTRIC_SECULAR,
        ref_epoch,
        26_560_000.0,
        0.96,
        1.2,
        -1.4e-8,
        0.4,
        1.4585e-4,
        e=0.01,
        raan_rate_j2_rad_s=0.0,
        h=0.006,
        k=0.008,
        arg_perigee_rad=math.atan2(0.006, 0.008),
    )
    assert truth_el == s.ReducedOrbitElements(
        s.ReducedOrbitModel.ECCENTRIC_SECULAR,
        ref_epoch,
        26_560_000.0,
        0.96,
        1.2,
        -1.4e-8,
        0.4,
        1.4585e-4,
        e=0.01,
        raan_rate_j2_rad_s=0.0,
        h=0.006,
        k=0.008,
        arg_perigee_rad=math.atan2(0.006, 0.008),
    )
    assert "ReducedOrbitElements" in repr(truth_el)
    with pytest.raises(TypeError):
        s.ReducedOrbitElements(  # type: ignore[call-arg]
            s.ReducedOrbitModel.ECCENTRIC_SECULAR,
            ref_epoch,
            26_560_000.0,
            0.96,
            1.2,
            -1.4e-8,
            0.4,
            1.4585e-4,
        )
    offsets = [0.0, 900.0, 1800.0, 2700.0, 3600.0, 4500.0, 5400.0, 6300.0]
    gcrs_samples = [
        (
            dt,
            s.position_velocity_gcrs_at_offset(truth_el, dt, s.TimeScale.UTC)[
                0
            ].tolist(),
        )
        for dt in offsets
    ]
    perturbed = s.ReducedOrbitElements(
        s.ReducedOrbitModel.ECCENTRIC_SECULAR,
        ref_epoch,
        26_560_200.0,
        0.96 + 1.0e-5,
        1.2,
        -1.4e-8,
        0.4,
        1.4585e-4,
        e=0.01,
        raan_rate_j2_rad_s=0.0,
        h=0.006 + 1.0e-5,
        k=0.008,
        arg_perigee_rad=math.atan2(0.006, 0.008),
    )
    assert perturbed != truth_el
    scales = [1.0e5, 1.0e-3, 1.0e-3, 1.0e-9, 1.0e-3, 1.0e-3, 1.0e-3, 1.0e-7]
    fitted = s.fit_gcrs_trust_region(
        gcrs_samples, perturbed, s.TimeScale.UTC, scales, max_nfev=200
    )
    el = fitted.elements
    exact(
        [
            el.a_m,
            el.i_rad,
            el.raan_rad,
            el.raan_rate_rad_s,
            el.h,
            el.k,
            el.arg_lat_rad,
            el.mean_motion_rad_s,
            fitted.rms_m,
            fitted.max_m,
        ],
        fx["reduced_orbit_gcrs"]["fitted"],
    )
    pos_m, vel_m_s = s.position_velocity_gcrs_at_offset(el, 1234.5, s.TimeScale.UTC)
    exact(pos_m.tolist(), fx["reduced_orbit_gcrs"]["eval_pos_m"])
    exact(vel_m_s.tolist(), fx["reduced_orbit_gcrs"]["eval_vel_m_s"])

    # Refusals covering all eight ReducedOrbitError variants.
    with pytest.raises(s.SolveError) as caught:
        s.fit_gcrs_trust_region(gcrs_samples[:2], perturbed, s.TimeScale.UTC, scales)
    assert caught.value.detail == {"kind": "too_few_samples", "got": 2, "required": 4}

    with pytest.raises(s.SolveError) as caught:
        s.fit_gcrs_trust_region(
            [(0.0, gcrs_samples[0][1])] * 4, perturbed, s.TimeScale.UTC, scales
        )
    assert caught.value.detail == {"kind": "invalid_window"}

    collinear_ecef = [
        (
            s.CalendarEpoch(2020, 6, 24, 12, 0, float(i)),
            0.0,
            0.0,
            7_000_000.0 + i * 100_000.0,
        )
        for i in range(4)
    ]
    with pytest.raises(s.SolveError) as caught:
        s.reduced_orbit_fit(
            collinear_ecef, s.TimeScale.UTC, s.ReducedOrbitModel.CIRCULAR_SECULAR
        )
    assert caught.value.detail == {"kind": "singular_plane_fit"}

    equatorial_ecef = [
        (s.CalendarEpoch(2000, 1, 1, 12, 0, 0.0), 7_000_000.0, 0.0, 0.0),
        (s.CalendarEpoch(2000, 1, 1, 12, 0, 1.0), 0.0, 7_000_000.0, 0.0),
        (s.CalendarEpoch(2000, 1, 1, 12, 0, 2.0), -7_000_000.0, 0.0, 0.0),
        (s.CalendarEpoch(2000, 1, 1, 12, 0, 3.0), 0.0, -7_000_000.0, 0.0),
    ]
    with pytest.raises(s.SolveError) as caught:
        s.reduced_orbit_fit(
            equatorial_ecef, s.TimeScale.UTC, s.ReducedOrbitModel.CIRCULAR_SECULAR
        )
    assert caught.value.detail == {"kind": "raan_ambiguous"}

    with pytest.raises(s.SolveError) as caught:
        s.fit_gcrs_trust_region(
            gcrs_samples, perturbed, s.TimeScale.UTC, scales, max_nfev=0
        )
    assert caught.value.detail == {
        "kind": "singular",
        "source": {
            "kind": "invalid_input",
            "field": "max_nfev",
            "reason": "not positive",
        },
    }

    with pytest.raises(s.SolveError) as caught:
        s.fit_gcrs_trust_region(
            gcrs_samples, perturbed, s.TimeScale.UTC, scales, max_nfev=1
        )
    assert caught.value.detail == {"kind": "fit_did_not_converge"}

    with pytest.raises(s.SolveError) as caught:
        s.fit_gcrs_trust_region(gcrs_samples, perturbed, s.TimeScale.UTC, [1.0, 1.0])
    assert caught.value.detail == {
        "kind": "invalid_input",
        "field": "parameter scales",
        "reason": "length mismatch",
    }

    with pytest.raises(s.SolveError) as caught:
        s.position_velocity_gcrs_at_offset(el, float("nan"), s.TimeScale.UTC)
    assert caught.value.detail == {
        "kind": "invalid_input",
        "field": "elapsed seconds",
        "reason": "must be finite",
    }

    with pytest.raises(s.SolveError) as caught:
        fitted.position(
            s.CalendarEpoch(1900, 1, 1, 0, 0, 0.0), s.ReducedOrbitFrame.ECEF
        )
    assert caught.value.detail == {
        "kind": "invalid_input",
        "field": "epoch",
        "reason": "invalid calendar epoch",
    }


def test_empty_integrator_options_keep_the_defaults_of_a_fit(inertial_fit_samples):
    fits = [
        s.fit_inertial_orbit_parameters(
            inertial_fit_samples,
            "G01",
            None,
            s.OrbitParameterFitOptions(
                force_model=s.ForceModelKind.two_body(), integrator_options=options
            ),
        )
        for options in (None, s.IntegratorOptions())
    ]
    for name in ("position_km", "velocity_km_s"):
        given, omitted = (getattr(fit.initial_state, name) for fit in fits)
        assert given.tobytes() == omitted.tobytes()
