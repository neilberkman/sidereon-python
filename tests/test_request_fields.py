"""Request fields of existing calls reach the engine.

Each case passes values that are not the defaults and compares the result
with the engine's own, written by ``scripts/core_goldens`` into the
``api_470_requests`` section, bit for bit.
"""

import json
import math
import os
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

L1_HZ = 1_575_420_000.0
IONEX_FILE = os.path.join(
    CORE_FIXTURES, "ionex", "COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"
)
SP3_2020 = os.path.join(CORE_FIXTURES, "sp3", "GRG0MGXFIN_20201760000_01D_15M_ORB.SP3")
NAV_2020 = os.path.join(CORE_FIXTURES, "nav", "ESBC00DNK_R_20201770000_01D_MN.rnx")
TIER_LABELS = {
    "RankDeficient": "rank_deficient",
    "ZeroRedundancy": "zero_redundancy",
    "Weak": "weak",
    "Nominal": "nominal",
}
STATUS_LABELS = {
    "Valid": "valid",
    "Gap": "gap",
    "BelowElevationCutoff": "below_elevation_cutoff",
    "Error": "error",
}


def _golden(name):
    return core_goldens()["api_470_requests"][name]


def _bits(value):
    return struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def _assert_bits(actual, expected_hex):
    assert _bits(actual) == _bits(hex_to_f64(expected_hex)), (
        float(actual),
        hex_to_f64(expected_hex),
    )


def _assert_array_bits(actual, expected_hexes):
    actual = np.asarray(actual, dtype=np.float64).ravel()
    expected = [hex_to_f64(value) for value in np.asarray(expected_hexes).ravel()]
    assert [_bits(value) for value in actual] == [_bits(value) for value in expected]


def _load_sp3(path):
    with open(path, "rb") as handle:
        return sidereon.load_sp3(handle.read())


def _load_ionex():
    with open(IONEX_FILE, "rb") as handle:
        return sidereon.load_ionex(handle.read())


# --- single IONEX queries take the receiver height ----------------------------


def test_single_ionex_queries_take_the_receiver_height():
    g = _golden("ionex_height")
    ionex = _load_ionex()
    lat, lon, az, el = (
        hex_to_f64(g[key])
        for key in ("lat_deg", "lon_deg", "azimuth_deg", "elevation_deg")
    )
    epoch_s = g["epoch_j2000_s"]
    instant = sidereon.ClockInstant.from_nanos(
        sidereon.TimeScale.UTC, int(g["instant_nanos"])
    )
    hold = sidereon.IonexSlantPolicy().with_coverage(sidereon.IonexCoveragePolicy.HOLD)
    selection = sidereon.select_ionex([ionex], epoch_s)
    for case in g["cases"]:
        height = hex_to_f64(case["height_m"])
        args = (lat, lon, az, el, epoch_s, L1_HZ)
        instant_args = (lat, lon, az, el, instant, L1_HZ)
        _assert_bits(ionex.slant_delay(*args, height_m=height), case["strict_s"])
        _assert_bits(ionex.slant_delay(*args, True, height_m=height), case["hold_s"])
        _assert_bits(
            ionex.slant_delay_with_policy(*args, hold, height_m=height).delay_m,
            case["hold_s"],
        )
        _assert_bits(
            ionex.slant_delay_at_instant(*instant_args, height_m=height),
            case["strict_instant"],
        )
        _assert_bits(
            ionex.slant_delay_at_instant_with_policy(
                *instant_args, hold, height_m=height
            ).delay_m,
            case["hold_instant"],
        )
        _assert_bits(
            sidereon.ionex_slant_delay(ionex, *args, height_m=height), case["strict_s"]
        )
        _assert_bits(
            sidereon.ionex_slant_delay_with_policy(
                ionex, *args, hold, height_m=height
            ).delay_m,
            case["hold_s"],
        )
        _assert_bits(
            sidereon.ionex_slant_delay_at_instant(
                ionex, *instant_args, height_m=height
            ),
            case["strict_instant"],
        )
        _assert_bits(
            sidereon.ionex_slant_delay_at_instant_with_policy(
                ionex, *instant_args, hold, height_m=height
            ).delay_m,
            case["hold_instant"],
        )
        _assert_bits(selection.slant_delay(*args, height_m=height), case["plain_s"])
        _assert_bits(
            selection.slant_delay_at_instant(*instant_args, height_m=height),
            case["plain_instant"],
        )

    sea_level, three_km = g["cases"][0], g["cases"][1]
    _assert_bits(
        ionex.slant_delay(lat, lon, az, el, epoch_s, L1_HZ), sea_level["strict_s"]
    )
    assert hex_to_f64(three_km["strict_s"]) != hex_to_f64(sea_level["strict_s"])
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            ionex.slant_delay(lat, lon, az, el, epoch_s, L1_HZ, height_m=bad)
        with pytest.raises(ValueError):
            selection.slant_delay_at_instant(
                lat, lon, az, el, instant, L1_HZ, height_m=bad
            )


# --- emission media batch: every media correction -----------------------------


def _emission_inputs():
    g = _golden("emission_media")
    sp3 = _load_sp3(SP3_2020)
    epochs = np.full(len(g["satellites"]), hex_to_f64(g["epoch_j2000_s"]))
    receiver = np.asarray([hex_to_f64(v) for v in g["receiver_ecef_m"]])
    met = sidereon.Met(*(hex_to_f64(v) for v in g["met"]))
    mapping = sidereon.MappingModel.vmf1(*(hex_to_f64(v) for v in g["vmf1"]))
    troposphere = sidereon.ObservableTroposphereCorrection(met, mapping)
    return g, sp3, epochs, receiver, troposphere


def _assert_batch(batch, expected):
    assert [status.label for status in batch.statuses] == [
        STATUS_LABELS[status] for status in expected["statuses"]
    ]
    assert batch.element_errors == expected["errors"]
    for row, position in enumerate(expected["positions_ecef_m"]):
        if position is None:
            assert np.isnan(batch.positions_ecef_m[row]).all()
        else:
            _assert_array_bits(batch.positions_ecef_m[row], position)
    for name, values in (
        ("troposphere_delays_m", expected["troposphere_delays_m"]),
        ("ionosphere_slant_delays_m", expected["ionosphere_delays_m"]),
    ):
        actual = getattr(batch, name)
        for row, value in enumerate(values):
            if value is None:
                assert np.isnan(actual[row])
            else:
                _assert_bits(actual[row], value)


def test_emission_media_batch_takes_every_media_correction():
    g, sp3, epochs, receiver, troposphere = _emission_inputs()
    ionex = _load_ionex()
    hold = sidereon.IonexSlantPolicy().with_coverage(sidereon.IonexCoveragePolicy.HOLD)
    corrections = {
        "troposphere_only": None,
        "klobuchar": sidereon.ObservableIonosphereCorrection.klobuchar(
            [hex_to_f64(v) for v in g["klobuchar_alpha"]],
            [hex_to_f64(v) for v in g["klobuchar_beta"]],
        ),
        "nequick_g": sidereon.ObservableIonosphereCorrection.galileo_nequick_g(
            *(hex_to_f64(v) for v in g["nequick"])
        ),
        "ionex_strict": sidereon.ObservableIonosphereCorrection.ionex(ionex),
        "ionex_hold": sidereon.ObservableIonosphereCorrection.ionex(ionex, hold),
    }
    for name, ionosphere in corrections.items():
        batch = sidereon.emission_media_batch_at_j2000_s(
            sp3,
            g["satellites"],
            epochs,
            receiver,
            carrier_hz=hex_to_f64(g["carrier_hz"]),
            troposphere=troposphere,
            min_elevation_rad=0.0,
            ionosphere=ionosphere,
        )
        _assert_batch(batch, g[name])

    legacy = sidereon.emission_media_batch_at_j2000_s(
        sp3,
        g["satellites"],
        epochs,
        receiver,
        carrier_hz=hex_to_f64(g["carrier_hz"]),
        troposphere=troposphere,
        ionex=ionex,
        min_elevation_rad=0.0,
    )
    _assert_batch(legacy, g["ionex_strict"])


def test_emission_media_batch_troposphere_selection_and_refusals():
    g, sp3, epochs, receiver, _ = _emission_inputs()
    standard = sidereon.ObservableTroposphereCorrection()

    def run(**kwargs):
        return sidereon.emission_media_batch_at_j2000_s(
            sp3, g["satellites"], epochs, receiver, min_elevation_rad=0.0, **kwargs
        )

    flag = run(troposphere=True)
    explicit = run(troposphere=standard)
    assert np.array_equal(
        flag.troposphere_delays_m, explicit.troposphere_delays_m, equal_nan=True
    )
    off = run(troposphere=False)
    none = run(troposphere=None)
    omitted = run()
    for batch in (off, none, omitted):
        assert np.array_equal(
            batch.troposphere_delays_m, off.troposphere_delays_m, equal_nan=True
        )
    # A NumPy bool is taken as the bool it is, as the 4.6.0 `bool` parameter
    # took it.
    for value, expected in (
        (np.bool_(True), flag),
        (np.True_, flag),
        (np.bool_(False), off),
        (np.False_, off),
    ):
        batch = run(troposphere=value)
        assert np.array_equal(
            batch.troposphere_delays_m, expected.troposphere_delays_m, equal_nan=True
        )
    assert not np.array_equal(
        flag.troposphere_delays_m, off.troposphere_delays_m, equal_nan=True
    )
    with pytest.raises(TypeError, match="troposphere"):
        run(troposphere="niell")
    with pytest.raises(TypeError, match="troposphere"):
        run(troposphere=1.0)
    ionex = _load_ionex()
    with pytest.raises(ValueError, match="either ionex or ionosphere"):
        run(
            ionex=ionex,
            ionosphere=sidereon.ObservableIonosphereCorrection.ionex(ionex),
        )


# --- SPP validation gates ------------------------------------------------------


def _trace_fixture():
    with open(os.path.join(CORE_FIXTURES, "spp_trace_L0_minimal.json")) as handle:
        return json.load(handle)["fixture"]


def _spp_config(rows=None):
    fixture = _trace_fixture()
    inputs = fixture["inputs"]
    sp3 = _load_sp3(os.path.join(CORE_FIXTURES, "sp3", inputs["sp3_file"]))
    rows = rows if rows is not None else inputs["observations"]
    config = sidereon.SppConfig(
        observations=[
            sidereon.SppObservation(row["sat_id"], hex_to_f64(row["p_meas_m"]))
            if "p_meas_m" in row
            else sidereon.SppObservation(
                row["sat_id"], hex_to_f64(row["pseudorange_m"])
            )
            for row in rows
        ],
        t_rx_j2000_s=hex_to_f64(inputs["t_rx_j2000_s"]),
        t_rx_second_of_day_s=hex_to_f64(inputs["t_rx_sod_s"]),
        day_of_year=hex_to_f64(inputs["doy"]),
        initial_guess=[
            hex_to_f64(value) for value in fixture["frozen"]["initial_guess_x0"]
        ],
        corrections=sidereon.SppCorrections(ionosphere=False, troposphere=False),
        klobuchar=sidereon.SppKlobucharCoeffs(
            alpha=[hex_to_f64(value) for value in inputs["klobuchar_alpha"]],
            beta=[hex_to_f64(value) for value in inputs["klobuchar_beta"]],
        ),
        met=sidereon.SppSurfaceMet(
            pressure_hpa=hex_to_f64(inputs["met"]["pressure_hpa"]),
            temperature_k=hex_to_f64(inputs["met"]["temperature_k"]),
            relative_humidity=hex_to_f64(inputs["met"]["relative_humidity"]),
        ),
    )
    return sp3, config


def _validation_cause(excinfo):
    detail = excinfo.value.detail
    assert detail["family"] == "SolvePolicyError"
    assert detail["kind"] == "validation"
    return detail["cause"]


def test_spp_radius_gates_accept_a_spaceborne_receiver():
    g = _golden("spp_validation")
    sp3, config = _spp_config(g["observations"])

    with pytest.raises(sidereon.SolveError) as refused:
        sidereon.solve_spp(sp3, config)
    cause = _validation_cause(refused)
    assert cause["kind"] == "implausible_position"
    _assert_bits(cause["radius_m"], g["spaceborne_default_radius_m"])

    wide = sidereon.SolutionValidationOptions(max_plausible_radius_m=10_000_000.0)
    for solution in (
        sidereon.solve_spp(sp3, config, max_plausible_radius_m=10_000_000.0),
        sidereon.solve_spp(sp3, config, validation=wide),
        sidereon.solve_spp_batch(
            sp3, [config], parallel=False, max_plausible_radius_m=10_000_000.0
        )[0],
        sidereon.solve_spp_batch(sp3, [config], validation=wide)[0],
    ):
        _assert_array_bits(solution.position, g["spaceborne_position_m"])
        _assert_bits(solution.rx_clock_s, g["spaceborne_rx_clock_s"])
        assert math.sqrt(sum(float(x) ** 2 for x in solution.position)) > 8_378_137.0

    with pytest.raises(sidereon.SolveError) as floor:
        sidereon.solve_spp(
            sp3,
            config,
            min_plausible_radius_m=8_600_000.0,
            max_plausible_radius_m=10_000_000.0,
        )
    cause = _validation_cause(floor)
    assert cause["kind"] == "implausible_position"
    _assert_bits(cause["radius_m"], g["spaceborne_floor_radius_m"])

    # A gate given on its own joins those of `validation`. Stated in both places it
    # has to have one value.
    wide = {"max_plausible_radius_m": 10_000_000.0}
    for stated in ({"max_pdop": 100.0}, wide):
        limits = sidereon.SolutionValidationOptions(**stated)
        solution = sidereon.solve_spp(sp3, config, validation=limits, **wide)
        _assert_array_bits(solution.position, g["spaceborne_position_m"])
    narrow = sidereon.SolutionValidationOptions(max_plausible_radius_m=8_400_000.0)
    with pytest.raises(ValueError, match="^max_plausible_radius_m is stated twice"):
        sidereon.solve_spp(sp3, config, validation=narrow, **wide)


def test_spp_residual_and_option_gates_reach_the_engine():
    g = _golden("spp_validation")
    sp3, config = _spp_config()

    with pytest.raises(sidereon.SolveError) as tight:
        sidereon.solve_spp(sp3, config, max_converged_residual_rms_m=1.0e-9)
    cause = _validation_cause(tight)
    assert cause["kind"] == "no_convergence"
    _assert_bits(cause["residual_rms_m"], g["residual_refusal_rms_m"])

    crossed = {
        "min_plausible_radius_m": 9_000_000.0,
        "max_plausible_radius_m": 8_000_000.0,
    }
    epoch = sidereon.ExactEpoch.from_j2000_seconds(config.t_rx_j2000_s)
    calls = (
        lambda: sidereon.solve_spp(sp3, config, **crossed),
        lambda: sidereon.solve_spp_exact(sp3, config, epoch, **crossed),
        lambda: sidereon.solve_spp_batch(sp3, [config], **crossed),
        lambda: sidereon.solve_spp_batch_exact(sp3, [config], [epoch], **crossed),
        lambda: sidereon.solve_spp(
            sp3, config, validation=sidereon.SolutionValidationOptions(**crossed)
        ),
    )
    for call in calls:
        with pytest.raises(sidereon.SolveError) as refused:
            call()
        cause = _validation_cause(refused)
        assert cause["kind"] == "invalid_options"
        assert cause["field"] == g["crossed_field"]
        assert cause["reason"] == g["crossed_reason"]


# --- troposphere models --------------------------------------------------------


def _profile():
    g = _golden("troposphere")["profile"]
    clamp = sidereon.AltitudeClamp(*(hex_to_f64(v) for v in g["clamp"]))
    return sidereon.ZwdProfile(
        hex_to_f64(g["sea_level_zenith_wet_delay_m"]),
        hex_to_f64(g["wet_scale_height_m"]),
        altitude_clamp=clamp,
    )


def test_zwd_profile_and_vmf1_reach_the_troposphere_calls():
    g = _golden("troposphere")
    profile = _profile()
    model = sidereon.TropoModel.zwd_altitude_scaled(profile)
    pressure, temperature, humidity = (hex_to_f64(v) for v in g["met"])
    for case in g["zenith"]:
        height = hex_to_f64(case["height_m"])
        zwd = sidereon.tropo_zenith_delay(
            0.7, height, pressure, temperature, humidity, model=model
        )
        _assert_array_bits(zwd, case["zwd"])
        default = sidereon.tropo_zenith_delay(
            0.7, height, pressure, temperature, humidity
        )
        _assert_array_bits(default, case["saastamoinen"])
        explicit = sidereon.tropo_zenith_delay(
            0.7,
            height,
            pressure,
            temperature,
            humidity,
            model=sidereon.TropoModel.saastamoinen(),
        )
        _assert_array_bits(explicit, case["saastamoinen"])
        _assert_bits(
            sidereon.zwd_zenith_wet_delay(profile, height), case["zwd_wet_delay_m"]
        )

    epoch_us = g["mapping_epoch_unix_us"]
    vmf1 = sidereon.MappingModel.vmf1(0.001_23, 0.000_57)
    _assert_array_bits(
        sidereon.tropo_mapping_factors(0.3, 0.7, 1_500.0, epoch_us, model=vmf1),
        g["vmf1"],
    )
    _assert_array_bits(
        sidereon.tropo_mapping_factors(0.3, 0.7, 1_500.0, epoch_us), g["niell"]
    )

    options = sidereon.ZwdSlantOptions(
        sidereon.ZwdEpoch(1_710_072_000_000_000_000, 70), profile
    )
    calls = []

    def ecef_to_lla(xyz):
        calls.append(xyz)
        return (4.36, 50.8, 100.0)

    delay = sidereon.tropo_zwd_delay_xyz(
        options,
        [15_000_000.0, 10_000_000.0, 20_000_000.0],
        [4_027_894.0, 307_046.0, 4_919_474.0],
        ecef_to_lla,
    )
    _assert_bits(delay, g["xyz_delay_m"])
    assert calls == [(4_027_894.0, 307_046.0, 4_919_474.0)]

    assert model.kind == "zwd_altitude_scaled"
    assert model.profile == profile
    assert sidereon.TropoModel.saastamoinen().profile is None
    assert options.epoch == sidereon.ZwdEpoch(1_710_072_000_000_000_000, 70)
    assert options.profile == profile
    assert profile.altitude_clamp == sidereon.AltitudeClamp(-200.0, 5_000.0)
    assert sidereon.ZwdProfile() == sidereon.ZwdProfile(
        0.25, 2_000.0, altitude_clamp=sidereon.AltitudeClamp()
    )


def test_troposphere_model_refusals_keep_the_engine_error():
    g = _golden("troposphere")
    bad = sidereon.TropoModel.zwd_altitude_scaled(
        sidereon.ZwdProfile(wet_scale_height_m=0.0)
    )
    with pytest.raises(ValueError) as refused:
        sidereon.tropo_zenith_delay(0.7, 1_500.0, 900.0, 280.0, 0.6, model=bad)
    assert str(refused.value) == g["bad_profile_message"]
    assert refused.value.detail["kind"] == "invalid_input"
    for day in (367, 0, 70_000, -1):
        with pytest.raises(ValueError) as bad_day:
            sidereon.ZwdEpoch(0, day)
        assert str(bad_day.value) == g["bad_day_message"]

    options = sidereon.ZwdSlantOptions(sidereon.ZwdEpoch(0, 70), _profile())
    sat = [15_000_000.0, 10_000_000.0, 20_000_000.0]
    rx = [4_027_894.0, 307_046.0, 4_919_474.0]

    def failing(_xyz):
        raise RuntimeError("no geodetic conversion")

    with pytest.raises(RuntimeError, match="no geodetic conversion"):
        sidereon.tropo_zwd_delay_xyz(options, sat, rx, failing)
    with pytest.raises(ValueError) as out_of_range:
        sidereon.tropo_zwd_delay_xyz(options, sat, rx, lambda _xyz: (4.36, 200.0, 0.0))
    assert out_of_range.value.detail["kind"] == "invalid_input"
    with pytest.raises(TypeError):
        sidereon.tropo_zwd_delay_xyz(options, sat, rx, "not callable")  # type: ignore[arg-type]


def test_slant_delay_validates_inputs_before_the_sub_horizon_zero():
    # The core checks every input first; a sub-horizon elevation is 0.0 only
    # for otherwise valid inputs.
    assert (
        sidereon.tropo_slant_delay(
            math.radians(-5.0),
            0.7,
            0.0,
            0.0,
            1013.25,
            288.15,
            0.5,
            1_710_072_000_000_000,
        )
        == 0.0
    )
    with pytest.raises(ValueError):
        sidereon.tropo_slant_delay(
            math.radians(-5.0),
            math.radians(200.0),
            0.0,
            0.0,
            1013.25,
            288.15,
            0.5,
            1_710_072_000_000_000,
        )
    with pytest.raises(ValueError):
        sidereon.tropo_slant_delay(
            math.radians(-5.0), 0.7, 0.0, 0.0, -10.0, 288.15, 0.5, 1_710_072_000_000_000
        )


# --- explicit integrators and force models -------------------------------------


def _covariance_state():
    return sidereon.CartesianState(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 1.0])


def _labeled_covariance():
    return sidereon.LabeledCovariance6(
        np.diag([1.0e-6, 2.0e-6, 3.0e-6, 1.0e-10, 2.0e-10, 3.0e-10]),
        sidereon.CovarianceFrame.INERTIAL,
    )


def test_covariance_transport_runs_the_selected_integrator():
    g = _golden("covariance_integrator")
    epochs = np.array([0.0, 60.0, 120.0])

    def run(**kwargs):
        eph = sidereon.propagate_covariance(
            _covariance_state(),
            _labeled_covariance(),
            epochs,
            force_model=sidereon.ForceModel.TWO_BODY_J2,
            **kwargs,
        )
        node = eph.nodes[-1]
        return node.state.position_km, node.covariance

    for kwargs in (
        {"integrator": sidereon.Integrator.DP54},
        {"integrator": "dp54"},
        {"method": sidereon.IntegrationMethod.DORMAND_PRINCE_54},
        {"integrator": sidereon.Integrator.DP54, "method": None},
    ):
        position, covariance = run(**kwargs)
        _assert_array_bits(position, g["dp54_position_km"])
        _assert_array_bits(covariance, g["dp54_covariance"])
    position, covariance = run(
        integrator=sidereon.Integrator.DP54, rel_tol=1.0e-10, initial_step_s=10.0
    )
    _assert_array_bits(position, g["tuned_position_km"])
    _assert_array_bits(covariance, g["tuned_covariance"])

    automatic = core_goldens()["orbital_dynamics"]["covariance_transport"]
    for kwargs in (
        {},
        {
            "integrator": sidereon.Integrator.DP54,
            "method": sidereon.IntegrationMethod.AUTOMATIC,
        },
    ):
        position, covariance = run(**kwargs)
        _assert_array_bits(position, g["automatic_position_km"])
        _assert_array_bits(covariance, automatic["covariance"])


TCA_L1 = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993"
TCA_PRIMARY_L2 = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106"
TCA_SECONDARY_L2 = (
    "2 25544  51.6414 100.0000 0003435 262.6267 010.0000 15.54005638121103"
)
TCA_PRIMARY = sidereon.Tle(TCA_L1, TCA_PRIMARY_L2)
TCA_SECONDARY = sidereon.Tle(TCA_L1, TCA_SECONDARY_L2)
TCA_WINDOW = ((2458303.0, 0.30), (2458303.0, 0.40))


def _assert_conjunction(conjunction, expected):
    _assert_bits(
        conjunction.candidate.tca_seconds_since_window_start, expected["tca_s"]
    )
    _assert_bits(conjunction.candidate.miss_distance_km, expected["miss_km"])
    _assert_array_bits(
        [
            conjunction.pc,
            conjunction.miss_km,
            conjunction.sigma_x_km,
            conjunction.sigma_z_km,
        ],
        expected["collision"],
    )


def test_tca_covariance_transport_takes_force_model_and_integrator():
    g = _golden("tca_transport")
    covariance = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])
    custom = sidereon.ForceModelKind.two_body_j2(re_km=6_378.0, j2=1.1e-3)

    def pairwise(**kwargs):
        return sidereon.find_tca_conjunctions_with_propagated_covariance(
            TCA_PRIMARY,
            TCA_SECONDARY,
            covariance,
            covariance,
            *TCA_WINDOW,
            hard_body_radius_km=0.02,
            **kwargs,
        )

    dp54 = pairwise(integrator=sidereon.Integrator.DP54)
    assert len(dp54) == g["dp54_count"]
    _assert_conjunction(dp54[0], g["dp54_first"])
    method = pairwise(integration_method=sidereon.IntegrationMethod.DORMAND_PRINCE_54)
    _assert_conjunction(method[0], g["dp54_first"])

    tuned = {
        "force_model": custom,
        "integrator": sidereon.Integrator.DP54,
        "rel_tol": 1.0e-10,
        "initial_step_s": 10.0,
    }
    found = pairwise(**tuned)
    assert len(found) == g["custom_count"]
    _assert_conjunction(found[0], g["custom_first"])

    hits = sidereon.screen_tca_conjunctions_with_propagated_covariance(
        TCA_PRIMARY,
        covariance,
        [(TCA_SECONDARY, covariance)],
        *TCA_WINDOW,
        miss_distance_threshold_km=3000.0,
        hard_body_radius_km=0.02,
        **tuned,
    )
    assert len(hits) == g["screen_count"]
    _assert_bits(hits[0].conjunction.pc, g["screen_first_pc"])
    assert hits[0].conjunction.sigma_x_km == found[0].sigma_x_km

    with pytest.raises(ValueError, match="mu_km3_s2"):
        pairwise(force_model=custom, mu_km3_s2=398_600.4418)


def test_force_model_kind_two_body_j2_takes_its_constants():
    canonical = sidereon.ForceModelKind.two_body_j2()
    assert canonical.label == "two_body_j2"
    custom = sidereon.ForceModelKind.two_body_j2(398_600.5, re_km=6_378.0, j2=1.1e-3)
    assert custom.label == "two_body_j2"


def test_decay_takes_gravity_and_integrator_settings():
    g = _golden("decay")
    drag = sidereon.DragParameters.from_bc_factor_m2_kg(0.8)
    kwargs = {
        "scan_step_s": 60.0,
        "crossing_tolerance_s": 2.0,
        "max_duration_s": 20_000.0,
        "max_scan_samples": 2_000,
        "force_model": sidereon.ForceModel.TWO_BODY_J2,
        "mu_km3_s2": 398_600.4418,
        "integrator": sidereon.Integrator.DP54,
        "abs_tol": 1.0e-8,
        "rel_tol": 1.0e-10,
        "initial_step_s": 5.0,
        "max_step_s": 30.0,
        "max_steps": 200_000,
    }
    estimate = sidereon.estimate_decay(
        0.0, [6_520.0, 0.0, 0.0], [0.0, 7.8, 0.0], drag, **kwargs
    )
    _assert_bits(estimate.time_to_decay_s, g["time_to_decay_s"])
    _assert_array_bits(estimate.reentry_position_km, g["reentry_position_km"])
    _assert_array_bits(estimate.reentry_velocity_km_s, g["reentry_velocity_km_s"])
    _assert_bits(estimate.reentry_altitude_km, g["reentry_altitude_km"])

    with_context = sidereon.estimate_decay_with_context(
        0.0,
        [6_520.0, 0.0, 0.0],
        [0.0, 7.8, 0.0],
        drag,
        sidereon.PropagationContext(),
        **kwargs,
    )
    _assert_bits(with_context.time_to_decay_s, g["time_to_decay_s"])

    with pytest.raises(ValueError) as refused:
        sidereon.estimate_decay(
            0.0,
            [6_520.0, 0.0, 0.0],
            [0.0, 7.8, 0.0],
            drag,
            **{**kwargs, "rel_tol": -1.0},
        )
    assert refused.value.detail is not None


# --- observable predictions default to light time ------------------------------


def test_observable_predictions_default_to_light_time_and_sagnac():
    g = _golden("predict_default")
    sp3 = _load_sp3(SP3_2020)
    receiver = np.asarray([hex_to_f64(v) for v in g["receiver_ecef_m"]])
    t_rx = hex_to_f64(g["t_rx_j2000_s"])
    sat = g["satellite"]

    observed = sidereon.observe(sp3, sat, receiver, t_rx, L1_HZ)
    _assert_bits(observed.geometric_range_m, g["geometric_range_m"])
    _assert_bits(observed.range_rate_m_s, g["range_rate_m_s"])
    assert observed.transmit_offset_us == g["transmit_offset_us"]
    _assert_array_bits(observed.sat_pos_ecef_m, g["sat_pos_ecef_m"])

    batch = sidereon.observe_batch(
        sp3, [sat], receiver[None, :], np.array([t_rx]), L1_HZ
    )
    _assert_bits(batch[0].geometric_range_m, g["geometric_range_m"])
    predicted = sidereon.predict_batch(
        sp3, [sat], receiver[None, :], np.array([t_rx]), L1_HZ
    )
    _assert_bits(predicted[0].geometric_range_m, g["geometric_range_m"])
    media = sidereon.predict_with_media(sp3, sat, receiver, t_rx, L1_HZ)
    _assert_bits(media.prediction.geometric_range_m, g["geometric_range_m"])
    media_batch = sidereon.predict_batch_with_media(
        sp3, [sat], receiver[None, :], np.array([t_rx]), L1_HZ
    )
    _assert_bits(media_batch[0].prediction.geometric_range_m, g["geometric_range_m"])

    off = sidereon.observe(sp3, sat, receiver, t_rx, L1_HZ, light_time=False)
    _assert_bits(off.geometric_range_m, g["light_time_off_range_m"])
    assert off.transmit_offset_us == g["light_time_off_transmit_offset_us"] == 0

    nav = g["broadcast"]
    broadcast = sidereon.load_rinex_nav(NAV_2020)
    from_nav = sidereon.observe_broadcast(
        broadcast,
        nav["satellite"],
        np.asarray([hex_to_f64(v) for v in nav["receiver_ecef_m"]]),
        hex_to_f64(nav["t_rx_j2000_s"]),
        L1_HZ,
    )
    _assert_bits(from_nav.geometric_range_m, nav["geometric_range_m"])
    assert from_nav.transmit_offset_us == nav["transmit_offset_us"]


# --- requests already assembled as the engine assembles them --------------------


def test_tca_pc_defaults_each_missing_covariance_on_its_own():
    candidate = sidereon.TcaCandidate(
        2458303.0,
        0.25,
        1234.5,
        0.05,
        np.array([0.03, -0.04, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 7.5], dtype=np.float64),
    )
    primary = np.diag([0.01, 0.02, 0.03])
    identity = np.eye(3)
    one_sided = sidereon.tca_collision_probability(
        candidate, 0.01, primary_covariance_km2=primary
    )
    explicit = sidereon.tca_collision_probability(
        candidate,
        0.01,
        primary_covariance_km2=primary,
        secondary_covariance_km2=identity,
    )
    neither = sidereon.tca_collision_probability(candidate, 0.01)
    assert _bits(one_sided.pc) == _bits(explicit.pc)
    assert _bits(one_sided.sigma_x_km) == _bits(explicit.sigma_x_km)
    assert one_sided.pc != neither.pc
    other_side = sidereon.tca_collision_probability(
        candidate, 0.01, secondary_covariance_km2=primary
    )
    assert _bits(other_side.pc) == _bits(
        sidereon.tca_collision_probability(
            candidate,
            0.01,
            primary_covariance_km2=identity,
            secondary_covariance_km2=primary,
        ).pc
    )


def test_static_solve_returns_geodetic_unless_it_is_off():
    sp3, config0 = _spp_config()
    guess = config0.initial_guess[:3]
    epochs = [sidereon.StaticEpoch(config0)]
    options = sidereon.StaticSolveOptions(initial_position_m=guess)
    assert options.with_geodetic is True
    solution = sidereon.solve_static(sp3, epochs, options)
    assert solution.geodetic is not None
    off = sidereon.StaticSolveOptions(initial_position_m=guess, with_geodetic=False)
    without = sidereon.solve_static(sp3, epochs, off)
    assert without.geodetic is None
    assert without.position.tobytes() == solution.position.tobytes()


def test_placement_codes_refuse_one_satellite_named_twice():
    with pytest.raises(ValueError, match="duplicate satellite G01"):
        sidereon.SppPlacementOptions({"G01": 22_000_000.0, "G1": 22_000_100.0})
    single = sidereon.SppPlacementOptions({"G1": 22_000_100.0})
    assert single.pseudoranges_m == {"G01": 22_000_100.0}


# --- orbit fit options ------------------------------------------------------------


def _fit_sp3():
    with open(
        os.path.join(
            os.path.dirname(__file__),
            "fixtures",
            "sp3",
            "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3",
        ),
        "rb",
    ) as handle:
        return sidereon.load_sp3(handle.read())


def _assert_fit(report, expected):
    fit = report.fits[0]
    _assert_bits(fit.fit_rms_3d_m, expected["fit_rms_3d_m"])
    assert fit.iterations == expected["iterations"]
    assert fit.geometry_quality.tier.label == TIER_LABELS[expected["tier"]]
    _assert_bits(report.ledger.per_sat[0][1].rms_3d_m, expected["ledger_rms_3d_m"])


def test_orbit_fit_options_reach_the_engine():
    g = _golden("orbit_fit")
    sp3 = _fit_sp3()

    def options(**kwargs):
        return sidereon.OrbitFitOptions(
            force_model=sidereon.ForceModelKind.two_body(),
            min_ledger_samples=3,
            max_steps=200_000,
            **kwargs,
        )

    _assert_fit(
        sidereon.fit_sp3_ecef_precise_orbit(sp3, "G01", options()), g["default"]
    )
    _assert_fit(
        sidereon.fit_sp3_ecef_precise_orbit(sp3, "G01", options(gtol=1.0e-10)),
        g["gtol"],
    )
    _assert_fit(
        sidereon.fit_sp3_ecef_precise_orbit(
            sp3,
            "G01",
            options(method=sidereon.IntegrationMethod.DORMAND_PRINCE_54),
        ),
        g["dp54"],
    )
    thresholds = sidereon.GeometryQualityThresholds(cond_cutoff=10.0, gdop_cutoff=0.5)
    _assert_fit(
        sidereon.fit_sp3_ecef_precise_orbit(
            sp3, "G01", options(geometry_thresholds=thresholds)
        ),
        g["thresholds"],
    )

    de = sidereon.DeEphemeris.load(
        os.path.join(CORE_FIXTURES, "bodies", "de440", "lnxp1990.440")
    )
    context = sidereon.PropagationContext().with_de_ephemeris(de)
    phase_a = sidereon.OrbitFitOptions(
        force_model=sidereon.ForceModelKind.earth_phase_a(),
        min_ledger_samples=3,
        max_steps=200_000,
        propagation_context=context,
    )
    with pytest.raises(Exception) as refused:
        sidereon.fit_sp3_ecef_precise_orbit(sp3, "G01", phase_a)
    assert g["context_error"] in str(refused.value)

    tuned = options(
        gtol=1.0e-10,
        ftol=1.0e-11,
        xtol=1.0e-9,
        max_nfev=40,
        method=sidereon.IntegrationMethod.DORMAND_PRINCE_54,
        geometry_thresholds=thresholds,
    )
    assert (tuned.gtol, tuned.ftol, tuned.xtol, tuned.max_nfev) == (
        1.0e-10,
        1.0e-11,
        1.0e-9,
        40,
    )
    assert tuned.method == sidereon.IntegrationMethod.DORMAND_PRINCE_54
    assert tuned.geometry_thresholds == thresholds
    assert options().method == sidereon.IntegrationMethod.AUTOMATIC
    assert options().gtol == 1.0e-12 and options().max_nfev == 500


def test_rinex_spp_options_keep_the_satellite_allow_list():
    obs = sidereon.load_rinex_obs(
        os.path.join(
            os.path.dirname(__file__),
            "fixtures",
            "obs",
            "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx",
        )
    )
    nav = sidereon.load_rinex_nav(NAV_2020)
    policy = sidereon.SignalPolicy([(sidereon.GnssSystem.GPS, ["C1C"])])
    every = sidereon.spp_inputs_from_rinex_obs(
        nav, obs, sidereon.RinexSppOptions(obs, signal_policy=policy)
    )
    kept = sorted(every[0].satellites)[:5]
    allowed = sidereon.spp_inputs_from_rinex_obs(
        nav,
        obs,
        sidereon.RinexSppOptions(obs, signal_policy=policy, satellites=kept),
    )
    assert allowed[0].satellites == [sat for sat in every[0].satellites if sat in kept]
    assert len(allowed[0].satellites) < len(every[0].satellites)


def test_cuc_p_field_takes_and_checks_the_agency_reserved_bits():
    field = sidereon.CcsdsCucPField(False, 4, 3, agency_reserved_bits=3)
    assert field.agency_reserved_bits == 3
    parsed, _ = sidereon.CcsdsCucPField.from_bytes(field.to_bytes())
    assert parsed == field
    assert parsed.agency_reserved_bits == 3
    with pytest.raises(sidereon.CcsdsTimeError) as refused:
        sidereon.CcsdsCucPField(False, 4, 3, agency_reserved_bits=4)
    assert refused.value.detail["field"] == "agency_reserved_bits"
    assert sidereon.TimeScale.TCG.abbrev == "TCG"
    assert sidereon.TimeScale.TCB.abbrev == "TCB"


# --- inertial filter IMU error model -------------------------------------------

WGS84_A_M = 6_378_137.0


def _hex_matrix(values):
    return np.array([hex_to_f64(value) for value in values]).reshape(3, 3)


def _run_imu_model_filter(**config_kwargs):
    state = sidereon.InsFilterState.from_diagonal(
        sidereon.NavState(0.0, [WGS84_A_M, 0.0, 0.0], [0.0, 0.0, 0.0]),
        sidereon.ErrorStateLayout.FIFTEEN,
        [1.0] * 15,
    )
    config = sidereon.InertialFilterConfig(sidereon.ImuSpec.mems(), **config_kwargs)
    filter_ = sidereon.InertialFilter.with_config(state, config)
    for t_j2000_s in (0.1, 0.2, 0.3, 0.4):
        filter_.propagate(
            sidereon.ImuSample.rate(
                t_j2000_s, [9.79, 0.02, -0.01], [1.0e-3, -2.0e-3, 5.0e-4]
            )
        )
    fix = sidereon.GnssFixMeasurement.position_velocity(
        0.4,
        [WGS84_A_M + 1.0, 2.0, -3.0],
        [0.4, -0.2, 0.1],
        np.eye(6, dtype=np.float64),
        8,
    )
    return filter_.update_loose(fix), filter_.state


def _assert_filter_matches(update, state, expected):
    assert update.applied is expected["applied"]
    assert update.rows == expected["rows"]
    _assert_bits(update.nis, expected["nis"])
    nominal = state.nominal
    _assert_array_bits(nominal.position_ecef_m, expected["position_ecef_m"])
    _assert_array_bits(nominal.velocity_ecef_mps, expected["velocity_ecef_mps"])
    _assert_array_bits(nominal.attitude_body_to_ecef, expected["attitude_body_to_ecef"])
    _assert_array_bits(nominal.accel_bias_mps2, expected["accel_bias_mps2"])
    _assert_array_bits(nominal.gyro_bias_rps, expected["gyro_bias_rps"])
    _assert_array_bits(np.diag(state.covariance), expected["covariance_diagonal"])


def test_inertial_filter_config_takes_the_imu_error_model():
    g = _golden("imu_model")
    model = sidereon.ImuErrorModel(
        bias=sidereon.ImuBias(
            accel_mps2=[hex_to_f64(value) for value in g["bias_accel_mps2"]],
            gyro_rps=[hex_to_f64(value) for value in g["bias_gyro_rps"]],
        ),
        calibration=sidereon.ImuCalibration(
            accel_scale_misalignment=_hex_matrix(g["accel_scale_misalignment"]),
            gyro_scale_misalignment=_hex_matrix(g["gyro_scale_misalignment"]),
        ),
    )
    config = sidereon.InertialFilterConfig(sidereon.ImuSpec.mems(), imu_model=model)
    _assert_array_bits(config.imu_model.bias.accel_mps2, g["bias_accel_mps2"])
    _assert_array_bits(config.imu_model.bias.gyro_rps, g["bias_gyro_rps"])
    _assert_array_bits(
        config.imu_model.calibration.accel_scale_misalignment,
        g["accel_scale_misalignment"],
    )
    _assert_array_bits(
        config.imu_model.calibration.gyro_scale_misalignment,
        g["gyro_scale_misalignment"],
    )

    update, state = _run_imu_model_filter(imu_model=model)
    _assert_filter_matches(update, state, g["calibrated"])

    # Omitted or given as the default model, the filter runs the zero bias and
    # identity calibration, as the engine's `InertialFilterConfig::new` does.
    omitted = sidereon.InertialFilterConfig(sidereon.ImuSpec.mems())
    assert list(omitted.imu_model.bias.accel_mps2) == [0.0, 0.0, 0.0]
    assert list(omitted.imu_model.bias.gyro_rps) == [0.0, 0.0, 0.0]
    assert np.array_equal(
        omitted.imu_model.calibration.accel_scale_misalignment, np.zeros((3, 3))
    )
    for kwargs in ({}, {"imu_model": sidereon.ImuErrorModel()}):
        default_update, default_state = _run_imu_model_filter(**kwargs)
        _assert_filter_matches(default_update, default_state, g["default"])
    assert g["calibrated"]["position_ecef_m"] != g["default"]["position_ecef_m"]

    with pytest.raises(TypeError):
        sidereon.InertialFilterConfig(sidereon.ImuSpec.mems(), imu_model=model.bias)


# --- SP3 continuity explicit speed bound ---------------------------------------

SP3_DAILY = os.path.join(CORE_FIXTURES, "sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3")


def test_sp3_continuity_takes_an_explicit_speed_bound():
    g = _golden("continuity_speed_bound")
    product = _load_sp3(SP3_DAILY)
    bound_m_s = hex_to_f64(g["bound_m_s"])
    speed_only = {"residual_tolerance_m": None, "orbit_residual_tolerance": None}
    from_s, through_s = (hex_to_f64(value) for value in g["window"])

    report = product.check_continuity(max_speed_m_s=bound_m_s, **speed_only)
    assert report["pairs_checked"] == g["pairs_checked"]
    assert [defect["kind"] for defect in report["defects"]] == ["speed_bound"] * len(
        g["defects"]
    )
    for defect, expected in zip(report["defects"], g["defects"]):
        assert defect["satellite"] == expected["satellite"]
        _assert_bits(defect["from_j2000_s"], expected["from_j2000_s"])
        _assert_bits(defect["to_j2000_s"], expected["to_j2000_s"])
        _assert_bits(defect["magnitude"], expected["implied_speed_m_s"])
        _assert_bits(defect["implied_speed_m_s"], expected["implied_speed_m_s"])
        _assert_bits(defect["bound"], expected["bound_m_s"])
        _assert_bits(defect["bound_m_s"], expected["bound_m_s"])
    every_pair = product.check_continuity(max_speed_m_s=0.0, **speed_only)
    assert len(every_pair["defects"]) == g["every_pair_defects"]

    # The bound changes the window verdict: the class bound flags no pair.
    explicit = product.continuity_verdict(
        from_s, through_s, max_speed_m_s=bound_m_s, **speed_only
    )
    class_bound = product.continuity_verdict(from_s, through_s, **speed_only)
    assert explicit["decision"] == g["explicit_decision"] == "refuse"
    assert class_bound["decision"] == g["class_decision"] == "accept"
    assert class_bound == product.continuity_verdict(
        from_s, through_s, orbit_class="meo_gnss", **speed_only
    )

    options = sidereon.Sp3ContinuityOptions(max_speed_m_s=bound_m_s, **speed_only)
    assert options.orbit_class is None
    assert _bits(options.max_speed_m_s) == _bits(bound_m_s)
    assert repr(options).startswith("Sp3ContinuityOptions(max_speed_m_s=")
    default = sidereon.Sp3ContinuityOptions()
    assert default.orbit_class == "meo_gnss"
    assert default.max_speed_m_s is None
    assert repr(default) == (
        'Sp3ContinuityOptions(orbit_class=Some("meo_gnss"), '
        "residual_tolerance_m=None, gap_threshold_factor=None)"
    )

    # An explicit bound and any orbit_class argument, None included, are refused.
    for orbit_class in ("meo_gnss", "leo", None):
        with pytest.raises(ValueError, match="either orbit_class or max_speed_m_s"):
            product.check_continuity(orbit_class=orbit_class, max_speed_m_s=1500.0)
        with pytest.raises(ValueError, match="either orbit_class or max_speed_m_s"):
            product.continuity_verdict(
                from_s, through_s, orbit_class=orbit_class, max_speed_m_s=1500.0
            )
        with pytest.raises(ValueError, match="either orbit_class or max_speed_m_s"):
            sidereon.Sp3ContinuityOptions(orbit_class=orbit_class, max_speed_m_s=1500.0)

    # A bound that is not finite, or is negative, is the engine's typed error.
    calls = (
        lambda bound: product.check_continuity(max_speed_m_s=bound),
        lambda bound: product.continuity_verdict(
            from_s, through_s, max_speed_m_s=bound
        ),
        lambda bound: sidereon.Sp3ContinuityOptions(max_speed_m_s=bound),
    )
    for label, value in (
        ("nan", math.nan),
        ("infinity", math.inf),
        ("negative", -1.0),
    ):
        expected = g["refusals"][label]
        for call in calls:
            with pytest.raises(ValueError) as excinfo:
                call(value)
            error = excinfo.value
            assert str(error) == expected["message"]
            assert error.kind == "continuity_options"
            assert error.field == expected["field"] == "speed_bound"
            assert error.value == expected["value"]
            assert error.reason == expected["reason"]


@pytest.mark.parametrize(
    "force_model",
    [
        "earth_phase_a",
        sidereon.ForceModelKind.earth_phase_a(),
        sidereon.ForceModelKind.two_body(),
    ],
)
def test_propagate_state_refuses_mu_beside_a_model_with_its_own(force_model):
    def propagate(**settings):
        return sidereon.propagate_state(
            0.0,
            np.array([7000.0, 0.0, 0.0]),
            np.array([0.0, 7.5, 1.0]),
            np.array([0.0, 60.0]),
            **settings,
        )

    with pytest.raises(ValueError, match="mu_km3_s2 may only be used with"):
        propagate(force_model=force_model, mu_km3_s2=398_600.4418)
    propagate(force_model=force_model)
    propagate(force_model=sidereon.ForceModel.TWO_BODY, mu_km3_s2=398_600.4418)
