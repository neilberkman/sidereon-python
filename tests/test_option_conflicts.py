"""An option that the chosen mode leaves out is refused by its name."""

from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from sidereon import data
from test_rtk import (
    WTZR_MARKER_M,
    WTZR_OBS,
    WTZR_WTZZ_SP3,
    WTZZ_OBS,
    _core_fixture,
    _wettzell_rinex_inputs,
)
from test_tle_fit import _samples

ROBUST = s.Loss.HUBER


def _refused(name, call):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        call()


def _line(**options):
    a = np.array([[1.0, x] for x in range(5)])
    return {"kind": "linear", "x0": [0.0, 0.0], "a": a, "b": a @ [1.0, 2.0], **options}


def test_a_loss_scale_belongs_to_a_loss_that_has_one():
    for solve in (s.least_squares, s.least_squares_drop_one):
        _refused("f_scale", lambda solve=solve: solve(**_line(f_scale=2.0)))
        solve(**_line(f_scale=1.0))
        solve(**_line(f_scale=2.0, loss="huber"))
    _refused("f_scale_m", lambda: s.TrajectoryFitOptions(f_scale_m=0.01))
    assert s.TrajectoryFitOptions(f_scale_m=1.0).f_scale_m == 1.0
    assert s.TrajectoryFitOptions(loss=ROBUST, f_scale_m=0.01).f_scale_m == 0.01
    _refused("f_scale_s", lambda: s.SourceLocateOptions(f_scale_s=1e-6))
    assert s.SourceLocateOptions(f_scale_s=1.0).f_scale_s == 1.0
    assert s.SourceLocateOptions(loss=ROBUST, f_scale_s=1e-6).f_scale_s == 1e-6
    _refused("f_scale", lambda: s.fit_tle(_samples(), f_scale=2.0))
    s.fit_tle(_samples(), fit_bstar=False, f_scale=1.0)
    s.fit_tle(_samples(), fit_bstar=False, f_scale=2.0, loss=ROBUST)


def test_a_velocity_weight_belongs_to_a_fit_with_velocities():
    options = {"fit_bstar": False, "velocity_weight_s": 500.0}
    _refused(
        "velocity_weight_s",
        lambda: s.fit_tle(_samples(), use_velocity=False, **options),
    )
    s.fit_tle(_samples(), **options)


WEATHER = {"pressure_hpa": 900.0, "temperature_k": 300.0, "relative_humidity": 0.1}


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("estimate_ztd", True),
        ("estimate_tropo_gradients", True),
        ("pressure_hpa", WEATHER),
        ("vmf1_samples", [(60_000.0, 0.001, 0.0005)]),
    ],
)
def test_troposphere_options_belong_to_an_enabled_troposphere(name, value):
    options = value if name == "pressure_hpa" else {name: value}
    _refused(name, lambda: s.PppTroposphereOptions(**options))
    s.PppTroposphereOptions(enabled=True, **options)
    default = False if name.startswith("estimate") else None
    s.PppTroposphereOptions(**dict.fromkeys(options, default))
    # A stated False switches the model off and leaves its data in place; an
    # estimate still contradicts it.
    if name.startswith("estimate"):
        _refused(name, lambda: s.PppTroposphereOptions(False, **options))
    else:
        assert not s.PppTroposphereOptions(False, **options).enabled


@pytest.mark.parametrize(
    "build",
    [
        s.SppSurfaceMet,
        lambda **values: s.PppTroposphereOptions(True, **values),
        lambda **values: s.PppAutoInitOptions(spp_troposphere=True, **values),
    ],
)
def test_the_three_surface_values_are_stated_together(build):
    for left_out in WEATHER:
        values = {name: v for name, v in WEATHER.items() if name != left_out}
        for partial in (values, {**values, left_out: None}, {left_out: 0.5}):
            with pytest.raises(ValueError, match="have to be stated together$"):
                build(**partial)
    # Zeros are values, and no weather has them.
    for zero in (0, 0.0, -0.0):
        with pytest.raises(ValueError, match="have to be positive"):
            build(**dict.fromkeys(WEATHER, zero))
    build(**WEATHER)
    build(**dict.fromkeys(WEATHER))


def test_surface_weather_that_is_not_stated_reads_as_none():
    met = s.SppSurfaceMet()
    assert met.pressure_hpa is None
    assert met.temperature_k is None
    assert met.relative_humidity is None
    assert repr(met) == "SppSurfaceMet()"
    # The standard atmosphere at sea level is weather like any other.
    sea_level = s.SppSurfaceMet(1013.25, 288.15, 0.5)
    assert sea_level.pressure_hpa == 1013.25
    assert sea_level.temperature_k == 288.15
    assert sea_level.relative_humidity == 0.5
    _refused("met", lambda: _spp_config(met=sea_level, troposphere_model=RTKLIB))


COEFFS = s.SppKlobucharCoeffs(alpha=[1e-8, 0.0, 0.0, 0.0], beta=[9e4, 0.0, 0.0, 0.0])
NIELL = s.TroposphereModel.SAASTAMOINEN_NIELL
RTKLIB = s.TroposphereModel.RTKLIB
CONFIG_DATA = [
    ("ionosphere", "klobuchar", COEFFS),
    ("ionosphere", "beidou_klobuchar", COEFFS),
    ("ionosphere", "galileo_nequick", s.GalileoNequickCoeffs(100.0, 0.1, 0.01)),
    ("troposphere", "met", s.SppSurfaceMet(**WEATHER)),
    ("troposphere", "troposphere_model", RTKLIB),
]


def _spp_config(corrections=None, **options):
    guess = [6_378_137.0, 0.0, 0.0, 0.0]
    return s.SppConfig([], 0.0, 0.0, 1.0, guess, corrections=corrections, **options)


@pytest.mark.parametrize(("switch", "name", "value"), CONFIG_DATA)
def test_correction_data_need_no_stated_switch(switch, name, value):
    other = "troposphere" if switch == "ionosphere" else "ionosphere"
    for corrections in (
        None,
        s.SppCorrections(),
        s.SppCorrections(**{switch: None}),
        s.SppCorrections(**{other: False}),
        s.SppCorrections(**{switch: True}),
        s.SppCorrections(**{switch: False}),
    ):
        _spp_config(corrections, **{name: value})


def test_a_correction_switch_that_is_left_out_is_on():
    for ionosphere, troposphere in SWITCHES:
        corrections = s.SppCorrections(ionosphere, troposphere)
        assert corrections.ionosphere is (ionosphere is not False)
        assert corrections.troposphere is (troposphere is not False)
    assert repr(s.SppCorrections()) == (
        "SppCorrections(ionosphere=true, troposphere=true)"
    )


@pytest.mark.parametrize("left_out", ["ionosphere", "troposphere", "both", "all"])
def test_a_left_out_switch_solves_like_a_stated_one(left_out):
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    sp3 = s.load_sp3(
        _core_fixture("sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"),
    )
    obs = s.load_rinex_obs(
        _core_fixture("obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx")
    )
    corrections = {
        "ionosphere": s.SppCorrections(troposphere=True),
        "troposphere": s.SppCorrections(ionosphere=True),
        "both": s.SppCorrections(),
        "all": None,
    }[left_out]
    on = s.SppCorrections(ionosphere=True, troposphere=True)
    off = s.SppCorrections(ionosphere=False, troposphere=False)

    def rinex(corrections):
        options = s.RinexSppOptions(obs, corrections=corrections)
        return s.solve_spp_from_rinex_obs(nav, obs, options)[0].solution

    rows = s.spp_inputs_from_rinex_obs(nav, obs, s.RinexSppOptions(obs))[0].inputs

    def config(corrections):
        return s.SppConfig(
            [row for row in rows.observations if row.satellite_id[0] == "G"],
            rows.t_rx_j2000_s,
            rows.t_rx_second_of_day_s,
            rows.day_of_year,
            rows.initial_guess,
            corrections=corrections,
            klobuchar=COEFFS,
        )

    for solve in (
        rinex,
        lambda c: s.solve_spp(sp3, config(c)),
        lambda c: s.solve_spp_batch(sp3, [config(c)])[0],
        lambda c: s.solve_broadcast(nav, config(c)),
        lambda c: s.solve_with_fallback([sp3], nav, config(c)).solution,
        lambda c: s.solve_static(nav, [s.StaticEpoch(config(c))]),
        lambda c: s.qc_fde(sp3, config(c)),
    ):
        position = np.asarray(solve(corrections).position)
        np.testing.assert_array_equal(position, np.asarray(solve(on).position))
        assert np.linalg.norm(position - np.asarray(solve(off).position)) > 1.0


def test_an_ionosphere_free_code_takes_no_ionosphere_correction():
    code = {"pseudorange_code": s.PseudorangeCode.IONOSPHERE_FREE}
    for corrections in (
        None,
        s.SppCorrections(),
        s.SppCorrections(troposphere=True),
        s.SppCorrections(ionosphere=True),
    ):
        with pytest.raises(ValueError, match="ionosphere=False"):
            _spp_config(corrections, **code)
    _spp_config(s.SppCorrections(ionosphere=False), **code)


@pytest.mark.parametrize(
    ("switch", "name", "value"),
    [
        ("ionosphere", "galileo_ionosphere", s.GalileoIonosphereModel.NEQUICK_G),
        *CONFIG_DATA[-2:],
    ],
)
def test_assembly_options_need_no_stated_switch(switch, name, value):
    policy = s.SignalPolicy.default_for(3.05)

    def options(corrections, **data):
        return s.RinexSppOptions(signal_policy=policy, corrections=corrections, **data)

    states = (None, s.SppCorrections(), s.SppCorrections(**{switch: False}))
    for corrections in states:
        options(corrections, **{name: value})
        if name == "galileo_ionosphere":
            changed = options(corrections).with_galileo_ionosphere(value)
            assert changed.galileo_ionosphere == value


def test_a_nequick_g_arithmetic_needs_a_solve_that_evaluates_nequick_g():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    fast = {"nequick_g_arithmetic": s.NequickGArithmetic.FAST}
    robust = s.SppRobustConfig()

    def static(config, **options):
        return s.solve_static(sp3, [s.StaticEpoch(config)], **options)

    def rinex(config, **options):
        obs = _short_obs(WTZR_OBS)
        assembly = s.RinexSppOptions(obs, corrections=config)
        return s.solve_spp_from_rinex_obs(sp3, obs, assembly, **options)

    epoch = s.ExactEpoch.from_j2000_seconds(0.0)
    navigation = [
        lambda c, **o: s.solve_broadcast(nav, c, **o),
        lambda c, **o: s.solve_with_fallback([sp3], nav, c, **o),
        lambda c, **o: s.qc_fde_broadcast(nav, c, **o),
        lambda c, **o: s.fde_broadcast(nav, c, **o),
    ]
    solves = [
        *navigation,
        lambda c, **o: s.solve_spp(sp3, c, **o),
        lambda c, **o: s.solve_spp_exact(sp3, c, epoch, **o),
        lambda c, **o: s.solve_spp_batch(sp3, [c], **o),
        lambda c, **o: s.solve_spp_batch_exact(sp3, [c], [epoch], **o),
        lambda c, **o: s.solve_with_placement_pseudoranges(
            sp3, c, s.SppPlacementOptions({}), **o
        ),
        lambda c, **o: s.solve_spp_with_doppler_velocity(sp3, c, [], **o),
        lambda c, **o: s.qc_fde(sp3, c, **o),
        lambda c, **o: s.solve_spp_robust_fde(sp3, c, robust, **o),
        static,
    ]
    gps = {"galileo_nequick": s.GalileoIonosphereModel.GPS_KLOBUCHAR}
    for solve in solves:
        # Corrected, but not with NeQuick-G. A navigation product may have the
        # coefficients for it.
        for corrections in (None, s.SppCorrections(ionosphere=True)):
            for galileo in (gps,) if solve in navigation else (gps, {}):
                with pytest.raises(
                    ValueError, match="corrects the ionosphere with NeQuick-G"
                ):
                    solve(_spp_config(corrections, **galileo), **fast)
        # The empty config fails in the solve, not in the check.
        for config, options in (
            *([(_spp_config(), fast)] if solve in navigation else []),
            (_spp_config(s.SppCorrections(ionosphere=False)), fast),
            (_spp_config(), {"nequick_g_arithmetic": s.NequickGArithmetic.EXACT}),
        ):
            with pytest.raises(Exception) as caught:
                solve(config, **options)
            assert "nequick_g_arithmetic" not in str(caught.value)
    _refused("nequick_g_arithmetic", lambda: rinex(s.SppCorrections(), **fast))
    rinex(s.SppCorrections(ionosphere=False), **fast)

    # One epoch that corrects the ionosphere is enough.
    corrected = s.SppCorrections(ionosphere=True)
    coefficients = s.GalileoNequickCoeffs(100.0, 0.1, 0.01)
    mixed = [_spp_config(), _spp_config(corrected, galileo_nequick=coefficients)]
    with pytest.raises(s.SolveError):
        s.solve_spp_batch(sp3, mixed, **fast)


SWITCHES = [(i, t) for i in (None, False, True) for t in (None, False, True)]


@pytest.mark.parametrize("switches", ["default", *SWITCHES])
def test_every_solve_takes_the_assembled_epochs_unchanged(switches):
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    sp3 = s.load_sp3(
        _core_fixture("sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"),
    )
    obs = s.load_rinex_obs(
        _core_fixture("obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx")
    )
    options = {}
    if switches != "default":
        ionosphere, troposphere = switches
        options["corrections"] = s.SppCorrections(ionosphere, troposphere)
        if ionosphere is not None:
            options["galileo_ionosphere"] = s.GalileoIonosphereModel.NEQUICK_G
        if troposphere is not None:
            options["met"] = s.SppSurfaceMet(900.0, 300.0, 0.1)
            options["troposphere_model"] = NIELL

    def assemble(**kept):
        assembly = s.RinexSppOptions(obs, **options, **kept)
        return s.spp_inputs_from_rinex_obs(nav, obs, assembly)[0]

    seen = assemble().satellites
    satellites = [
        satellite
        for system in "GE"
        for satellite in [name for name in seen if name[0] == system][:6]
    ]
    config = assemble(satellites=satellites).inputs
    codes = {row.satellite_id: row.pseudorange_m for row in config.observations}
    _solve_with_every_function(nav, sp3, config, codes)


def _msm_fields(pseudorange_m):
    """The whole, rough and fine range of an MSM4 cell."""
    milliseconds = pseudorange_m / (299_792_458.0 / 1000.0)
    rough = round(milliseconds * 1024.0)
    return rough // 1024, rough % 1024, round((milliseconds - rough / 1024.0) * 2**24)


def _solve_with_every_function(nav, sp3, config, codes):
    epoch = s.ExactEpoch.from_j2000_seconds(config.t_rx_j2000_s)
    for solve in (
        lambda: s.solve_spp(sp3, config),
        lambda: s.solve_spp_exact(sp3, config, epoch),
        lambda: s.solve_spp_batch(sp3, [config]),
        lambda: s.solve_spp_batch_exact(sp3, [config], [epoch]),
        lambda: s.solve_with_placement_pseudoranges(
            sp3, config, s.SppPlacementOptions(codes)
        ),
        lambda: s.solve_broadcast(nav, config),
        lambda: s.solve_with_fallback([sp3], nav, config),
        lambda: s.solve_spp_with_doppler_velocity(sp3, config, []),
        lambda: s.qc_fde(sp3, config),
        lambda: s.qc_fde_broadcast(nav, config),
        lambda: s.fde_broadcast(nav, config),
        lambda: s.solve_spp_robust_fde(sp3, config, s.SppRobustConfig()),
        lambda: s.solve_static(nav, [s.StaticEpoch(config)]),
        lambda: s.dgnss_solve(
            sp3, config.initial_guess[:3], [*codes.items()], [*codes.items()], config
        ),
    ):
        assert solve()


@pytest.mark.parametrize("switches", ["default", *SWITCHES])
def test_every_solve_takes_the_epochs_of_rtcm_messages_unchanged(switches):
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    sp3 = s.load_sp3(
        _core_fixture("sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"),
    )
    obs = s.load_rinex_obs(
        _core_fixture("obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx")
    )
    received = s.spp_inputs_from_rinex_obs(nav, obs, s.RinexSppOptions(obs))[0]
    galileo = {
        row.satellite_id: row.pseudorange_m
        for row in received.inputs.observations
        if row.satellite_id[0] == "E"
    }
    cells = {int(name[1:]): _msm_fields(code) for name, code in galileo.items()}
    message = s.RtcmMsmMessage(
        1094,
        "E",
        "msm4",
        s.RtcmMsmHeader(1, 345_600_000, False, 0, 0, 0, 0, False, 0),
        [s.RtcmMsmSatellite(prn, ms, mod1) for prn, (ms, mod1, _) in cells.items()],
        [
            s.RtcmMsmSignal(prn, 2, fine, None, 5, False, 45)
            for prn, (_, _, fine) in cells.items()
        ],
    )
    options = {}
    if switches != "default":
        ionosphere, troposphere = switches
        options["corrections"] = s.SppCorrections(ionosphere, troposphere)
        if ionosphere is not None:
            options["galileo_ionosphere"] = s.GalileoIonosphereModel.NEQUICK_G
        if troposphere is not None:
            options["met"] = s.SppSurfaceMet(900.0, 300.0, 0.1)
            options["troposphere_model"] = NIELL
    assembly = s.RinexSppOptions(
        signal_policy=s.SignalPolicy.default_for(3.05),
        initial_guess=received.inputs.initial_guess,
        **options,
    )
    time = received.inputs.t_rx_j2000_s, s.ObsEpochTime(2020, 6, 25)
    (row,) = s.spp_inputs_from_rtcm_msm(nav, [message], assembly, lambda *_: time)
    config = row.inputs
    codes = {row.satellite_id: row.pseudorange_m for row in config.observations}
    assert codes.keys() == galileo.keys()
    for name, code in codes.items():
        assert code == pytest.approx(galileo[name], abs=0.02)
    _solve_with_every_function(nav, sp3, config, codes)


@pytest.mark.parametrize(
    "build",
    [
        lambda **options: s.SppConfig([], 0.0, 0.0, 1.0, [0.0] * 4, **options),
        lambda **options: s.RinexSppOptions(
            signal_policy=s.SignalPolicy.default_for(3.05), **options
        ),
    ],
)
def test_surface_weather_needs_a_model_that_reads_it(build):
    met = s.SppSurfaceMet(900.0, 300.0, 0.1)
    on, off = (s.SppCorrections(troposphere=state) for state in (True, False))
    rtklib = {"troposphere_model": RTKLIB}
    with pytest.raises(ValueError, match="^met is not used: .* RTKLIB"):
        build(corrections=on, met=met, **rtklib)
    build(corrections=off, met=met, **rtklib)
    build(corrections=on, met=s.SppSurfaceMet(), **rtklib)
    build(corrections=on, met=met, troposphere_model=NIELL)
    # The default model reads the weather.
    build(corrections=on, met=met)


def test_a_static_solve_reads_the_weather_of_its_epochs():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    met = s.SppSurfaceMet(900.0, 300.0, 0.1)
    config = s.SppConfig(
        [],
        0.0,
        0.0,
        1.0,
        [0.0] * 4,
        corrections=s.SppCorrections(troposphere=True),
        met=met,
    )
    epochs = [s.StaticEpoch(config)]
    options = s.StaticSolveOptions(troposphere_model=RTKLIB)
    with pytest.raises(ValueError, match="^epoch 0: met is not used: .* RTKLIB"):
        s.solve_static(sp3, epochs, options)
    for accepted in (None, s.StaticSolveOptions(troposphere_model=NIELL)):
        with pytest.raises(s.SolveError):
            s.solve_static(sp3, epochs, accepted)


def test_an_initial_clock_needs_an_initial_position():
    with pytest.raises(ValueError, match="^initial_guess_clock_m applies only with"):
        s.PppAutoInitOptions(initial_guess_clock_m=4.0)
    s.PppAutoInitOptions(initial_guess_clock_m=0.0)
    s.PppAutoInitOptions(
        initial_guess_clock_m=4.0, initial_guess_position_m=[1.0, 2.0, 3.0]
    )


def test_the_carrier_to_noise_scale_reaches_entries_in_the_elevation_model():
    entries = [s.WeightEntry("G01", 30.0, 40.0), s.WeightEntry("G02", 30.0)]
    options = s.PseudorangeVarianceOptions(cn0_scale_m2=2500.0)
    _, scaled = s.sigmas(entries, options)
    _, default = s.sigmas(entries)
    np.testing.assert_allclose(scaled, [0.8367, 0.6708], atol=1e-4)
    np.testing.assert_allclose(default, [0.6709, 0.6708], atol=1e-4)
    _, weights = s.weight_vector(entries, options)
    np.testing.assert_allclose(weights, 1.0 / scaled**2)


def test_a_carrier_to_noise_scale_that_nothing_reads_is_refused():
    options = s.PseudorangeVarianceOptions(cn0_scale_m2=2500.0)
    measured = s.PseudorangeVarianceOptions(cn0_dbhz=40.0)
    both = s.PseudorangeVarianceOptions(
        model=s.PseudorangeVarianceModel.ELEVATION_CN0,
        cn0_dbhz=40.0,
        cn0_scale_m2=2500.0,
    )
    plain = [s.WeightEntry("G01", 30.0)]
    _refused("cn0_scale_m2", lambda: s.pseudorange_variance(30.0, options))
    for weight in (s.sigmas, s.weight_vector):
        _refused("cn0_scale_m2", lambda weight=weight: weight(plain, options))
        assert weight([], options)[0] == []
        assert weight(plain, both)[1] != weight(plain)[1]
        # A measured density is data and may stay.
        assert weight(plain, measured)[1] == weight(plain)[1]
    assert s.pseudorange_variance(30.0, measured) == s.pseudorange_variance(30.0)
    assert s.pseudorange_variance(30.0, both) > s.pseudorange_variance(30.0)


def test_rtk_options_need_the_mode_that_reads_them():
    simple, rtklib = s.RtkStochasticModel.SIMPLE, s.RtkStochasticModel.RTKLIB
    _refused(
        "elevation_weighting",
        lambda: s.RtkMeasurementModel(
            0.3, 0.003, stochastic=rtklib, elevation_weighting=True
        ),
    )
    s.RtkMeasurementModel(0.3, 0.003, stochastic=rtklib, elevation_weighting=False)
    model = s.RtkMeasurementModel(
        0.3, 0.003, stochastic=simple, elevation_weighting=True
    )
    assert model.elevation_weighting

    _refused(
        "partial_min_ambiguities",
        lambda: s.RtkFixedOptions(partial_min_ambiguities=20),
    )
    default = s.RtkFixedOptions().partial_min_ambiguities
    s.RtkFixedOptions(partial_min_ambiguities=default)
    options = s.RtkFixedOptions(
        partial_ambiguity_resolution=True, partial_min_ambiguities=20
    )
    assert options.partial_min_ambiguities == 20


def test_precedence_settings_belong_to_the_precedence_combination():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))

    def fetch(sources, options):
        return data.fetch_merged_sp3("2020-06-25", [], merge_options=options)

    for merge in (s.merge_sp3, fetch):
        for combine in ("mean", "median"):
            for name, value in {
                "precedence_scope": "satellite_arc",
                "outlier_reject": s.Sp3OutlierRejectOptions(0.5, 5.0e-9),
            }.items():
                options = s.Sp3MergeOptions(combine=combine, **{name: value})
                _refused(name, lambda o=options, m=merge: m([sp3], o))
    accepted = s.Sp3MergeOptions(
        combine="precedence",
        precedence_scope="satellite_arc",
        outlier_reject=s.Sp3OutlierRejectOptions(0.5, 5.0e-9),
        min_agree=1,
    )
    assert s.merge_sp3([sp3], accepted)
    assert s.merge_sp3([sp3], s.Sp3MergeOptions(precedence_scope="cell", min_agree=1))


@pytest.mark.parametrize(
    ("name", "value"),
    [("spp_troposphere", True), ("spp_initial_guess", [1.0, 0.0, 0.0, 0.0])],
)
def test_the_seed_solve_options_do_not_apply_beside_an_initial_position(name, value):
    position = [4_000_000.0, 1_000_000.0, 4_800_000.0]
    _refused(
        name,
        lambda: s.PppAutoInitOptions(
            initial_guess_position_m=position, **{name: value}
        ),
    )
    default = getattr(s.PppAutoInitOptions(), name)
    s.PppAutoInitOptions(initial_guess_position_m=position, **{name: default})
    s.PppAutoInitOptions(**{name: value})
    # Stated as off, the surface values may stay.
    s.PppAutoInitOptions(
        initial_guess_position_m=position, spp_troposphere=False, **WEATHER
    )


def test_a_zenith_delay_tolerance_needs_the_estimate():
    options = s.PppFloatOptions(ztd_tolerance_m=1e-9)
    ambiguity = s.PppFixedAmbiguityOptions({}, {})
    for config in (
        s.PppFloatConfig,
        lambda **kept: s.PppFixedConfig(ambiguity, **kept),
    ):
        for tropo in (None, s.PppTroposphereOptions(enabled=True)):
            _refused(
                "ztd_tolerance_m",
                lambda c=config, t=tropo: c(options=options, tropo=t),
            )
        estimated = s.PppTroposphereOptions(enabled=True, estimate_ztd=True)
        config(options=options, tropo=estimated)
        config(options=s.PppFloatOptions(position_tolerance_m=1e-9))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("gtol", 1e-4),
        ("ftol", 1e-4),
        ("xtol", 1e-4),
        ("linear_solve", s.TrustRegionSolve.NALGEBRA_LU),
    ],
)
def test_trust_region_options_do_not_apply_to_the_normalized_qr_estimator(name, value):
    qr = s.OrbitFitEstimator.NORMALIZED_QR
    _refused(name, lambda: s.OrbitFitOptions(estimator=qr, **{name: value}))
    default = getattr(s.OrbitFitOptions(), name)
    s.OrbitFitOptions(estimator=qr, max_nfev=5, **{name: default})
    for estimator in (s.OrbitFitEstimator.AUTO, s.OrbitFitEstimator.TRUST_REGION):
        options = s.OrbitFitOptions(estimator=estimator, **{name: value})
        assert getattr(options, name) == value


def test_tide_constants_belong_to_the_solid_earth_tide():
    station = np.array([4_075_578.385, 931_852.89, 4_801_570.154])
    routine = s.StationTideConstants.IERS_ROUTINE
    conventions = s.StationTideConstants.CONVENTIONS
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))

    def displacement(solid, constants):
        return s.station_displacement_ecef_m(
            station, 2020, 6, 25, 3, 0, 0.0, solid, constants=constants
        )

    def corrections(solid, constants):
        return s.ppp_corrections_with_validity_and_tide_constants(
            sp3, [], station, solid_earth_tide=solid, tide_constants=constants
        )

    def options(solid, constants):
        return s.StationDisplacementOptions(solid, solid_earth_tide_constants=constants)

    for name, call in (
        ("constants", displacement),
        ("tide_constants", corrections),
        ("solid_earth_tide_constants", options),
    ):
        _refused(name, lambda call=call: call(False, routine))
        call(False, conventions)
        call(True, routine)


@pytest.mark.filterwarnings("ignore:spp_robust_fde_driver:DeprecationWarning")
def test_a_robust_exclusion_solve_has_one_robust_setting():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    argument = s.SppRobustConfig()
    other = s.SppRobustConfig(huber_k=0.05)
    for solve in (s.solve_spp_robust_fde, s.spp_robust_fde_driver):
        with pytest.raises(ValueError, match="states a robust other than"):
            solve(sp3, _spp_config(robust=other), argument)
        for config in (_spp_config(), _spp_config(robust=s.SppRobustConfig())):
            with pytest.raises(s.SolveError):
                solve(sp3, config, argument)


def test_a_static_model_belongs_to_the_epochs_that_correct_the_troposphere():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    options = s.StaticSolveOptions(troposphere_model=RTKLIB)

    def solve(*states):
        epochs = [
            s.StaticEpoch(_spp_config(s.SppCorrections(troposphere=state)))
            for state in states
        ]
        return s.solve_static(sp3, epochs, options)

    for states in ([None], [False], [True], [None, True], [False, None]):
        # The empty configs fail in the solve, not in the check.
        with pytest.raises(s.SolveError):
            solve(*states)


def test_an_empty_mapping_series_is_not_stated():
    assert s.PppTroposphereOptions(vmf1_samples=[]) == s.PppTroposphereOptions()
    with pytest.raises(ValueError, match="^vmf1_samples .*enabled=False"):
        s.PppTroposphereOptions(vmf1_samples=[(59_025.0, 0.00123, 0.00055)])


def test_seed_meteorology_needs_a_stated_switch():
    with pytest.raises(ValueError, match="^pressure_hpa .*spp_troposphere=False"):
        s.PppAutoInitOptions(**WEATHER)
    s.PppAutoInitOptions(spp_troposphere=False, **WEATHER)
    assert s.PppAutoInitOptions(spp_troposphere=True, **WEATHER).spp_troposphere


@pytest.mark.parametrize("switch", ["ionosphere", "troposphere"])
def test_a_dgnss_solve_refuses_corrections_it_does_not_apply(switch):
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))

    def solve(state):
        config = _spp_config(s.SppCorrections(**{switch: state}))
        return s.dgnss_solve(sp3, [6_378_137.0, 0.0, 0.0], [], [], config)

    _refused(switch, lambda: solve(True))
    with pytest.raises(s.SolveError):
        solve(False)


def test_a_dgnss_solve_refuses_observations_it_does_not_use():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    rover = [("G01", 2.2e7), ("G02", 2.3e7)]

    def solve(rows, guess=(6_378_137.0, 0.0, 0.0, 0.0)):
        own = [s.SppObservation(*row) for row in rows]
        config = s.SppConfig(own, 0.0, 0.0, 1.0, guess)
        return s.dgnss_solve(sp3, [6_378_137.0, 0.0, 0.0], [], rover, config)

    for rows in (rover[:1], [("G01", 2.2e7), ("G02", 2.4e7)]):
        _refused("rover_observations", lambda rows=rows: solve(rows))
    for rows in ([], rover, rover[::-1]):
        with pytest.raises(s.SolveError):
            solve(rows)


# The refusals of the package, of the engine, and of the engine while the ionosphere
# is corrected.
RTKLIB_UNREAD = [
    ("troposphere_model", NIELL, ValueError),
    ("qzss_clock", s.QzssClock.GPS, ValueError),
    ("with_geodetic", True, ValueError),
    ("met", s.SppSurfaceMet(**WEATHER), s.RtklibSppError),
    ("robust", s.SppRobustConfig(), s.RtklibSppError),
    ("glonass_channels", {1: 2}, s.RtklibSppError),
    ("galileo_nequick", s.GalileoNequickCoeffs(100.0, 0.1, 0.01), None),
    ("beidou_klobuchar", COEFFS, None),
]


@pytest.mark.parametrize(("name", "value", "refusal"), RTKLIB_UNREAD)
def test_the_rtklib_solve_refuses_settings_it_does_not_read(name, value, refusal):
    # The channel of a GLONASS satellite differs only from one the records state.
    kind = "RN" if name == "glonass_channels" else "MN"
    file = f"ESBC00DNK_R_20201770000_01D_{kind}.rnx"
    nav = s.load_rinex_nav(_core_fixture("nav", file))
    epoch = s.RtklibEpoch.from_civil(2020, 6, 25, 0, 0, 0.0)

    def solve(**options):
        return s.solve_rtklib(nav, _spp_config(**options), epoch)

    unread = f"does not read .*{name}|^config: {name} is not used"
    with pytest.raises(refusal or s.RtklibSppError, match=unread):
        solve(**{name: value})
    off = s.SppCorrections(ionosphere=False, troposphere=False)
    if refusal is not None:
        with pytest.raises(refusal, match=unread):
            solve(corrections=off, **{name: value})
    else:
        with pytest.raises(s.RtklibSppError) as caught:
            solve(corrections=off, **{name: value})
        assert "does not read" not in str(caught.value)
    for read in ({}, {"klobuchar": COEFFS}, {"corrections": off}):
        with pytest.raises(s.RtklibSppError):
            solve(**read)


def test_the_rtklib_solve_takes_an_assembled_epoch():
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    obs = s.load_rinex_obs(
        _core_fixture("obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx")
    )
    epoch = s.RtklibEpoch.from_civil(2020, 6, 25, 0, 0, 0.0)

    def solve(**options):
        assembly = s.RinexSppOptions(obs, **options)
        config = s.spp_inputs_from_rinex_obs(nav, obs, assembly)[0].inputs
        return s.solve_rtklib(nav, config, epoch)

    assert len(solve().used_satellites) > 4
    for name, value in (("qzss_clock", s.QzssClock.GPS), ("troposphere_model", NIELL)):
        _refused(name, lambda name=name, value=value: solve(**{name: value}))
    for name, value in (
        ("met", s.SppSurfaceMet(**WEATHER)),
        ("robust", s.SppRobustConfig()),
    ):
        with pytest.raises(s.RtklibSppError, match=f"does not read .*{name}"):
            solve(**{name: value})


def test_a_static_solve_takes_with_geodetic_of_its_epochs():
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    obs = s.load_rinex_obs(
        _core_fixture("obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx")
    )
    rows = s.spp_inputs_from_rinex_obs(nav, obs, s.RinexSppOptions(obs))[0].inputs
    gps = [row for row in rows.observations if row.satellite_id.startswith("G")]

    def epoch(**options):
        return s.StaticEpoch(
            s.SppConfig(
                gps,
                rows.t_rx_j2000_s,
                rows.t_rx_second_of_day_s,
                rows.day_of_year,
                rows.initial_guess,
                **options,
            )
        )

    on, off = epoch(with_geodetic=True), epoch(with_geodetic=False)
    assert s.solve_static(nav, [epoch()]).geodetic is not None
    assert s.solve_static(nav, [on]).geodetic is not None
    assert s.solve_static(nav, [off, epoch()]).geodetic is None
    _refused("with_geodetic", lambda: s.solve_static(nav, [on, off]))
    stated = s.StaticSolveOptions(with_geodetic=True)
    _refused("with_geodetic", lambda: s.solve_static(nav, [off], stated))


def test_a_solve_of_one_ppp_epoch_refuses_settings_of_an_arc():
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))
    time = s.PppCivilDateTime(2026, 4, 30, 9, 45, 0.0)
    epoch = s.PppEpoch(time, 2_461_160.5, 0.40625, 830_814_300.0, [])
    state = s.PppFloatState([0.0, 0.0, 0.0], [0.0], {})
    raim = s.PppRaimConfig()
    for solve in (
        lambda c: s.solve_float_epoch(sp3, epoch, state, c),
        lambda c: s.fde_float_epoch(sp3, epoch, state, c, raim),
        lambda c: s.solve_float_epoch_with_raim(sp3, epoch, state, c, raim),
    ):
        tolerance = s.PppFloatOptions(ambiguity_tolerance_m=1e-3)
        for name, config in (
            ("residual_screen", s.PppFloatConfig(residual_screen=True)),
            ("ambiguity_tolerance_m", s.PppFloatConfig(options=tolerance)),
        ):
            _refused(name, lambda solve=solve, config=config: solve(config))
        with pytest.raises(s.SolveError):
            solve(s.PppFloatConfig())


def test_lambert_energy_belongs_to_a_transfer_with_revolutions():
    r1 = np.array([15_945.0, 0.0, 0.0])
    r2 = np.array([12_214.0, 10_249.0, 0.0])
    v1 = np.array([0.0, 5.0, 0.0])

    def solve(**options):
        return s.lambert_battin(r1, r2, v1, 92_854.0, **options)

    for energy in ("high", s.DirectionOfEnergy.HIGH):
        _refused("direction_of_energy", lambda e=energy: solve(direction_of_energy=e))
        solve(direction_of_energy=energy, nrev=1)
    np.testing.assert_array_equal(solve(direction_of_energy="low"), solve())


def test_a_condition_limit_belongs_to_the_column_scaled_estimator():
    scaled = s.OrbitParameterEstimator.column_scaled()
    qr = s.OrbitParameterEstimator.normalized_qr()
    _refused(
        "max_condition_number",
        lambda: s.OrbitParameterFitOptions(estimator=qr, max_condition_number=1e8),
    )
    s.OrbitParameterFitOptions(estimator=qr)
    s.OrbitParameterFitOptions(estimator=qr, max_condition_number=1e12)
    options = s.OrbitParameterFitOptions(estimator=scaled, max_condition_number=1e8)
    assert options.max_condition_number == 1e8


@pytest.mark.parametrize("target", [s.Target.sun(), s.Target.moon()])
def test_the_analytic_sun_and_moon_have_no_polar_motion(target):
    def observe(options):
        return s.observe_body(40.0, -105.0, 1.6, 1_704_067_200_000_000, target, options)

    pole = s.PolarMotion(1e-6, 2e-6)
    _refused("polar_motion", lambda: observe(s.ObserveOptions(polar_motion=pole)))
    assert observe(s.ObserveOptions()).reduced


UPDATE_OPTIONS = [
    ("hold_sigma_m", 1e-3),
    ("position_tol_m", 1e-3),
    ("ambiguity_tol_m", 1e-3),
    ("max_iterations", 20),
    ("process_noise_baseline_sigma_m", 0.1),
    ("dynamics", "velocity_propagated"),
    ("report_residuals", True),
    ("ar_arming_sigma_m", 0.1),
    ("ratio_threshold", 2.0),
]


def _arc_config(**options):
    model = s.RtkMeasurementModel(0.3, 0.003)
    return s.RtkArcConfig([6_378_137.0, 0.0, 0.0], model, {}, {}, 30.0, 30.0, **options)


@pytest.mark.parametrize(("name", "value"), UPDATE_OPTIONS)
def test_a_static_arc_refuses_the_options_of_the_filter(name, value):
    arc = _arc_config(update_options=s.RtkArcUpdateOptions(**{name: value}))
    _refused(rf"update_options\.{name}", lambda: s.RtkStaticArcConfig(arc))


def test_a_static_arc_takes_the_options_it_applies():
    applied = s.RtkArcUpdateOptions(float_only_systems=["R"], hold_sigma_m=1e-4)
    s.RtkStaticArcConfig(_arc_config(update_options=applied))


def test_the_static_rinex_solves_refuse_the_options_of_the_filter():
    sp3, base, rover, position, _ = _wettzell_rinex_inputs()
    single = s.RtkRinexArcOptions(max_epochs=2)
    dual = s.RtkRinexDualArcOptions(max_epochs=2)
    update = s.RtkArcUpdateOptions(hold_sigma_m=1e-3)
    for solve, arc_options in (
        (s.solve_static_rinex_rtk_baseline, single),
        (s.solve_static_reference_station_rinex, single),
        (s.solve_wide_lane_fixed_rinex_rtk_baseline, dual),
    ):

        def run(solve=solve, arc_options=arc_options, **options):
            solve(
                sp3, base, rover, position.tolist(), arc_options=arc_options, **options
            )

        _refused("hold_sigma_m", lambda run=run: run(update_options=update))
        for name in ("baseline_prior_sigma_m", "ambiguity_prior_sigma_m"):
            _refused(name, lambda run=run, name=name: run(**{name: 10.0}))


CARRIER_OPTIONS = [
    ("model", s.RtkMeasurementModel(0.5, 0.004)),
    ("arc_options", s.RtkRinexArcOptions(max_epochs=2)),
    ("preprocessing", s.RtkArcPreprocessing(elevation_mask_deg=10.0)),
    ("update_options", s.RtkArcUpdateOptions(float_only_systems=["R"])),
    ("float_options", s.RtkFloatOptions(max_iterations=20)),
    ("fixed_options", s.RtkFixedOptions(ratio_threshold=2.0)),
    ("residual_options", s.RtkResidualValidationOptions(threshold_sigma=4.0)),
    ("initial_baseline_m", [1.0, 0.0, 0.0]),
    ("baseline_prior_sigma_m", 10.0),
    ("ambiguity_prior_sigma_m", 10.0),
]


@pytest.mark.parametrize(("name", "value"), CARRIER_OPTIONS)
def test_carrier_options_belong_to_an_enabled_carrier_solve(name, value):
    _refused(name, lambda: _code_only_station(**{name: value}))


def _short_obs(name, epochs=3):
    """The header and the first epochs of an observation file."""
    parts = Path(_core_fixture("obs", name)).read_bytes().split(b"\n> ")
    return s.load_rinex_obs(b"\n> ".join(parts[: epochs + 1]) + b"\n")


def _code_only_station(**options):
    return s.solve_static_reference_station_rinex(
        s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3)),
        _short_obs(WTZR_OBS),
        _short_obs(WTZZ_OBS),
        WTZR_MARKER_M.tolist(),
        enable_carrier_rtk=False,
        **options,
    )


def test_carrier_options_that_state_the_default_are_accepted():
    plain = _code_only_station()
    stated = _code_only_station(
        model=None,
        arc_options=s.RtkRinexArcOptions(),
        preprocessing=s.RtkArcPreprocessing(),
        update_options=s.RtkArcUpdateOptions(),
        float_options=s.RtkFloatOptions(),
        fixed_options=s.RtkFixedOptions(),
        residual_options=s.RtkResidualValidationOptions(),
        initial_baseline_m=[0.0, 0.0, 0.0],
        baseline_prior_sigma_m=30.0,
        ambiguity_prior_sigma_m=30.0,
    )
    assert stated.mode == plain.mode
    assert stated.position_m == plain.position_m


def test_two_statements_of_the_reference_satellite_agree():
    base = [6_378_137.0, 0.0, 0.0]
    wide_lane = s.RtkWideLaneOptions(2, 0.5)
    per_system = {"G": "G01", "E": "E05"}
    for config in (
        _arc_config,
        lambda **options: s.RtkWideLaneArcConfig(base, wide_lane, **options),
        lambda **options: s.RtkIonosphereFreeArcConfig(base, **options),
    ):
        _refused(
            "reference_satellite",
            lambda config=config: config(
                reference_satellite="G07", reference_per_system=per_system
            ),
        )
        config(reference_satellite="G01", reference_per_system=per_system)
        config(reference_satellite="G07")


def test_the_terrain_functions_refuse_an_unknown_option(tmp_path):
    options = {"cache_dir": str(tmp_path), "offline": True}
    for fetch in (
        lambda **extra: data.prefetch_dted_bbox(36.0, -107.0, 36.0, -107.0, **extra),
        lambda **extra: data.prefetch_dted_tiles([(36, -107)], **extra),
        lambda **extra: data.prefetch_dted_tiles([], **extra),
        lambda **extra: data.populate_terrain_cache([(36, -107)], **extra),
    ):
        with pytest.raises(TypeError, match="retry"):
            fetch(retry=5, **options)
        fetch(retries=5, strict=False, **options)


def test_a_broadcast_context_belongs_to_a_precise_source():
    nav = s.load_rinex_nav(_core_fixture("nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"))
    obs = s.load_rinex_obs(
        _core_fixture("obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx")
    )
    options = s.RinexSppOptions(obs)
    for call in (
        lambda **context: s.rinex_spp_receive_time_scale(nav, **context),
        lambda **context: s.spp_inputs_from_rinex_obs(nav, obs, options, **context),
        lambda **context: s.solve_spp_from_rinex_obs(nav, obs, options, **context),
        lambda **context: s.spp_inputs_from_rtcm_msm(
            nav, [], options, lambda *_: None, **context
        ),
    ):
        call()
        _refused("broadcast_context", lambda call=call: call(broadcast_context=nav))


def test_a_ratio_threshold_is_zero_or_at_least_one():
    cycles, covariance = np.array([0.1, 0.2]), np.eye(2) * 0.01
    for search in (s.lambda_ils_search, s.bounded_ils_search):
        for threshold in (0.0, 1.0, 3.0):
            search(cycles, covariance, ratio_threshold=threshold)
        with pytest.raises(ValueError, match="ratio"):
            search(cycles, covariance, ratio_threshold=0.5)
