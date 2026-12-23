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


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("estimate_ztd", True),
        ("estimate_tropo_gradients", True),
        ("pressure_hpa", 900.0),
        ("temperature_k", 300.0),
        ("relative_humidity", 0.1),
        ("vmf1_samples", [(60_000.0, 0.001, 0.0005)]),
    ],
)
def test_troposphere_options_belong_to_an_enabled_troposphere(name, value):
    _refused(name, lambda: s.PppTroposphereOptions(**{name: value}))
    s.PppTroposphereOptions(enabled=True, **{name: value})
    default = getattr(s.PppTroposphereOptions(enabled=True), name, None)
    s.PppTroposphereOptions(**{name: default})
    # A stated False switches the model off and leaves its data in place; an
    # estimate still contradicts it.
    if name.startswith("estimate"):
        _refused(name, lambda: s.PppTroposphereOptions(False, **{name: value}))
    else:
        assert not s.PppTroposphereOptions(False, **{name: value}).enabled


COEFFS = s.SppKlobucharCoeffs(alpha=[1e-8, 0.0, 0.0, 0.0], beta=[9e4, 0.0, 0.0, 0.0])
NIELL = s.TroposphereModel.SAASTAMOINEN_NIELL
CONFIG_DATA = [
    ("ionosphere", "klobuchar", COEFFS),
    ("ionosphere", "beidou_klobuchar", COEFFS),
    ("ionosphere", "galileo_nequick", s.GalileoNequickCoeffs(100.0, 0.1, 0.01)),
    ("troposphere", "met", s.SppSurfaceMet(pressure_hpa=900.0)),
    ("troposphere", "troposphere_model", NIELL),
]


def _spp_config(corrections=None, **options):
    guess = [6_378_137.0, 0.0, 0.0, 0.0]
    return s.SppConfig([], 0.0, 0.0, 1.0, guess, corrections=corrections, **options)


@pytest.mark.parametrize(("switch", "name", "value"), CONFIG_DATA)
def test_correction_data_need_a_stated_switch(switch, name, value):
    other = "troposphere" if switch == "ionosphere" else "ionosphere"
    for corrections in (
        None,
        s.SppCorrections(),
        s.SppCorrections(**{switch: None}),
        s.SppCorrections(**{other: True}),
    ):
        with pytest.raises(ValueError, match=rf"^{name} .*{switch}=False"):
            _spp_config(corrections, **{name: value})
    for state in (True, False):
        _spp_config(s.SppCorrections(**{switch: state}), **{name: value})


def test_correction_data_at_their_default_need_no_switch():
    _spp_config(
        klobuchar=s.SppKlobucharCoeffs(),
        beidou_klobuchar=None,
        galileo_nequick=None,
        sbas_iono=None,
        met=s.SppSurfaceMet(),
        troposphere_model=s.TroposphereModel.RTKLIB,
    )
    assert not s.SppCorrections().ionosphere
    assert not s.SppCorrections().troposphere


@pytest.mark.parametrize(
    ("switch", "name", "value"),
    [
        ("ionosphere", "galileo_ionosphere", s.GalileoIonosphereModel.NEQUICK_G),
        *CONFIG_DATA[-2:],
    ],
)
def test_assembly_options_need_a_stated_switch(switch, name, value):
    policy = s.SignalPolicy.default_for(3.05)

    def options(corrections, **data):
        return s.RinexSppOptions(signal_policy=policy, corrections=corrections, **data)

    with pytest.raises(ValueError, match=rf"^{name} .*{switch}=False"):
        options(s.SppCorrections(), **{name: value})
    # Left out as a whole, both corrections are applied.
    for corrections in (None, s.SppCorrections(**{switch: False})):
        options(corrections, **{name: value})
    if name == "galileo_ionosphere":
        with pytest.raises(ValueError, match=rf"^{name} .*{switch}=False"):
            options(s.SppCorrections()).with_galileo_ionosphere(value)
        off = options(s.SppCorrections(False)).with_galileo_ionosphere(value)
        assert off.galileo_ionosphere == value


def test_a_nequick_g_arithmetic_needs_a_stated_ionosphere_switch():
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
    solves = [
        lambda c, **o: s.solve_spp(sp3, c, **o),
        lambda c, **o: s.solve_spp_exact(sp3, c, epoch, **o),
        lambda c, **o: s.solve_spp_batch(sp3, [c], **o),
        lambda c, **o: s.solve_spp_batch_exact(sp3, [c], [epoch], **o),
        lambda c, **o: s.solve_with_placement_pseudoranges(
            sp3, c, s.SppPlacementOptions({}), **o
        ),
        lambda c, **o: s.solve_broadcast(nav, c, **o),
        lambda c, **o: s.solve_with_fallback([sp3], nav, c, **o),
        lambda c, **o: s.solve_spp_with_doppler_velocity(sp3, c, [], **o),
        lambda c, **o: s.qc_fde(sp3, c, **o),
        lambda c, **o: s.qc_fde_broadcast(nav, c, **o),
        lambda c, **o: s.fde_broadcast(nav, c, **o),
        lambda c, **o: s.solve_spp_robust_fde(sp3, c, robust, **o),
        static,
    ]
    for solve in solves:
        _refused(
            "nequick_g_arithmetic", lambda solve=solve: solve(_spp_config(), **fast)
        )
        # The empty config fails in the solve, not in the check.
        for config, options in (
            (_spp_config(s.SppCorrections(ionosphere=False)), fast),
            (_spp_config(), {"nequick_g_arithmetic": s.NequickGArithmetic.EXACT}),
        ):
            with pytest.raises(Exception) as caught:
                solve(config, **options)
            assert "nequick_g_arithmetic" not in str(caught.value)
    _refused("nequick_g_arithmetic", lambda: rinex(s.SppCorrections(), **fast))
    rinex(s.SppCorrections(ionosphere=False), **fast)

    # One epoch that corrects the ionosphere is enough.
    mixed = [_spp_config(), _spp_config(s.SppCorrections(ionosphere=True))]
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
    options, static = {}, s.StaticSolveOptions()
    if switches != "default":
        ionosphere, troposphere = switches
        options["corrections"] = s.SppCorrections(ionosphere, troposphere)
        if ionosphere is not None:
            options["galileo_ionosphere"] = s.GalileoIonosphereModel.NEQUICK_G
        if troposphere is not None:
            options["met"] = s.SppSurfaceMet(900.0, 300.0, 0.1)
            options["troposphere_model"] = NIELL
            static = s.StaticSolveOptions(troposphere_model=NIELL)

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
        lambda: s.solve_static(nav, [s.StaticEpoch(config)], static),
        lambda: s.dgnss_solve(
            sp3, config.initial_guess[:3], [*codes.items()], [*codes.items()], config
        ),
    ):
        assert solve()


def test_the_carrier_to_noise_scale_reaches_entries_in_the_elevation_model():
    entries = [s.WeightEntry("G01", 30.0, 40.0), s.WeightEntry("G02", 30.0)]
    options = s.PseudorangeVarianceOptions(cn0_scale_m2=2500.0)
    _, scaled = s.sigmas(entries, options)
    _, default = s.sigmas(entries)
    np.testing.assert_allclose(scaled, [0.8367, 0.6708], atol=1e-4)
    np.testing.assert_allclose(default, [0.6709, 0.6708], atol=1e-4)
    _, weights = s.weight_vector(entries, options)
    np.testing.assert_allclose(weights, 1.0 / scaled**2)


@pytest.mark.parametrize(
    ("name", "value"),
    [("pressure_hpa", 900.0), ("temperature_k", 300.0), ("relative_humidity", 0.1)],
)
def test_seed_meteorology_needs_a_stated_switch(name, value):
    with pytest.raises(ValueError, match=rf"^{name} .*spp_troposphere=False"):
        s.PppAutoInitOptions(**{name: value})
    s.PppAutoInitOptions(spp_troposphere=False, **{name: value})
    assert s.PppAutoInitOptions(spp_troposphere=True, **{name: value}).spp_troposphere


@pytest.mark.parametrize("switch", ["ionosphere", "troposphere"])
def test_a_dgnss_solve_refuses_corrections_it_does_not_apply(switch):
    sp3 = s.load_sp3(_core_fixture("sp3", WTZR_WTZZ_SP3))

    def solve(state):
        config = _spp_config(s.SppCorrections(**{switch: state}))
        return s.dgnss_solve(sp3, [6_378_137.0, 0.0, 0.0], [], [], config)

    _refused(switch, lambda: solve(True))
    with pytest.raises(s.SolveError):
        solve(False)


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
