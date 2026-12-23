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
