"""SPP solve through the binding reproduces the core's default SPP solve.

The fixture `spp_trace_L0_minimal.json` carries the exact inputs (as float64 bit
patterns). Its own `final_solution` comes from a reference that places each
satellite at the geometric light time and applies no relativistic clock term
to the SP3 clock; the core replays it through a range model it keeps for its
own tests. The binding solves with the core's default model, which places each
satellite at its transmission epoch from the pseudorange and adds the term, as
RTKLIB does, so its answer is the core's default solve of the same inputs,
written to `core_goldens.json` by `scripts/core_goldens`.

The cross-check against the trace's independent reference lives in the core:
its SPP trace tests replay `final_solution` through the range model the
reference used, and check that the model with the relativistic clock term
differs from that replay by the term alone. This file checks that the binding
returns the core's answer.
"""

import json
import os

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, STATUS_LABELS, core_goldens, hex_to_f64


def _load_fixture():
    path = os.path.join(CORE_FIXTURES, "spp_trace_L0_minimal.json")
    with open(path) as fh:
        return json.load(fh)["fixture"]


def _load_sp3_and_config(
    fx,
    *,
    apply_troposphere=False,
    with_geodetic=True,
    robust=None,
    **models,
):
    inp = fx["inputs"]

    sp3_path = os.path.join(CORE_FIXTURES, "sp3", inp["sp3_file"])
    with open(sp3_path, "rb") as fh:
        sp3 = sidereon.load_sp3(fh.read())

    observations = [
        sidereon.SppObservation(o["sat_id"], hex_to_f64(o["p_meas_m"]))
        for o in inp["observations"]
    ]
    initial_guess = [hex_to_f64(x) for x in fx["frozen"]["initial_guess_x0"]]

    models.setdefault(
        "met",
        sidereon.SppSurfaceMet(
            pressure_hpa=hex_to_f64(inp["met"]["pressure_hpa"]),
            temperature_k=hex_to_f64(inp["met"]["temperature_k"]),
            relative_humidity=hex_to_f64(inp["met"]["relative_humidity"]),
        ),
    )
    config = sidereon.SppConfig(
        observations=observations,
        t_rx_j2000_s=hex_to_f64(inp["t_rx_j2000_s"]),
        t_rx_second_of_day_s=hex_to_f64(inp["t_rx_sod_s"]),
        day_of_year=hex_to_f64(inp["doy"]),
        initial_guess=initial_guess,
        corrections=sidereon.SppCorrections(
            # L0_minimal: geometry + clock + Sagnac only, no iono, no tropo.
            ionosphere=False,
            troposphere=apply_troposphere,
        ),
        klobuchar=sidereon.SppKlobucharCoeffs(
            alpha=[hex_to_f64(x) for x in inp["klobuchar_alpha"]],
            beta=[hex_to_f64(x) for x in inp["klobuchar_beta"]],
        ),
        with_geodetic=with_geodetic,
        robust=robust,
        **models,
    )
    return sp3, config


def test_spp_matches_reference():
    fx = _load_fixture()
    sp3, config = _load_sp3_and_config(fx)
    assert sp3.epoch_count == 96
    sol = sidereon.solve_spp(sp3, config)

    golden = core_goldens()["spp_trace_default"]
    got = sol.position
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    assert [hex_to_f64(x) for x in golden["position_m"]] == got.tolist()
    assert sol.rx_clock_s == hex_to_f64(golden["rx_clock_s"])
    assert sol.used_sats == golden["used_sats"]
    assert sol.status == STATUS_LABELS[golden["status"]]
    assert sol.converged is golden["converged"]
    assert sol.iterations == golden["iterations"]

    # Pythonic surface is populated.
    assert sol.geodetic is not None
    assert len(sol.used_sats) == len(sol.residuals_m)
    assert "SppSolution(" in repr(sol)


def test_spp_solution_exposes_dop():
    fx = _load_fixture()
    sp3, config = _load_sp3_and_config(fx)
    sol = sidereon.solve_spp(sp3, config)

    # A rank-sufficient solve carries DOP diagnostics; the getter maps the
    # core Option<Dop> onto the existing Dop pyclass (None if rank-deficient).
    dop = sol.dop
    assert dop is not None
    assert isinstance(dop, sidereon.Dop)
    for scalar in (dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop):
        assert np.isfinite(scalar) and scalar > 0.0
    # gdop^2 == pdop^2 + tdop^2 by construction.
    assert abs(dop.gdop**2 - (dop.pdop**2 + dop.tdop**2)) < 1e-9 * dop.gdop**2
    # The solution's system-tagged TDOP agrees with the geometry's scalar.
    if sol.system_tdops:
        assert abs(sol.system_tdops[0][1] - dop.tdop) < 1e-9

    # Absolute per-system clocks: the reference entry equals rx_clock_s.
    clocks = sol.system_clocks_s
    assert len(clocks) >= 1
    assert clocks[0][1] == sol.rx_clock_s

    quality = sol.geometry_quality
    assert isinstance(quality, sidereon.GeometryQuality)
    assert quality.tier == sidereon.ObservabilityTier.NOMINAL
    assert quality.redundancy == sol.redundancy
    assert quality.raim_checkable == sol.raim_checkable
    assert quality.covariance_validated is True


def _bits(x):
    return np.float64(x).view(np.int64)


def test_solve_spp_batch_is_bit_identical_to_single_and_serial():
    """The GIL-released parallel batch must reproduce solve_spp exactly.

    Each epoch is independent, so the rayon fan-out (parallel=True) and the
    serial path (parallel=False) must both be bit-for-bit identical to calling
    solve_spp once per config. This is the core's bit-identity guarantee
    surfaced through the binding.
    """
    fx = _load_fixture()
    sp3, config = _load_sp3_and_config(fx)

    # A stream of independent receive epochs (same epoch repeated is enough to
    # prove bit-identity; the solver carries no cross-epoch state).
    configs = [config for _ in range(5)]
    single = sidereon.solve_spp(sp3, config)

    for parallel in (True, False):
        batch = sidereon.solve_spp_batch(sp3, configs, parallel=parallel)
        assert len(batch) == len(configs)
        for sol in batch:
            assert _bits(sol.rx_clock_s) == _bits(single.rx_clock_s)
            assert np.array_equal(
                sol.position.view(np.int64), single.position.view(np.int64)
            )

    # Empty batch is well-defined.
    assert sidereon.solve_spp_batch(sp3, []) == []


def test_solve_spp_batch_exact_matches_exact_single_epoch_route():
    fixture = _load_fixture()
    sp3, config = _load_sp3_and_config(fixture)
    receive_epoch = sidereon.ExactEpoch.from_j2000_seconds(config.t_rx_j2000_s)
    expected = sidereon.solve_spp_exact(sp3, config, receive_epoch)
    [actual] = sidereon.solve_spp_batch_exact(sp3, [config], [receive_epoch])
    assert _bits(actual.rx_clock_s) == _bits(expected.rx_clock_s)
    assert np.array_equal(
        actual.position.view(np.int64), expected.position.view(np.int64)
    )
    assert sidereon.solve_spp_batch_exact(sp3, [], []) == []


@pytest.mark.parametrize("batch", ["plain", "serial", "exact"])
def test_a_batch_applies_the_geodetic_flag_of_each_config(batch):
    fixture = _load_fixture()
    sp3, full = _load_sp3_and_config(fixture)
    _, plain = _load_sp3_and_config(fixture, with_geodetic=False)
    configs = [plain, full, plain]
    epochs = [sidereon.ExactEpoch.from_j2000_seconds(c.t_rx_j2000_s) for c in configs]
    solutions = {
        "plain": lambda: sidereon.solve_spp_batch(sp3, configs),
        "serial": lambda: sidereon.solve_spp_batch(sp3, configs, parallel=False),
        "exact": lambda: sidereon.solve_spp_batch_exact(sp3, configs, epochs),
    }[batch]()
    assert [s.geodetic is not None for s in solutions] == [False, True, False]


LIMITS = [
    ("max_gdop", 0.5),
    ("max_pdop", 0.5),
    ("min_plausible_radius_m", 7.0e6),
    ("max_plausible_radius_m", 6.0e6),
    ("max_converged_residual_rms_m", 1.0e-12),
]


@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize(("limit", "value"), LIMITS)
def test_every_solve_that_takes_a_limit_applies_it(limit, value, bundled):
    sp3, config = _load_sp3_and_config(_load_fixture())
    epoch = sidereon.ExactEpoch.from_j2000_seconds(config.t_rx_j2000_s)
    robust = sidereon.SppRobustConfig()
    stated = {limit: value}
    if bundled:
        stated = {"validation": sidereon.SolutionValidationOptions(**stated)}
    solves = {
        "spp": lambda **k: sidereon.solve_spp(sp3, config, **k),
        "exact": lambda **k: sidereon.solve_spp_exact(sp3, config, epoch, **k),
        "batch": lambda **k: sidereon.solve_spp_batch(sp3, [config], **k),
        "batch exact": lambda **k: sidereon.solve_spp_batch_exact(
            sp3, [config], [epoch], **k
        ),
        "fde": lambda **k: sidereon.qc_fde(sp3, config, **k),
        "robust fde": lambda **k: sidereon.solve_spp_robust_fde(
            sp3, config, robust, **k
        ),
    }
    for name, solve in solves.items():
        solve()
        with pytest.raises(sidereon.SolveError):
            solve(**stated)
            pytest.fail(f"{name} ignores {limit}")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("robust", sidereon.SppRobustConfig()),
        ("qzss_clock", sidereon.QzssClock.SEPARATE),
        ("troposphere_model", sidereon.TroposphereModel.SAASTAMOINEN_NIELL),
    ],
)
def test_a_static_solve_takes_the_setting_its_epochs_state(field, value):
    fixture = _load_fixture()
    sp3, plain = _load_sp3_and_config(fixture, apply_troposphere=True)
    _, stated = _load_sp3_and_config(fixture, apply_troposphere=True, **{field: value})
    guess = plain.initial_guess[:3]

    def solve(configs, **options):
        epochs = [sidereon.StaticEpoch(config) for config in configs]
        options = sidereon.StaticSolveOptions(initial_position_m=guess, **options)
        return sidereon.solve_static(sp3, epochs, options)

    expected = solve([plain, plain], **{field: value})
    assert expected.metadata.converged
    # An epoch that does not state it is no difference.
    for configs in ([stated, stated], [plain, stated], [stated, plain]):
        taken = solve(configs)
        assert taken.position.tolist() == expected.position.tolist()
        assert taken.metadata.final_robust_scale_m == (
            expected.metadata.final_robust_scale_m
        )
    if field == "troposphere_model":
        assert solve([plain]).position.tolist() != expected.position.tolist()


@pytest.mark.parametrize(
    ("field", "first", "second"),
    [
        (
            "robust",
            sidereon.SppRobustConfig(),
            sidereon.SppRobustConfig(max_outer=7),
        ),
        (
            "troposphere_model",
            sidereon.TroposphereModel.RTKLIB,
            sidereon.TroposphereModel.SAASTAMOINEN_NIELL,
        ),
    ],
)
def test_a_static_solve_refuses_epochs_that_state_different_settings(
    field, first, second
):
    fixture = _load_fixture()
    epochs = []
    for value in (None, first, first, second):
        stated = {} if value is None else {field: value}
        # RTKLIB's model reads no weather.
        sp3, config = _load_sp3_and_config(
            fixture, apply_troposphere=True, met=None, **stated
        )
        epochs.append(sidereon.StaticEpoch(config))
    with pytest.raises(
        ValueError, match=f"^epoch 3: the config states {field} other than epoch 1;"
    ):
        sidereon.solve_static(sp3, epochs)


def test_the_model_of_an_epoch_without_the_correction_does_not_count():
    fixture = _load_fixture()
    niell = sidereon.TroposphereModel.SAASTAMOINEN_NIELL
    rtklib = sidereon.TroposphereModel.RTKLIB
    sp3, on = _load_sp3_and_config(
        fixture, apply_troposphere=True, troposphere_model=niell
    )
    _, off = _load_sp3_and_config(fixture, troposphere_model=rtklib)
    epochs = [sidereon.StaticEpoch(off), sidereon.StaticEpoch(on)]
    assert sidereon.solve_static(sp3, epochs).metadata.converged
    # Stated as off, the model of an epoch or of the options changes nothing.
    _, plain = _load_sp3_and_config(fixture)
    expected = sidereon.solve_static(sp3, [sidereon.StaticEpoch(plain)])
    for config, model in ((off, niell), (plain, niell), (off, rtklib)):
        options = sidereon.StaticSolveOptions(troposphere_model=model)
        solved = sidereon.solve_static(sp3, [sidereon.StaticEpoch(config)], options)
        assert solved.position.tolist() == expected.position.tolist()


@pytest.mark.parametrize(
    ("field", "stated", "of_options"),
    [
        (
            "robust",
            sidereon.SppRobustConfig(max_outer=7),
            sidereon.SppRobustConfig(max_outer=8),
        ),
        (
            "troposphere_model",
            sidereon.TroposphereModel.SAASTAMOINEN_NIELL,
            sidereon.TroposphereModel.RTKLIB,
        ),
    ],
)
def test_a_static_solve_sees_a_stated_value_that_the_options_override(
    field, stated, of_options
):
    fixture = _load_fixture()
    # RTKLIB's model reads no weather.
    sp3, plain = _load_sp3_and_config(fixture, apply_troposphere=True, met=None)
    _, config = _load_sp3_and_config(
        fixture, apply_troposphere=True, met=None, **{field: stated}
    )
    # The value reads the same, stated or not, where it is the default.
    if field != "robust":
        assert getattr(config, field) == getattr(plain, field) == stated
    options = sidereon.StaticSolveOptions(
        initial_position_m=plain.initial_guess[:3], **{field: of_options}
    )
    with pytest.raises(ValueError, match=f"epoch 1: the config states {field}"):
        sidereon.solve_static(
            sp3, [sidereon.StaticEpoch(plain), sidereon.StaticEpoch(config)], options
        )
    epochs = [sidereon.StaticEpoch(plain)] * 2
    assert sidereon.solve_static(sp3, epochs, options).metadata.converged


def test_weather_at_sea_level_is_weather_when_it_is_stated():
    fixture = _load_fixture()

    def solve(met):
        sp3, config = _load_sp3_and_config(fixture, apply_troposphere=True, met=met)
        return sidereon.solve_spp(sp3, config).position

    left_out = solve(None)
    assert solve(sidereon.SppSurfaceMet()).tobytes() == left_out.tobytes()
    sea_level = solve(sidereon.SppSurfaceMet(1013.25, 288.15, 0.5))
    near = solve(sidereon.SppSurfaceMet(1013.2501, 288.15, 0.5))
    assert np.abs(sea_level - near).max() < 1e-4
    assert np.abs(sea_level - left_out).max() > 1e-2


@pytest.mark.parametrize("field", ["qzss_clock", "troposphere_model"])
def test_a_model_of_a_config_cannot_be_none(field):
    with pytest.raises(TypeError):
        _load_sp3_and_config(_load_fixture(), **{field: None})
    with pytest.raises(TypeError):
        sidereon.RinexSppOptions(**{field: None})


def test_spp_models_forward_through_exact_and_batch_routes():
    fixture = _load_fixture()
    sp3, config = _load_sp3_and_config(
        fixture,
        qzss_clock=sidereon.QzssClock.SEPARATE,
        troposphere_model=sidereon.TroposphereModel.SAASTAMOINEN_NIELL,
        apply_troposphere=True,
    )
    assert config.qzss_clock == sidereon.QzssClock.SEPARATE
    assert config.troposphere_model == sidereon.TroposphereModel.SAASTAMOINEN_NIELL
    receive_epoch = sidereon.ExactEpoch.from_j2000_seconds(config.t_rx_j2000_s)
    single = sidereon.solve_spp(sp3, config)
    exact = sidereon.solve_spp_exact(sp3, config, receive_epoch)
    [batched] = sidereon.solve_spp_batch(sp3, [config])
    [batched_exact] = sidereon.solve_spp_batch_exact(sp3, [config], [receive_epoch])
    for solution in (exact, batched, batched_exact):
        assert np.array_equal(
            solution.position.view(np.int64), single.position.view(np.int64)
        )
        assert _bits(solution.rx_clock_s) == _bits(single.rx_clock_s)


def test_selection_unsettled_error_is_a_solve_error():
    assert issubclass(sidereon.SelectionUnsettledError, sidereon.SolveError)
    assert sidereon.SelectionUnsettledError.passes is None


def test_a_static_solve_takes_the_qzss_clock_its_epochs_state():
    name = "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"
    sp3 = sidereon.load_sp3(os.path.join(CORE_FIXTURES, "sp3", name))
    # A receiver in Japan with pseudoranges from the geometry.
    receiver = np.array([-3_839_000.0, 3_457_000.0, 3_729_000.0])
    t_rx = float(sp3.epochs_j2000_seconds[24])
    observations = []
    for satellite in sp3.satellites:
        if satellite[0] not in "GJ":
            continue
        state = sp3.interpolate(satellite, np.array([t_rx - 0.08]))
        line = np.asarray(state.position_m).reshape(3) - receiver
        distance = float(np.linalg.norm(line))
        sine = line @ receiver / distance / np.linalg.norm(receiver)
        clock = float(np.asarray(state.clock_s).reshape(-1)[0])
        if sine > 0.3 and np.isfinite(clock):
            code = distance - 299_792_458.0 * clock
            observations.append(sidereon.SppObservation(satellite, code))
    assert {row.satellite_id[0] for row in observations} == {"G", "J"}
    everything = observations

    def solve(stated, **options):
        config = sidereon.SppConfig(
            observations,
            t_rx,
            t_rx % 86400.0,
            177.0,
            [*receiver, 0.0],
            klobuchar=sidereon.SppKlobucharCoeffs.GPS_2004_01_01,
            **stated,
        )
        options = sidereon.StaticSolveOptions([*receiver], **options)
        solved = sidereon.solve_static(sp3, [sidereon.StaticEpoch(config)], options)
        return solved.metadata.n_parameters, solved.position.tolist()

    separate = {"qzss_clock": sidereon.QzssClock.SEPARATE}
    shared = {"qzss_clock": sidereon.QzssClock.GPS}
    for stated, options in ((separate, shared), (shared, separate)):
        with pytest.raises(ValueError, match="^epoch 0: the config states qzss_clock"):
            solve(stated, **options)
    # Without a QZSS pseudorange the clock is not used.
    observations = [row for row in observations if row.satellite_id[0] == "G"]
    assert solve(shared, **separate) == solve({})
    observations = everything
    assert solve(separate) == solve({}, **separate)
    assert solve(separate)[0] == solve({})[0] + 1


def test_a_finished_solution_is_checked_against_limits():
    sp3, config = _load_sp3_and_config(_load_fixture())
    solution = sidereon.solve_spp(sp3, config)
    limits = sidereon.SolutionValidationOptions
    sidereon.validate_solution(solution)
    values = (solution.position.tolist(), solution.residuals_m)
    pdop = solution.dop.pdop
    sidereon.validate_solution_values(*values, pdop=pdop)
    tight = limits(max_pdop=pdop / 2.0)
    with pytest.raises(sidereon.SolveError) as of_solution:
        sidereon.validate_solution(solution, tight)
    with pytest.raises(sidereon.SolveError) as of_values:
        sidereon.validate_solution_values(*values, pdop=pdop, validation=tight)
    assert of_solution.value.detail == of_values.value.detail
    with pytest.raises(sidereon.SolveError):
        sidereon.validate_solution_values(*values)


def test_the_solution_says_which_corrections_it_has():
    fixture = _load_fixture()
    sp3, config = _load_sp3_and_config(fixture)
    solution = sidereon.solve_spp(sp3, config)
    assert solution.ionosphere_applied is solution.troposphere_applied is False
    assert solution.ionosphere_models == []
    corrected = sidereon.SppConfig(
        [
            sidereon.SppObservation(row["sat_id"], hex_to_f64(row["p_meas_m"]))
            for row in fixture["inputs"]["observations"]
        ],
        config.t_rx_j2000_s,
        config.t_rx_second_of_day_s,
        config.day_of_year,
        config.initial_guess,
        klobuchar=sidereon.SppKlobucharCoeffs.GPS_2004_01_01,
    )
    solution = sidereon.solve_spp(sp3, corrected)
    assert solution.ionosphere_applied is solution.troposphere_applied is True
    assert solution.ionosphere_models == [
        (sidereon.GnssSystem.GPS, sidereon.AppliedIonosphere.GPS_KLOBUCHAR)
    ]


def test_a_static_solve_starts_at_the_guess_of_the_first_epoch():
    sp3, config = _load_sp3_and_config(_load_fixture())
    epochs = [sidereon.StaticEpoch(config)]
    assert sidereon.StaticSolveOptions().initial_position_m is None
    stated = sidereon.StaticSolveOptions(initial_position_m=config.initial_guess[:3])
    default = sidereon.solve_static(sp3, epochs)
    expected = sidereon.solve_static(sp3, epochs, stated)
    assert default.position.tolist() == expected.position.tolist()
