"""Limits, coarse search and corrections of the receiver solves."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES
from test_broadcast_fallback import DAY_SP3, NAV, _first_epoch_config
from test_ppp import _epochs, _float_config, _load_fixture, _load_sp3

C_M_S = 299_792_458.0
NONE = s.SolutionValidationOptions.none()
TIGHT = s.SolutionValidationOptions(max_converged_residual_rms_m=1e-6)


@lru_cache(maxsize=None)
def nav():
    return s.load_rinex_nav(NAV)


@lru_cache(maxsize=None)
def sp3():
    return s.load_sp3(DAY_SP3)


@lru_cache(maxsize=None)
def config():
    return _first_epoch_config()


def _codes(epoch):
    return s.SppPlacementOptions(
        {o.satellite_id: o.pseudorange_m for o in epoch.observations}
    )


def _dgnss(**options):
    epoch = config()
    codes = [(o.satellite_id, o.pseudorange_m) for o in epoch.observations]
    base = list(epoch.initial_guess[:3])
    bare = s.SppConfig(
        observations=[],
        t_rx_j2000_s=epoch.t_rx_j2000_s,
        t_rx_second_of_day_s=epoch.t_rx_second_of_day_s,
        day_of_year=epoch.day_of_year,
        initial_guess=epoch.initial_guess,
    )
    return s.dgnss_solve(sp3(), base, codes, codes, bare, **options)


def _static(**options):
    epoch = config()
    options = s.StaticSolveOptions(
        initial_position_m=epoch.initial_guess[:3], **options
    )
    return s.solve_static(sp3(), [s.StaticEpoch(epoch)], options).position


SOLVES = {
    "solve_broadcast": lambda **k: s.solve_broadcast(nav(), config(), **k).position,
    "solve_with_fallback_precise": lambda **k: (
        s.solve_with_fallback([sp3()], nav(), config(), **k).solution.position
    ),
    "solve_with_fallback_broadcast": lambda **k: (
        s.solve_with_fallback([], nav(), config(), **k).solution.position
    ),
    "solve_with_placement_pseudoranges": lambda **k: (
        s.solve_with_placement_pseudoranges(
            sp3(), config(), _codes(config()), **k
        ).position
    ),
    "solve_spp_with_doppler_velocity": lambda **k: (
        s.solve_spp_with_doppler_velocity(sp3(), config(), [], **k).receiver.position
    ),
    "solve_static": _static,
}


@pytest.mark.parametrize("name", SOLVES)
def test_a_solve_takes_limits_and_a_coarse_search(name):
    solve = SOLVES[name]
    plain = np.asarray(solve())
    np.testing.assert_array_equal(solve(validation=NONE), plain)
    np.testing.assert_array_equal(
        solve(validation=s.SolutionValidationOptions()), plain
    )
    with pytest.raises((s.SolveError, s.FallbackError), match="implausibly large"):
        solve(validation=TIGHT)
    np.testing.assert_allclose(solve(coarse_search_seeds=5), plain, rtol=0, atol=1e-3)
    with pytest.raises(ValueError, match="coarse_search_seeds must be a positive"):
        solve(coarse_search_seeds=0)
    with pytest.raises((s.SolveError, s.FallbackError), match="coarse_search_seeds"):
        solve(coarse_search_seeds=10_001)


@pytest.mark.parametrize(
    "solve",
    [
        lambda **k: s.qc_fde(sp3(), config(), **k),
        lambda **k: s.qc_fde_broadcast(nav(), config(), **k),
        lambda **k: s.fde_broadcast(nav(), config(), **k),
        lambda **k: s.solve_spp_robust_fde(sp3(), config(), s.SppRobustConfig(), **k),
    ],
    ids=["qc_fde", "qc_fde_broadcast", "fde_broadcast", "solve_spp_robust_fde"],
)
def test_an_exclusion_solve_takes_a_coarse_search(solve):
    np.testing.assert_allclose(
        solve(coarse_search_seeds=5).position, solve().position, rtol=0, atol=1e-3
    )
    with pytest.raises(ValueError, match="coarse_search_seeds must be a positive"):
        solve(coarse_search_seeds=0)


def test_a_differential_solve_takes_limits():
    plain = _dgnss()
    np.testing.assert_array_equal(_dgnss(validation=NONE).position, plain.position)
    high = s.SolutionValidationOptions(min_plausible_radius_m=7e6)
    with pytest.raises(s.SolveError, match="radius"):
        _dgnss(validation=high)


def test_none_has_no_limit():
    assert NONE.max_gdop is None and NONE.max_pdop is None
    assert NONE.min_plausible_radius_m < 1e-300
    assert NONE.max_plausible_radius_m > 1e300
    assert NONE.max_converged_residual_rms_m > 1e300
    assert "e308" in repr(NONE)
    # A limit beside it is the only one, and one that is set still has to agree.
    epoch = config()
    limits = {
        "max_pdop": 0.01,
        "max_gdop": 0.01,
        "min_plausible_radius_m": 7e6,
        "max_plausible_radius_m": 1e6,
        "max_converged_residual_rms_m": 1e-6,
    }
    for name, value in limits.items():
        with pytest.raises(s.SolveError):
            s.solve_spp(sp3(), epoch, validation=NONE, **{name: value})
        stated = s.SolutionValidationOptions(**{name: 2.0 * value})
        with pytest.raises(ValueError, match=f"{name} is stated twice"):
            s.solve_spp(sp3(), epoch, validation=stated, **{name: value})


def test_every_solve_has_the_limits_of_the_engine():
    epoch = config()
    wrong_codes = [
        s.SppObservation(o.satellite_id, o.pseudorange_m + 1e5 * (i % 2))
        for i, o in enumerate(epoch.observations)
    ]
    wrong = s.SppConfig(
        observations=wrong_codes,
        t_rx_j2000_s=epoch.t_rx_j2000_s,
        t_rx_second_of_day_s=epoch.t_rx_second_of_day_s,
        day_of_year=epoch.day_of_year,
        initial_guess=epoch.initial_guess,
        corrections=s.SppCorrections(ionosphere=False, troposphere=False),
    )
    solves = {
        "broadcast": lambda **k: s.solve_broadcast(nav(), wrong, **k),
        "placement": lambda **k: s.solve_with_placement_pseudoranges(
            sp3(), wrong, _codes(epoch), **k
        ),
    }
    for solve in solves.values():
        with pytest.raises(s.SolveError, match="validation"):
            solve()
        assert np.isfinite(solve(validation=NONE).position).all()


def test_the_broadcast_config_applies_to_the_broadcast_solve():
    epoch = config()
    options = {
        "observations": epoch.observations,
        "t_rx_j2000_s": epoch.t_rx_j2000_s,
        "t_rx_second_of_day_s": epoch.t_rx_second_of_day_s,
        "day_of_year": epoch.day_of_year,
        "initial_guess": epoch.initial_guess,
    }
    bare = s.SppConfig(
        **options, corrections=s.SppCorrections(ionosphere=False, troposphere=False)
    )
    expected = s.solve_broadcast(nav(), bare).position
    fallen = s.solve_with_fallback([], nav(), epoch, broadcast_config=bare)
    np.testing.assert_array_equal(fallen.solution.position, expected)
    assert not np.array_equal(expected, s.solve_broadcast(nav(), epoch).position)
    precise = s.solve_with_fallback([sp3()], nav(), epoch, broadcast_config=bare)
    np.testing.assert_array_equal(
        precise.solution.position, s.solve_spp(sp3(), epoch).position
    )


def test_each_source_of_a_fallback_has_the_geodetic_switch_of_its_config():
    epoch = config()

    def switched(on):
        return s.SppConfig(
            epoch.observations,
            epoch.t_rx_j2000_s,
            epoch.t_rx_second_of_day_s,
            epoch.day_of_year,
            epoch.initial_guess,
            with_geodetic=on,
        )

    for products in ([], [sp3()]):
        for on in (False, True):
            of_precise = on if products else not on
            fix = s.solve_with_fallback(
                products,
                nav(),
                switched(of_precise),
                broadcast_config=switched(not of_precise),
            )
            assert (fix.solution.geodetic is not None) is on
            alone = s.solve_with_fallback(products, nav(), switched(on))
            assert (alone.solution.geodetic is not None) is on


def _sbas_source(epoch):
    path = Path(CORE_FIXTURES) / "rtk" / "rtklib_sbas_corrections.json"
    scenario = json.loads(path.read_text("utf-8"))["scenarios"][0]
    geo = s.sbas_prn_to_satellite_id(scenario["geo_prn"])
    messages = scenario["messages"]
    times = [m["week"] * 604_800 + float(m["tow"]) for m in messages]
    shift = epoch.t_rx_j2000_s + 630_763_200 - max(times)
    store = s.SbasCorrectionStore()
    for message, time in zip(messages, times):
        body = bytes.fromhex(message["body"])
        block = s.decode_sbas_block(body, s.SbasWireForm.BODY226)
        week, tow = divmod(time + shift, 604_800)
        store.ingest(block, geo, int(week), tow)
    assert store.iono_grid(geo) is not None
    return s.SbasCorrectedEphemeris(nav(), store, geo)


def test_an_sbas_source_brings_its_ionosphere_grid():
    # The grid covers Japan and the receiver is in Denmark, so a solve with the grid
    # has no satellite left.
    epoch = config()

    def solve(**options):
        stated = s.SppConfig(
            observations=epoch.observations,
            t_rx_j2000_s=epoch.t_rx_j2000_s,
            t_rx_second_of_day_s=epoch.t_rx_second_of_day_s,
            day_of_year=epoch.day_of_year,
            initial_guess=epoch.initial_guess,
            **options,
        )
        source = _sbas_source(epoch)
        return s.solve_with_placement_pseudoranges(source, stated, _codes(epoch))

    coefficients = s.SppKlobucharCoeffs(
        alpha=[1e-8, 0.0, 0.0, 0.0], beta=[9e4, 0.0, 0.0, 0.0]
    )
    for options in (
        {},
        {"corrections": s.SppCorrections(troposphere=True)},
        {"corrections": s.SppCorrections(ionosphere=True)},
        # Eight zeros state no set.
        {"klobuchar": s.SppKlobucharCoeffs()},
    ):
        with pytest.raises(s.SolveError, match="usable satellites"):
            solve(**options)
    for options in (
        {"corrections": s.SppCorrections(ionosphere=False)},
        {
            "corrections": s.SppCorrections(ionosphere=True),
            "klobuchar": coefficients,
        },
    ):
        assert len(solve(**options).used_sats) >= 5


def test_a_fallback_takes_the_grid_of_an_sbas_source():
    epoch = config()
    source = _sbas_source(epoch)
    stated = s.SppConfig(
        observations=epoch.observations,
        t_rx_j2000_s=epoch.t_rx_j2000_s,
        t_rx_second_of_day_s=epoch.t_rx_second_of_day_s,
        day_of_year=epoch.day_of_year,
        initial_guess=epoch.initial_guess,
    )
    # The same refusal as that of solve_spp: the grid does not cover the receiver.
    for options in ({}, {"broadcast_config": stated}):
        with pytest.raises(s.FallbackError, match="usable satellites"):
            s.solve_with_fallback([], source, stated, **options)
    with pytest.raises(s.SolveError, match="usable satellites"):
        s.solve_spp(source, stated)
    # A precise product comes first and corrects with the set of the config.
    fixed = s.solve_with_fallback([sp3()], source, epoch)
    assert fixed.is_precise


def test_the_start_of_a_ppp_solve_follows_its_troposphere():
    options = s.PppAutoInitOptions()
    assert options.follow_ppp_troposphere is True
    assert options.spp_troposphere is None
    assert options.spp_validation.max_converged_residual_rms_m == 10_000.0
    assert options.spp_coarse_search_seeds is None
    assert s.PppAutoInitOptions(follow_ppp_troposphere=None).follow_ppp_troposphere
    assert not s.PppAutoInitOptions(follow_ppp_troposphere=False).follow_ppp_troposphere
    # A stated switch is the caller's own.
    for on in (False, True):
        stated = s.PppAutoInitOptions(spp_troposphere=on)
        assert stated.spp_troposphere is on
        assert not stated.follow_ppp_troposphere
        with pytest.raises(
            ValueError, match=f"^spp_troposphere={on} .*follow_ppp_troposphere=True"
        ):
            s.PppAutoInitOptions(spp_troposphere=on, follow_ppp_troposphere=True)
    # The attributes go back into the constructor.
    position = [3_582_105.0, 532_589.0, 5_232_754.0]
    names = ("spp_troposphere", "follow_ppp_troposphere", "initial_guess_clock_m")
    for kept in (
        options,
        s.PppAutoInitOptions(follow_ppp_troposphere=False),
        s.PppAutoInitOptions(spp_troposphere=False),
        s.PppAutoInitOptions(spp_troposphere=True),
        s.PppAutoInitOptions(initial_guess_position_m=position),
        s.PppAutoInitOptions(initial_guess_position_m=position, spp_troposphere=False),
    ):
        again = s.PppAutoInitOptions(
            initial_guess_position_m=kept.initial_guess_position_m,
            **{name: getattr(kept, name) for name in names},
        )
        assert again == kept

    fx = _load_fixture()

    def solve(**stated):
        return s.solve_ppp_auto_init_float(
            _load_sp3(fx),
            epochs=_epochs(fx),
            config=_float_config(fx),
            options=s.PppAutoInitOptions(**stated),
        )

    plain = solve()
    for stated in (
        {"follow_ppp_troposphere": False},
        {"spp_validation": NONE},
        {"spp_coarse_search_seeds": 5},
    ):
        np.testing.assert_allclose(
            solve(**stated).position, plain.position, rtol=0, atol=1e-4
        )
    with pytest.raises(s.SolveError, match="implausibly large"):
        solve(spp_validation=TIGHT)


@pytest.mark.parametrize(
    ("name", "value", "default"),
    [
        ("follow_ppp_troposphere", False, True),
        ("spp_validation", TIGHT, s.SolutionValidationOptions()),
        ("spp_coarse_search_seeds", 5, None),
    ],
)
def test_a_stated_position_leaves_the_options_of_the_start_unused(name, value, default):
    position = [3_582_105.0, 532_589.0, 5_232_754.0]
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        s.PppAutoInitOptions(initial_guess_position_m=position, **{name: value})
    s.PppAutoInitOptions(initial_guess_position_m=position, **{name: default})


def test_the_trust_region_step_can_be_stated():
    from test_tle_fit import _samples

    default = s.TrustRegionSubproblem.MINPACK_LMPAR
    scipy = s.TrustRegionSubproblem.SCIPY
    for options in (
        s.BroadcastFitOptions,
        s.TrajectoryFitOptions,
        s.SourceLocateOptions,
    ):
        assert options().subproblem == default
        assert options(subproblem=scipy).subproblem == scipy
    start = config().initial_guess[:3]
    assert s.StaticSolveOptions(initial_position_m=start).subproblem == default
    np.testing.assert_allclose(_static(subproblem=scipy), _static(), rtol=0, atol=1e-6)
    fits = [
        s.fit_tle(_samples(), fit_bstar=False, subproblem=step)
        for step in (default, scipy)
    ]
    for name in ("inclination_deg", "mean_motion_rev_per_day", "eccentricity"):
        first, second = (getattr(fit, name) for fit in fits)
        assert first == pytest.approx(second, rel=1e-6)
