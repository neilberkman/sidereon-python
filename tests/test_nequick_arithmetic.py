"""NeQuick-G in exact and in fast arithmetic, as direct calls and through every
kind of solve, compared by bits with the engine.

The two choices differ by about ``1e-12`` m in a delay, which seldom changes the
bits of a solution. The goldens carry, for every solve, a first Galileo
coefficient of the navigation file with which it does.
"""

from functools import lru_cache
from pathlib import Path

import pytest
import sidereon as s
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

NAV = Path(CORE_FIXTURES) / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx"
OBS = Path(CORE_FIXTURES) / "obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
OBS_SP3 = Path(CORE_FIXTURES) / "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"
SP3 = Path(CORE_FIXTURES) / "sp3/made_up_day_20201770000_01D_05M.sp3"
SP3_EPOCH = 80
EXACT, FAST = s.NequickGArithmetic.EXACT, s.NequickGArithmetic.FAST
# The first GPS and Galileo satellites for the solves that repeat many times.
FEW = (5, 2)
DEFAULT = {}

pytestmark = pytest.mark.filterwarnings(
    "ignore:spp_robust_fde_driver is deprecated:DeprecationWarning"
)

RAY = (
    236.831641,
    -0.39362878,
    0.00402826613,
    6,
    12.0,
    -3.0,
    40.0,
    100.0,
    25.0,
    20.0,
    23_222_000.0,
)


@pytest.fixture(scope="module")
def goldens():
    return core_goldens()["nequick_g_arithmetic"]


@lru_cache(maxsize=None)
def sp3():
    return s.load_sp3(SP3)


@lru_cache(maxsize=None)
def observations(path):
    return s.load_rinex_obs(path)


@lru_cache(maxsize=None)
def navigation(gal):
    text = NAV.read_text()
    assert text.count("GAL    2.8250e+01") == 1
    return s.parse_rinex_nav(text.replace("GAL    2.8250e+01", gal))


def rinex_options(obs, **kwargs):
    return s.RinexSppOptions(
        obs,
        corrections=s.SppCorrections(ionosphere=True, troposphere=True),
        galileo_ionosphere=s.GalileoIonosphereModel.NEQUICK_G,
        **kwargs,
    )


def assembled(gal, path, epoch, count=None):
    """The inputs of one epoch: every GPS and Galileo satellite, or the first
    ``count`` of each."""
    nav, obs = navigation(gal), observations(path)

    def inputs(**kwargs):
        options = rinex_options(obs, **kwargs)
        return s.spp_inputs_from_rinex_obs(nav, obs, options)[epoch]

    satellites = inputs().satellites
    gps = [satellite for satellite in satellites if satellite[0] == "G"]
    galileo = [satellite for satellite in satellites if satellite[0] == "E"]
    if count is not None:
        gps, galileo = gps[: count[0]], galileo[: count[1]]
    return inputs(satellites=gps + galileo).inputs


def precise(gal, count=None):
    return assembled(gal, OBS_SP3, SP3_EPOCH, count)


def broadcast(gal, count=None):
    return assembled(gal, OBS, 0, count)


def values(solution):
    return [*solution.position, solution.rx_clock_s, *solution.residuals_m]


def placement(source, config, choice):
    codes = {o.satellite_id: o.pseudorange_m for o in config.observations}
    options = s.SppPlacementOptions(codes)
    return values(
        s.solve_with_placement_pseudoranges(source, config, options, **choice)
    )


def static(source, config, choice):
    options = s.StaticSolveOptions(initial_position_m=config.initial_guess[:3])
    solution = s.solve_static(source, [s.StaticEpoch(config)], options, **choice)
    moved = [row[3] for row in solution.per_satellite_influence if row[3] is not None]
    return [
        *solution.position,
        *(row[2] for row in solution.residuals_m),
        *(value for row in moved for value in row),
    ]


def fallback(products, config, gal, choice):
    solved = s.solve_with_fallback(products, navigation(gal), config, **choice)
    assert solved.is_precise == bool(products)
    return values(solved.solution)


def exact_epoch(config):
    return s.ExactEpoch.new(int(config.t_rx_j2000_s), 0)


def batch(solve, gal, choice, **kwargs):
    results = solve(sp3(), [precise(gal)] * 2, **kwargs, **choice)
    assert values(results[0]) == values(results[1])
    return values(results[0])


def solve_spp(gal, choice):
    return values(s.solve_spp(sp3(), precise(gal), **choice))


def solve_spp_batch_serial(gal, choice):
    return batch(s.solve_spp_batch, gal, choice, parallel=False)


def solve_spp_batch_parallel(gal, choice):
    return batch(s.solve_spp_batch, gal, choice, parallel=True)


def solve_spp_exact(gal, choice):
    config = precise(gal)
    return values(s.solve_spp_exact(sp3(), config, exact_epoch(config), **choice))


def solve_spp_batch_exact(gal, choice):
    epochs = [exact_epoch(precise(gal))] * 2
    return batch(s.solve_spp_batch_exact, gal, choice, receive_epochs=epochs)


def solve_spp_with_doppler_velocity(gal, choice):
    solved = s.solve_spp_with_doppler_velocity(sp3(), precise(gal), [], **choice)
    return values(solved.receiver)


def solve_with_placement_pseudoranges_sp3(gal, choice):
    return placement(sp3(), precise(gal), choice)


def solve_with_placement_pseudoranges_broadcast(gal, choice):
    return placement(navigation(gal), broadcast(gal), choice)


def solve_with_fallback_precise(gal, choice):
    return fallback([sp3()], precise(gal), gal, choice)


def solve_with_fallback_broadcast(gal, choice):
    return fallback([], broadcast(gal), gal, choice)


def qc_fde(gal, choice):
    return values(s.qc_fde(sp3(), precise(gal, FEW), **choice))


def solve_spp_robust_fde(gal, choice):
    robust = s.SppRobustConfig()
    return values(s.solve_spp_robust_fde(sp3(), precise(gal, FEW), robust, **choice))


def spp_robust_fde_driver(gal, choice):
    robust = s.SppRobustConfig()
    return values(s.spp_robust_fde_driver(sp3(), precise(gal, FEW), robust, **choice))


def solve_static_sp3(gal, choice):
    return static(sp3(), precise(gal, FEW), choice)


def solve_static_broadcast(gal, choice):
    return static(navigation(gal), broadcast(gal, FEW), choice)


def solve_broadcast(gal, choice):
    return values(s.solve_broadcast(navigation(gal), broadcast(gal), **choice))


def qc_fde_broadcast(gal, choice):
    return values(s.qc_fde_broadcast(navigation(gal), broadcast(gal), **choice))


def fde_broadcast(gal, choice):
    return values(s.fde_broadcast(navigation(gal), broadcast(gal), **choice))


def solve_spp_from_rinex_obs(gal, choice):
    obs = observations(OBS)
    epochs = s.solve_spp_from_rinex_obs(
        navigation(gal), obs, rinex_options(obs), **choice
    )
    return values(epochs[0].solution)


SOLVES = [
    ("sp3", solve_spp),
    ("sp3", solve_spp_batch_serial),
    ("sp3", solve_spp_batch_parallel),
    ("sp3_exact_epoch", solve_spp_exact),
    ("sp3_exact_epoch", solve_spp_batch_exact),
    ("sp3_doppler", solve_spp_with_doppler_velocity),
    ("sp3_placement", solve_with_placement_pseudoranges_sp3),
    ("sp3_fallback", solve_with_fallback_precise),
    ("sp3_fde", qc_fde),
    ("sp3_robust_fde", solve_spp_robust_fde),
    ("sp3_robust_fde", spp_robust_fde_driver),
    ("sp3_static", solve_static_sp3),
    ("broadcast", solve_broadcast),
    ("broadcast_placement", solve_with_placement_pseudoranges_broadcast),
    ("broadcast_fallback", solve_with_fallback_broadcast),
    ("broadcast_fde", qc_fde_broadcast),
    ("broadcast_fde", fde_broadcast),
    ("broadcast_static", solve_static_broadcast),
    ("rinex", solve_spp_from_rinex_obs),
]


def bits(fields):
    return [float(field).hex() for field in fields]


def expected(fields):
    return [hex_to_f64(field).hex() for field in fields]


def test_direct_calls_have_the_engine_bits(goldens):
    fx = goldens["direct"]
    assert fx["exact"] != fx["fast"]
    for choice, key in (
        (DEFAULT, "exact"),
        ({"nequick_g_arithmetic": EXACT}, "exact"),
        ({"nequick_g_arithmetic": FAST}, "fast"),
    ):
        stec = s.nequick_g_stec_tecu(*RAY, **choice)
        delay = s.nequick_g_delay_m(*RAY, 1_575_420_000.0, **choice)
        assert bits([stec, delay]) == expected(fx[key])


@pytest.mark.parametrize(("name", "solve"), SOLVES)
def test_solves_have_the_engine_bits(goldens, name, solve):
    fx = goldens["solves"][name]
    assert fx["exact"] != fx["fast"]
    assert bits(solve(fx["gal"], DEFAULT)) == expected(fx["exact"])
    assert bits(solve(fx["gal"], {"nequick_g_arithmetic": FAST})) == expected(
        fx["fast"]
    )


def test_every_solve_of_the_goldens_is_tested(goldens):
    assert {name for name, _ in SOLVES} == set(goldens["solves"])


@pytest.mark.parametrize("value", ["fast", "FAST", "double", 1, None])
def test_other_values_are_refused(value):
    choice = {"nequick_g_arithmetic": value}
    with pytest.raises(TypeError, match="nequick_g_arithmetic"):
        s.nequick_g_stec_tecu(*RAY, **choice)
    with pytest.raises(TypeError, match="nequick_g_arithmetic"):
        s.nequick_g_delay_m(*RAY, 1_575_420_000.0, **choice)
    for _, solve in SOLVES:
        with pytest.raises(TypeError, match="nequick_g_arithmetic"):
            solve("GAL    2.8250e+01", choice)


def test_arithmetic_values():
    assert (EXACT.label, FAST.label) == ("exact", "fast")
    assert EXACT != FAST
    assert len({EXACT, FAST, s.NequickGArithmetic.EXACT}) == 2


def test_fast_is_refused_without_nequick_g():
    obs = observations(OBS)
    nav = navigation("GAL    2.8250e+01")
    options = rinex_options(obs).with_galileo_ionosphere(
        s.GalileoIonosphereModel.GPS_KLOBUCHAR
    )
    solve = s.solve_spp_from_rinex_obs
    assert solve(nav, obs, options, nequick_g_arithmetic=EXACT)[0].solution
    with pytest.raises(ValueError, match="^nequick_g_arithmetic is not used"):
        solve(nav, obs, options, nequick_g_arithmetic=FAST)
    # The default takes the coefficients of the navigation product.
    assert solve(nav, obs, nequick_g_arithmetic=FAST)[0].solution


def test_both_solves_of_a_fallback_can_use_the_arithmetic():
    rows = precise("GAL    2.8250e+01")

    def config(ionosphere):
        return s.SppConfig(
            observations=rows.observations,
            t_rx_j2000_s=rows.t_rx_j2000_s,
            t_rx_second_of_day_s=rows.t_rx_second_of_day_s,
            day_of_year=rows.day_of_year,
            initial_guess=rows.initial_guess,
            corrections=s.SppCorrections(ionosphere=ionosphere),
        )

    # The precise solve takes the coefficients of the broadcast product.
    of = navigation("GAL    2.8250e+01")
    for choice in ({}, {"nequick_g_arithmetic": FAST}):
        fixed = s.solve_with_fallback(
            [sp3()], of, config(True), broadcast_config=config(False), **choice
        )
        assert fixed.is_precise
        models = dict(fixed.solution.ionosphere_models)
        assert models[s.GnssSystem.GALILEO] == s.AppliedIonosphere.NEQUICK_G
    # Nothing is left to evaluate where the set of the config takes Galileo.
    gps = s.SppConfig(
        observations=rows.observations,
        t_rx_j2000_s=rows.t_rx_j2000_s,
        t_rx_second_of_day_s=rows.t_rx_second_of_day_s,
        day_of_year=rows.day_of_year,
        initial_guess=rows.initial_guess,
        galileo_nequick=s.GalileoIonosphereModel.GPS_KLOBUCHAR,
    )
    with pytest.raises(ValueError, match="nequick_g_arithmetic is not used"):
        s.solve_with_fallback(
            [sp3()], of, gps, broadcast_config=config(False), nequick_g_arithmetic=FAST
        )
