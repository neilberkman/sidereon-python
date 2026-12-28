"""The ionosphere grid of an SBAS source, which every solve takes where its config
states no ionosphere, and the areas of the NavIC and QZSS sets."""

from functools import lru_cache

import numpy as np
import pytest
import sidereon as s
from test_nequick_arithmetic import OBS_SP3
from test_solve_limits import _codes, nav, sp3

GEO = "S23"
GRID = s.AppliedIonosphere.SBAS_GRID
FAST = {"nequick_g_arithmetic": s.NequickGArithmetic.FAST}
GPS_SET = s.SppKlobucharCoeffs([1.2e-8, 7.5e-9, -6e-8, 0.0], [9e4, 0.0, -2e5, 0.0])
UNUSED = "nequick_g_arithmetic is not used"


def block(message_type, fields):
    """A 226-bit block of values with their widths in bits."""
    bits = "".join(
        f"{value:0{width}b}" for value, width in [(0x53, 8), (message_type, 6), *fields]
    )
    assert len(bits) == 226
    body = int(bits + "0" * 6, 2).to_bytes(29, "big")
    return s.decode_sbas_block(body, s.SbasWireForm.BODY226)


def store_with_grid(t_j2000_s):
    """A store with a delay of 6 m at every point of the bands around Denmark."""
    store = s.SbasCorrectionStore()
    week, tow = divmod(t_j2000_s + 630_763_200, 604_800)
    for band in (3, 4, 5, 9):
        count = 192 if band == 9 else 201
        mask = [(1 if point < count else 0, 1) for point in range(201)]
        fields = [(0, 4), (band, 4), (1, 2), *mask, (0, 1)]
        store.ingest(block(18, fields), GEO, int(week), tow)
        for group in range(14):
            delays = [(48, 9), (5, 4)] * 15
            fields = [(band, 4), (group, 4), *delays, (1, 2), (0, 7)]
            store.ingest(block(26, fields), GEO, int(week), tow)
    return store


@lru_cache(maxsize=None)
def observations():
    text = OBS_SP3.read_text()
    end = [i for i in range(len(text)) if text.startswith("\n>", i)][2] + 1
    return s.parse_rinex_obs(text[:end])


def config(**ionosphere):
    rows = s.spp_inputs_from_rinex_obs(nav(), observations())[0].inputs
    return s.SppConfig(
        observations=rows.observations,
        t_rx_j2000_s=rows.t_rx_j2000_s,
        t_rx_second_of_day_s=rows.t_rx_second_of_day_s,
        day_of_year=rows.day_of_year,
        initial_guess=rows.initial_guess,
        **ionosphere,
    )


@lru_cache(maxsize=None)
def store(age_s=0.0):
    return store_with_grid(config().t_rx_j2000_s - age_s)


def source(age_s=0.0):
    return s.SbasCorrectedEphemeris(nav(), store(age_s), GEO)


def models(solution):
    return {model for _, model in solution.ionosphere_models}


def exact(of, config):
    epoch = s.ExactEpoch.new(int(config.t_rx_j2000_s), 0)
    return s.solve_spp_exact(of, config, epoch)


SOLVES = {
    "rows": s.solve_spp,
    "exact": exact,
    "batch": lambda of, config: s.solve_spp_batch(of, [config])[0],
    "solver": lambda of, config: s.solve_spp(
        of, config, solver=s.SolverRecipe.OWNED_DETERMINISTIC_TRF
    ),
    "placement": lambda of, config: s.solve_with_placement_pseudoranges(
        of, config, _codes(config)
    ),
    "doppler": lambda of, config: (
        s.solve_spp_with_doppler_velocity(of, config, []).receiver
    ),
    "exclusion": lambda of, config: s.qc_fde(of, config).solution,
    "fallback": lambda of, config: s.solve_with_fallback([], of, config).solution,
}


@pytest.mark.parametrize("solve", SOLVES.values(), ids=SOLVES)
def test_a_solve_takes_the_grid_of_its_source(solve):
    taken = solve(source(), config())
    stated = solve(source(), config(sbas_iono=store().iono_grid(GEO)))
    np.testing.assert_array_equal(taken.position, stated.position)
    assert taken.used_sats == stated.used_sats
    assert models(taken) == {GRID}
    # Stated coefficients keep the broadcast models, an old grid is not taken.
    klobuchar = config(klobuchar=GPS_SET)
    assert GRID not in models(solve(source(), klobuchar))
    assert GRID not in models(solve(source(age_s=400.0), config()))
    sets = s.IonosphereSetSource(source(), s.BroadcastIonosphere(gps=GPS_SET))
    assert GRID not in models(solve(sets, config()))


def test_a_static_solve_takes_the_grid():
    def position(of, **ionosphere):
        epoch = s.StaticEpoch(config(**ionosphere))
        return s.solve_static(of, [epoch]).position

    taken = position(source())
    grid = store().iono_grid(GEO)
    np.testing.assert_array_equal(taken, position(nav_like(), sbas_iono=grid))
    assert np.linalg.norm(taken - position(source(), klobuchar=GPS_SET)) > 0.1


def nav_like():
    """The corrected source without a usable grid."""
    return source(age_s=400.0)


def test_the_solves_of_observation_files_take_the_grid():
    def assembled(model=None, of=None):
        options = None
        if model is not None:
            options = s.RinexSppOptions(observations(), galileo_ionosphere=model)
        return (of or source(), observations(), options)

    kinds = s.GalileoIonosphereModel
    for model in (None, kinds.BROADCAST):
        for context in (None, nav()):
            for epoch in s.solve_spp_from_rinex_obs(
                *assembled(model), broadcast_context=context
            ):
                assert models(epoch.solution) == {GRID}
            for epoch in s.spp_inputs_from_rinex_obs(
                *assembled(model), broadcast_context=context
            ):
                assert epoch.inputs.sbas_iono is not None
    for model in (kinds.NEQUICK_G, kinds.GPS_KLOBUCHAR):
        for epoch in s.solve_spp_from_rinex_obs(
            *assembled(model), broadcast_context=nav()
        ):
            assert GRID not in models(epoch.solution)
    # A file solved with the inputs of the navigation product alone keeps its sets.
    inputs = s.spp_inputs_from_rinex_obs(nav(), observations())[0].inputs
    assert GRID not in models(s.solve_spp(source(), inputs))


def test_the_grid_leaves_the_arithmetic_unused():
    for solve in (s.solve_spp, lambda *a, **k: s.solve_with_fallback([], *a, **k)):
        with pytest.raises(ValueError, match=UNUSED):
            solve(source(), config(), **FAST)
        solve(nav_like(), config(), **FAST)
    with pytest.raises(ValueError, match=UNUSED):
        s.solve_static(source(), [s.StaticEpoch(config())], **FAST)
    with pytest.raises(ValueError, match=UNUSED):
        s.solve_spp_from_rinex_obs(
            source(), observations(), broadcast_context=nav(), **FAST
        )


def test_the_precise_solve_of_a_fallback_takes_the_sets_and_no_grid():
    fixed = s.solve_with_fallback([sp3()], source(), config(), **FAST)
    assert fixed.is_precise
    assert GRID not in models(fixed.solution)
    assert s.AppliedIonosphere.NEQUICK_G in models(fixed.solution)


def test_inputs_assembled_over_the_source_state_the_grid():
    def assembled(of):
        return s.spp_inputs_from_rinex_obs(of, observations())[0].inputs

    fixed = s.solve_with_fallback([sp3()], source(), assembled(source()))
    assert fixed.is_precise and models(fixed.solution) == {GRID}
    fixed = s.solve_with_fallback(
        [sp3()], source(), assembled(nav()), broadcast_config=assembled(source())
    )
    assert fixed.is_precise and GRID not in models(fixed.solution)
    epoch = s.RtklibEpoch(int(config().t_rx_j2000_s), 0.0)
    with pytest.raises(s.RtklibSppError, match="sbas_iono"):
        s.solve_rtklib(nav(), assembled(source()), epoch)


# --- Areas --------------------------------------------------------------------


def at(place, prefix, sets):
    """A solve of five satellites of one system for a receiver at `place`."""
    latitude, longitude = np.radians(place)
    receiver = 6.37e6 * np.array(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ]
    )
    up = receiver / np.linalg.norm(receiver)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    directions = [(0, 0), (1, 0), (-1, 0.2), (0.1, 1), (-0.2, -1)]
    states = {}
    for number, (to_east, to_north) in enumerate(directions, 1):
        toward = up + to_east * east + to_north * north
        states[f"{prefix}{number:02}"] = receiver + 3.6e7 * toward / np.linalg.norm(
            toward
        )

    def state(satellite, t_j2000_s, remainder_s):
        return s.EphemerisFunctionState(states[satellite], 0.0)

    of = s.IonosphereSetSource(
        s.EphemerisFunctionSource(state, time_scale=s.TimeScale.GPST), sets
    )
    stated = s.SppConfig(
        observations=[s.SppObservation(sat, 3.6e7) for sat in states],
        t_rx_j2000_s=646_272_000.0,
        t_rx_second_of_day_s=43_200.0,
        day_of_year=176.5,
        initial_guess=[*receiver, 0.0],
    )
    return s.solve_spp(of, stated, validation=s.SolutionValidationOptions.none())


@pytest.mark.parametrize(
    "prefix,inside,sets,model",
    [
        (
            "I",
            (13.0, 77.6),
            s.BroadcastIonosphere(navic=GPS_SET),
            s.AppliedIonosphere.NAVIC_KLOBUCHAR,
        ),
        (
            "J",
            (35.7, 139.7),
            s.BroadcastIonosphere(qzss_japan_area=GPS_SET),
            s.AppliedIonosphere.QZSS_JAPAN_AREA_KLOBUCHAR,
        ),
    ],
)
def test_a_set_of_an_area_is_enough_inside_of_it(prefix, inside, sets, model):
    assert models(at(inside, prefix, sets)) == {model}
    with pytest.raises(s.SolveError, match="klobuchar"):
        at((50.1, 14.4), prefix, sets)
    # A GPS set beside it corrects outside the area.
    both = sets.or_else(s.BroadcastIonosphere(gps=GPS_SET))
    found = models(at((50.1, 14.4), prefix, both))
    assert found == {s.AppliedIonosphere.GPS_KLOBUCHAR}
