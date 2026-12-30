"""Every solve takes every ephemeris source, one of the caller too."""

import math
from functools import lru_cache

import numpy as np
import pytest
import sidereon as s
from _helpers import bits
from test_broadcast_fallback import NAV, OBS
from test_ppp import _epochs, _fixed_config, _float_config, _load_fixture, _state
from test_ppp import _load_sp3 as _load_ppp_sp3
from test_solve_limits import _codes, config, nav, sp3

ZERO_STORES = {
    "sbas": lambda: s.SbasCorrectedEphemeris(nav(), s.SbasCorrectionStore(), "S20"),
    "ssr": lambda: s.SsrCorrectedEphemeris(
        nav(),
        s.SsrCorrectionStore(),
        fallback=s.SsrFallbackPolicy(s.MissingCorrectionAction.FALL_BACK_TO_BROADCAST),
    ),
}


def query(t_j2000_s, remainder_s):
    epoch = s.ExactEpochQuery.from_binary_j2000_seconds(t_j2000_s)
    return epoch.checked_add_binary_seconds(remainder_s)


def states_of(product):
    """The states of an SP3 product as a function of a caller would give them."""
    known = set(product.satellites)

    def state(satellite, t_j2000_s, remainder_s):
        if satellite not in known:
            return None
        epoch = query(t_j2000_s, remainder_s)
        found = product.selected_state_at_epoch_query(satellite, epoch, epoch)
        if found is None:
            return None
        position = found.position_ecef_m
        return s.EphemerisFunctionState(
            position,
            found.clock_s,
            velocity_ecef_m_s=product.velocity_selected_at_epoch_query(
                satellite, epoch, t_j2000_s
            ),
            clock_relativity_s=product.clock_relativity_for_state_at_epoch_query(
                satellite, epoch, position
            ).term_s,
            variance_m2=product.ephemeris_variance_at_epoch_query(
                satellite, epoch, epoch
            ),
        )

    return state


def function_of(product):
    return s.EphemerisFunctionSource(states_of(product), time_scale=s.TimeScale.GPST)


@lru_cache(maxsize=None)
def precise_sources():
    product = sp3()
    artifact = s.build_precise_interpolant_artifact_bytes(product)
    epoch = config().t_rx_j2000_s
    return {
        "selection": s.select_sp3([product], epoch),
        "interpolant": s.PreciseEphemerisInterpolant.from_sp3(product),
        "samples": s.PreciseEphemerisSamples.from_samples(
            product.precise_ephemeris_samples()
        ),
        "artifact": s.PreciseInterpolantArtifact.from_bytes(artifact),
        "function": function_of(product),
        "ionosphere": s.IonosphereSetSource(
            product, s.BroadcastIonosphere(gps=s.SppKlobucharCoeffs.GPS_2004_01_01)
        ),
    }


def exact_epoch():
    return s.ExactEpoch.from_j2000_seconds(config().t_rx_j2000_s)


def observations():
    return [(o.satellite_id, o.pseudorange_m) for o in config().observations]


def bare():
    epoch = config()
    return s.SppConfig(
        observations=[],
        t_rx_j2000_s=epoch.t_rx_j2000_s,
        t_rx_second_of_day_s=epoch.t_rx_second_of_day_s,
        day_of_year=epoch.day_of_year,
        initial_guess=epoch.initial_guess,
    )


def static(source):
    options = s.StaticSolveOptions(initial_position_m=config().initial_guess[:3])
    return s.solve_static(source, [s.StaticEpoch(config())], options)


def velocity(source):
    base = config().initial_guess[:3]
    epoch = config().t_rx_j2000_s
    satellites = [o.satellite_id for o in config().observations]
    rows = [
        s.VelocityObservation(satellite, -1000.0 + 10.0 * i, 1_575_420_000.0)
        for i, satellite in enumerate(satellites)
    ]
    return s.solve_velocity(source, rows, np.asarray(base), epoch)


SOLVES = {
    "solve_spp": lambda source: s.solve_spp(source, config()).position,
    "solve_spp_exact": lambda source: (
        s.solve_spp_exact(source, config(), exact_epoch()).position
    ),
    "solve_spp_batch": lambda source: (
        s.solve_spp_batch(source, [config(), config()])[1].position
    ),
    "solve_spp_batch_exact": lambda source: (
        s.solve_spp_batch_exact(source, [config()] * 2, [exact_epoch()] * 2)[1].position
    ),
    "solve_with_placement_pseudoranges": lambda source: (
        s.solve_with_placement_pseudoranges(source, config(), _codes(config())).position
    ),
    "solve_spp_with_doppler_velocity": lambda source: (
        s.solve_spp_with_doppler_velocity(source, config(), []).receiver.position
    ),
    "solve_with_fallback": lambda source: (
        s.solve_with_fallback([], source, config()).solution.position
    ),
    "solve_static": lambda source: static(source).position,
    "qc_fde": lambda source: s.qc_fde(source, config()).position,
    "solve_spp_robust_fde": lambda source: (
        s.solve_spp_robust_fde(source, config(), s.SppRobustConfig()).position
    ),
    "dgnss_solve": lambda source: (
        s.dgnss_solve(
            source,
            config().initial_guess[:3],
            observations(),
            observations(),
            bare(),
        ).position
    ),
}


@pytest.mark.parametrize("name", SOLVES)
def test_a_solve_takes_every_source(name):
    solve = SOLVES[name]
    precise = np.asarray(solve(sp3()))
    for kind, source in precise_sources().items():
        # The other forms of a product hold its records with rounded units.
        np.testing.assert_allclose(solve(source), precise, atol=1e-4, err_msg=kind)
    np.testing.assert_array_equal(solve(precise_sources()["selection"]), precise)
    np.testing.assert_array_equal(solve(precise_sources()["ionosphere"]), precise)

    broadcast = np.asarray(solve(nav()))
    assert np.linalg.norm(broadcast - precise) < 20.0
    if name != "dgnss_solve":  # The corrections and the solve share their error.
        assert np.any(broadcast != precise)
    for kind, source in ZERO_STORES.items():
        np.testing.assert_allclose(solve(source()), broadcast, atol=1e-6, err_msg=kind)

    with pytest.raises(TypeError, match="source must be Sp3, .* not str"):
        solve("G01")


def test_corrections_and_velocities_take_every_source():
    base = config().initial_guess[:3]
    epoch = config().t_rx_j2000_s

    def corrections(source):
        found = s.dgnss_pseudorange_corrections(source, base, observations(), epoch)
        return [found[key] for key in sorted(found)]

    for call in (corrections, lambda source: velocity(source).velocity_m_s):
        precise = np.asarray(call(sp3()))
        for kind, source in precise_sources().items():
            np.testing.assert_allclose(call(source), precise, atol=1e-3, err_msg=kind)
        for source in ZERO_STORES.values():
            np.testing.assert_allclose(call(source()), call(nav()), atol=1e-6)
    np.testing.assert_array_equal(
        velocity(nav()).velocity_m_s,
        s.solve_velocity_broadcast(
            nav(),
            [
                s.VelocityObservation(
                    o.satellite_id, -1000.0 + 10.0 * i, 1_575_420_000.0
                )
                for i, o in enumerate(config().observations)
            ],
            np.asarray(base),
            epoch,
        ).velocity_m_s,
    )


def test_the_functions_for_a_broadcast_product_are_the_general_ones():
    for named, general in (
        (s.qc_fde_broadcast, s.qc_fde),
        (s.fde_broadcast, s.qc_fde),
        (s.solve_broadcast, s.solve_spp),
    ):
        np.testing.assert_array_equal(
            named(nav(), config()).position, general(nav(), config()).position
        )


def test_an_observation_file_is_solved_over_every_source():
    obs = s.load_rinex_obs(OBS)
    options = s.RinexSppOptions(
        obs, corrections=s.SppCorrections(ionosphere=False, troposphere=True)
    )

    def positions(source):
        solved = s.solve_spp_from_rinex_obs(source, obs, options)
        assert solved and all(epoch.solved for epoch in solved)
        return [epoch.solution.position for epoch in solved]

    precise = positions(sp3())
    for kind, source in precise_sources().items():
        np.testing.assert_allclose(positions(source), precise, atol=1e-4, err_msg=kind)
        assembled = s.spp_inputs_from_rinex_obs(source, obs, options)
        assert len(assembled) == len(precise)
        assert s.rinex_spp_receive_time_scale(source) == s.TimeScale.GPST
        assert all(
            epoch.epoch_states_receive_time(s.TimeScale.GPST) for epoch in assembled
        )
    for source in ZERO_STORES.values():
        np.testing.assert_allclose(positions(source()), positions(nav()), atol=1e-6)


def test_a_broadcast_context_goes_with_every_source_but_a_navigation_product():
    obs = s.load_rinex_obs(OBS)
    sets = s.BroadcastIonosphere(gps=s.SppKlobucharCoeffs.GPS_2004_01_01)
    solved = s.solve_spp_from_rinex_obs(
        function_of(sp3()), obs, broadcast_context=nav()
    )
    # An SP3 product takes its transmission times from the context, the others do not.
    samples = precise_sources()["samples"]
    direct = s.solve_spp_from_rinex_obs(samples, obs, broadcast_context=nav())
    np.testing.assert_allclose(
        solved[0].solution.position, direct[0].solution.position, atol=1e-4
    )
    assert solved[0].solution.used_sats == direct[0].solution.used_sats
    for source in (nav(), s.IonosphereSetSource(nav(), sets)):
        with pytest.raises(ValueError, match="broadcast_context is not used"):
            s.solve_spp_from_rinex_obs(source, obs, broadcast_context=nav())
    # The assembly finds the coefficients of its epochs in the context only.
    for kind, source in ZERO_STORES.items():
        bare = s.spp_inputs_from_rinex_obs(source(), obs)
        assert all(epoch.inputs.klobuchar is None for epoch in bare), kind
        given = s.spp_inputs_from_rinex_obs(source(), obs, broadcast_context=nav())
        direct = s.spp_inputs_from_rinex_obs(nav(), obs)
        assert [repr(epoch.inputs.klobuchar) for epoch in given] == [
            repr(epoch.inputs.klobuchar) for epoch in direct
        ]
        assert all(epoch.inputs.klobuchar is not None for epoch in given), kind


def test_a_function_without_a_time_scale_solves_no_observation_file():
    obs = s.load_rinex_obs(OBS)
    source = s.EphemerisFunctionSource(states_of(sp3()))
    assert source.time_scale is None
    assert s.rinex_spp_receive_time_scale(source) is None
    try:
        solved = s.solve_spp_from_rinex_obs(source, obs)
    except s.SolveError:
        return
    assert not any(epoch.solved for epoch in solved)


def test_a_precise_point_position_takes_every_source():
    fixture = _load_fixture()
    product = _load_ppp_sp3(fixture)
    arguments = _epochs(fixture), _state(fixture), _float_config(fixture)
    plain = s.solve_ppp_float(product, *arguments)
    interpolant = s.PreciseEphemerisInterpolant.from_sp3(product)
    for source in (interpolant, function_of(product)):
        found = s.solve_ppp_float(source, *arguments)
        np.testing.assert_allclose(found.position, plain.position, atol=1e-4)
        fixed = s.solve_ppp_fixed(source, arguments[0], found, _fixed_config(fixture))
        np.testing.assert_allclose(fixed.position, plain.position, atol=1.0)
        started = s.solve_ppp_auto_init_float(source, arguments[0], arguments[2])
        np.testing.assert_allclose(started.position, plain.position, atol=0.1)
        assert s.ppp_extrapolated_sats(source, arguments[0]) == [[]] * len(arguments[0])


class Refusal(Exception):
    pass


@pytest.mark.parametrize("name", SOLVES)
def test_an_exception_of_the_function_ends_the_solve(name):
    calls = []

    def state(satellite, t_j2000_s, remainder_s):
        calls.append(satellite)
        raise Refusal(satellite)

    with pytest.raises(Refusal, match=calls[0] if calls else "G"):
        SOLVES[name](s.EphemerisFunctionSource(state))
    assert len(calls) == 1


def test_a_function_leaves_satellites_out():
    known = states_of(sp3())
    plain = s.solve_spp(sp3(), config())
    absent, without_clock = plain.used_sats[:2]
    seen = []

    def state(satellite, t_j2000_s, remainder_s):
        seen.append((satellite, t_j2000_s, remainder_s))
        found = known(satellite, t_j2000_s, remainder_s)
        if satellite == absent:
            return None
        if satellite == without_clock:
            return s.EphemerisFunctionState(found.position_ecef_m)
        return found

    solution = s.solve_spp(s.EphemerisFunctionSource(state), config())
    assert solution.used_sats == plain.used_sats[2:]
    assert dict(solution.rejected_sats) == {
        **dict(plain.rejected_sats),
        absent: "NoEphemeris",
        without_clock: "NoEphemeris",
    }
    assert all(abs(remainder) < 1e-6 for _, _, remainder in seen)
    assert any(remainder != 0.0 for _, _, remainder in seen)

    with pytest.raises(TypeError, match="EphemerisFunctionState or None, not tuple"):
        s.solve_spp(s.EphemerisFunctionSource(lambda *_: (0.0, 0.0)), config())


def test_the_velocity_of_a_function_may_be_left_out():
    known = states_of(sp3())

    def state(satellite, t_j2000_s, remainder_s):
        found = known(satellite, t_j2000_s, remainder_s)
        return s.EphemerisFunctionState(
            found.position_ecef_m,
            found.clock_s,
            clock_relativity_s=found.clock_relativity_s,
        )

    np.testing.assert_allclose(
        velocity(s.EphemerisFunctionSource(state)).velocity_m_s,
        velocity(sp3()).velocity_m_s,
        atol=1e-3,
    )


def test_the_values_of_a_function_state():
    state = s.EphemerisFunctionState([1.0, 2.0, 3.0], 1e-4, variance_m2=2.0)
    assert state.position_ecef_m == [1.0, 2.0, 3.0]
    assert (state.clock_s, state.variance_m2) == (1e-4, 2.0)
    assert state.velocity_ecef_m_s is state.group_delay_s is None
    assert state.clock_relativity_s is None
    assert state == s.EphemerisFunctionState([1.0, 2.0, 3.0], 1e-4, variance_m2=2.0)
    assert state != s.EphemerisFunctionState([1.0, 2.0, 3.0], 1e-4)
    assert "clock_s=0.0001" in repr(state)
    with pytest.raises(ValueError, match="position_ecef_m must be finite"):
        s.EphemerisFunctionState([float("nan"), 0.0, 0.0])
    for name in ("clock_s", "group_delay_s", "clock_relativity_s", "variance_m2"):
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            s.EphemerisFunctionState([0.0] * 3, **{name: float("inf")})
    with pytest.raises(ValueError, match="variance_m2 must not be negative"):
        s.EphemerisFunctionState([0.0] * 3, variance_m2=-1.0)
    with pytest.raises(TypeError, match="state must be callable"):
        s.EphemerisFunctionSource(3)


GPS_SET = s.SppKlobucharCoeffs([1.2e-8, 7.5e-9, -6e-8, 0.0], [9e4, 0.0, -2e5, 0.0])
OTHER_SET = s.SppKlobucharCoeffs([3e-8, 0.0, 0.0, 0.0], [1.4e5, 0.0, 0.0, 0.0])
GALILEO_SET = s.GalileoNequickCoeffs(60.0, 0.1, 0.0)


def with_ionosphere(**coefficients):
    epoch = config()
    return s.SppConfig(
        observations=epoch.observations,
        t_rx_j2000_s=epoch.t_rx_j2000_s,
        t_rx_second_of_day_s=epoch.t_rx_second_of_day_s,
        day_of_year=epoch.day_of_year,
        initial_guess=epoch.initial_guess,
        **coefficients,
    )


@pytest.mark.parametrize("source", [sp3, nav], ids=["sp3", "broadcast"])
def test_stated_sets_replace_those_of_the_source(source):
    sets = s.BroadcastIonosphere(gps=GPS_SET, navic=OTHER_SET)
    stated = s.IonosphereSetSource(source(), sets)
    solved = s.solve_spp(stated, with_ionosphere())
    np.testing.assert_array_equal(
        solved.position,
        s.solve_spp(source(), with_ionosphere(klobuchar=GPS_SET)).position,
    )
    assert solved.ionosphere_models == [
        (s.GnssSystem.GPS, s.AppliedIonosphere.GPS_KLOBUCHAR)
    ]
    # A set of the config comes first, and the outer source before the inner one.
    np.testing.assert_array_equal(
        s.solve_spp(stated, with_ionosphere(klobuchar=OTHER_SET)).position,
        s.solve_spp(source(), with_ionosphere(klobuchar=OTHER_SET)).position,
    )
    outer = s.IonosphereSetSource(stated, s.BroadcastIonosphere(gps=OTHER_SET))
    np.testing.assert_array_equal(
        s.solve_spp(outer, with_ionosphere()).position,
        s.solve_spp(source(), with_ionosphere(klobuchar=OTHER_SET)).position,
    )
    # A source of a source has its inner one and the outer sets.
    assert outer.source is stated.source
    assert repr(outer).count("IonosphereSetSource") == 1
    assert stated.ionosphere.gps.alpha == GPS_SET.alpha


def test_the_galileo_set_of_a_source_takes_an_arithmetic():
    fast = {"nequick_g_arithmetic": s.NequickGArithmetic.FAST}
    galileo = s.BroadcastIonosphere(gps=GPS_SET, galileo=GALILEO_SET)
    s.solve_spp(s.IonosphereSetSource(sp3(), galileo), with_ionosphere(), **fast)
    gps = s.IonosphereSetSource(nav(), s.BroadcastIonosphere(gps=GPS_SET))
    with pytest.raises(ValueError, match="nequick_g_arithmetic is not used"):
        s.solve_spp(gps, with_ionosphere(), **fast)
    # A navigation product without coefficients of Galileo is no source of them.
    with open(NAV, encoding="utf-8") as file:
        lines = file.readlines()
    without = [line for line in lines if not line.startswith("GAL ")]
    assert len(without) < len(lines)
    bare = s.parse_rinex_nav("".join(without))
    stated = with_ionosphere(klobuchar=GPS_SET)
    s.solve_spp(nav(), stated, **fast)
    for solve in (
        lambda: s.solve_spp(bare, stated, **fast),
        lambda: s.solve_broadcast(bare, stated, **fast),
        lambda: s.solve_with_fallback([], bare, stated, **fast),
        lambda: s.solve_static(bare, [s.StaticEpoch(stated)], **fast),
        lambda: s.solve_spp_from_rinex_obs(bare, s.load_rinex_obs(OBS), **fast),
    ):
        with pytest.raises(ValueError, match="nequick_g_arithmetic is not used"):
            solve()


def test_a_source_of_a_source_is_one_level_deep():
    sets = s.BroadcastIonosphere(gps=GPS_SET)
    source = inner = s.EphemerisFunctionSource(lambda *_: None)
    for _ in range(100_000):
        source = s.IonosphereSetSource(source, sets)
    assert source.source is inner
    assert s.rinex_spp_receive_time_scale(source) is None
    del source


def test_a_store_in_use_is_an_error_and_no_panic():
    store = s.SbasCorrectionStore()
    source = s.SbasCorrectedEphemeris(nav(), store, "S20")
    receiver = np.array(config().initial_guess[:3])
    raised = []

    class Tow:
        def __float__(self):
            for call in (
                lambda: s.solve_spp(source, config()),
                lambda: s.visible(source, receiver, 0.0, 5.0),
            ):
                try:
                    call()
                except RuntimeError as error:
                    raised.append(error)
            return 0.0

    block = s.decode_sbas_block(b"\x53" + bytes(28), s.SbasWireForm.BODY226)
    store.ingest(block, "S20", 2100, Tow())
    assert [str(error) for error in raised] == ["Already mutably borrowed"] * 2


def test_the_area_of_a_klobuchar_set():
    area = s.KlobucharArea([60.0, 100.0], [0.0, 40.0])
    assert (area.longitude_deg, area.latitude_deg) == ([60.0, 100.0], [0.0, 40.0])
    inside = s.Wgs84Geodetic(math.radians(20.0), math.radians(80.0), 0.0)
    outside = s.Wgs84Geodetic(math.radians(20.0), math.radians(110.0), 0.0)
    assert area.contains(inside) and not area.contains(outside)
    for longitude, latitude in (
        ([100.0, 60.0], [0.0, 40.0]),
        ([60.0, 100.0], [0.0, math.nan]),
    ):
        with pytest.raises(ValueError, match="itude_deg must be"):
            s.KlobucharArea(longitude, latitude)


def test_the_sets_of_a_broadcast_ionosphere():
    first = s.BroadcastIonosphere(gps=GPS_SET, navic=OTHER_SET)
    assert repr(first) == "BroadcastIonosphere(gps, navic)"
    both = first.or_else(
        s.BroadcastIonosphere(
            gps=OTHER_SET,
            beidou=OTHER_SET,
            galileo=GALILEO_SET,
            qzss_wide_area=OTHER_SET,
            qzss_japan_area=GPS_SET,
            navic=GPS_SET,
        )
    )
    assert both.gps.alpha == both.qzss_japan_area.alpha == GPS_SET.alpha
    assert both.beidou.alpha == both.qzss_wide_area.alpha == OTHER_SET.alpha
    assert both.navic.alpha == OTHER_SET.alpha
    assert both.galileo.ai0 == GALILEO_SET.ai0

    area = s.KlobucharArea([60.0, 100.0], [0.0, 40.0])
    l1 = s.BroadcastIonosphere(navic_l1=s.NavicL1Klobuchar(OTHER_SET, area))
    assert repr(l1) == "BroadcastIonosphere(navic_l1)"
    assert first.navic_l1 is None
    assert first.or_else(l1).navic_l1.area == area == l1.navic_l1.area
    assert l1.navic_l1.coefficients.alpha == OTHER_SET.alpha
    zeros = s.NavicL1Klobuchar(s.SppKlobucharCoeffs(), area)
    assert s.BroadcastIonosphere(navic_l1=zeros).navic_l1 is None

    unstated = s.BroadcastIonosphere(gps=s.SppKlobucharCoeffs())
    assert unstated.gps is None
    with pytest.raises(ValueError, match="ionosphere states no set"):
        s.IonosphereSetSource(sp3(), unstated)
    with pytest.raises(TypeError, match="source must be Sp3"):
        s.IonosphereSetSource(3, first)


def test_the_solution_of_a_differential_solve_is_whole():
    solved = s.dgnss_solve(
        sp3(), config().initial_guess[:3], observations(), observations(), bare()
    )
    whole = solved.solution
    np.testing.assert_array_equal(whole.position, solved.position)
    assert whole.used_sats == solved.used_sats
    assert whole.dop.pdop > 0.0
    assert not whole.ionosphere_applied and not whole.troposphere_applied


def test_a_robust_solution_says_how_it_was_weighted():
    plain = s.solve_spp(sp3(), config())
    assert plain.outer_iterations == 0 and plain.final_robust_scale_m is None
    assert plain.residual_rms_m == s.spp_residual_rms_m(plain.residuals_m)
    robust = s.solve_spp(
        sp3(),
        with_ionosphere(
            corrections=s.SppCorrections(ionosphere=False),
            robust=s.SppRobustConfig(),
        ),
    )
    assert robust.outer_iterations > 0
    assert robust.final_robust_scale_m > 0.0


def epoch_calls(product):
    """Calls of the functions that take an array of epochs and any source."""
    satellites = product.satellites[:12]
    station = s.Wgs84Geodetic(0.88, 0.076, 120.0)
    one = satellites[:1]
    receiver = np.array([4_027_894.0, 307_046.0, 4_919_475.0])
    return {
        "observable_states_at_j2000_s": lambda source, epochs: (
            s.observable_states_at_j2000_s(source, one * len(epochs), epochs)
        ),
        "emission_media_batch_at_j2000_s": lambda source, epochs: (
            s.emission_media_batch_at_j2000_s(
                source, one * len(epochs), epochs, receiver
            )
        ),
        "gnss_dop_series": lambda source, epochs: s.gnss_dop_series(
            source, station, epochs, satellites=product.satellites
        ),
    }


@pytest.mark.parametrize("change", ["write", "resize"])
@pytest.mark.parametrize("name", list(epoch_calls(sp3())))
def test_a_function_can_change_the_epochs_of_the_call(name, change):
    product = sp3()
    call, known = epoch_calls(product)[name], states_of(product)
    start = float(product.epochs_j2000_seconds[80])
    epochs = start + np.array([10.0, 200.0, 950.0, 1200.0])
    expected = bits(call(function_of(product), epochs.copy()))
    calls = []

    def state(*args):
        if not calls and change == "write":
            epochs[:] = math.nan
        elif not calls:
            epochs.resize(1, refcheck=False)
        calls.append(args)
        return known(*args)

    source = s.EphemerisFunctionSource(state, time_scale=s.TimeScale.GPST)
    assert bits(call(source, epochs)) == expected
    assert calls
    assert np.isnan(epochs).all() if change == "write" else epochs.shape == (1,)
