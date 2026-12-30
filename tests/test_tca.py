"""TCA finding, conjunction Pc, and catalog screening delegate to ``..::astro::tca``.

The binding marshals the satellites, the two-part Julian-date window, finder
tolerances, and Pc options into the core finders and packages the results.
"""

import numpy as np
import pytest
import sidereon
from _helpers import (
    assert_views_cost_as_separate_arrays,
    core_goldens,
    hex_to_f64,
)

# A committed ISS TLE (also used by the propagation tests).
PRIMARY_L1 = "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993"
PRIMARY_L2 = "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106"
PRIMARY = sidereon.Tle(PRIMARY_L1, PRIMARY_L2)

# Search window bracketing the TLE epoch (JD 2458303.31), as (whole, fraction).
WINDOW_START = (2458303.0, 0.0)
WINDOW_END = (2458304.0, 0.0)


def _fix_checksum(line: str) -> str:
    body = line[:68]
    total = 0
    for ch in body:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return body + str(total % 10)


def _secondary():
    # A distinct orbit plane and phase so the pair has real close approaches and a
    # non-zero relative velocity; recompute the line-2 checksum after editing.
    l2 = PRIMARY_L2.replace("295.8524", "100.0000").replace("204.2868", "010.0000")
    return sidereon.Tle(PRIMARY_L1, _fix_checksum(l2))


def test_find_tca_candidates_well_formed():
    secondary = _secondary()
    candidates = sidereon.find_tca_candidates(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        coarse_step_seconds=60.0,
    )
    assert isinstance(candidates, list)
    assert len(candidates) > 0
    for c in candidates:
        assert c.miss_distance_km >= 0.0
        assert np.isfinite(c.miss_distance_km)
        assert 0.0 <= c.tca_seconds_since_window_start <= 86400.0
        assert c.relative_position_km.shape == (3,)
        assert c.relative_velocity_km_s.shape == (3,)
        assert c.tca_time_jd == pytest.approx(
            c.tca_time_jd_whole + c.tca_time_jd_fraction
        )


def test_find_tca_conjunctions_pc_in_range():
    secondary = _secondary()
    conjunctions = sidereon.find_tca_conjunctions(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
        method=sidereon.PcMethod.FOSTER_EQUAL_AREA,
    )
    assert len(conjunctions) > 0
    for cj in conjunctions:
        assert 0.0 <= cj.pc <= 1.0
        assert cj.miss_km >= 0.0
        assert cj.candidate.miss_distance_km >= 0.0


def test_screen_tca_candidates_returns_hits():
    secondary = _secondary()
    hits = sidereon.screen_tca_candidates(
        PRIMARY,
        [secondary],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=1.0e9,
    )
    assert len(hits) > 0
    for hit in hits:
        assert hit.secondary_index == 0
        assert hit.candidate.miss_distance_km <= 1.0e9


def test_screen_tca_conjunctions_returns_hits():
    secondary = _secondary()
    hits = sidereon.screen_tca_conjunctions(
        PRIMARY,
        [secondary],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=1.0e9,
        hard_body_radius_km=0.02,
    )
    assert len(hits) > 0
    for hit in hits:
        assert hit.secondary_index == 0
        assert 0.0 <= hit.conjunction.pc <= 1.0


def test_find_tca_conjunctions_with_propagated_covariance_is_pinned():
    secondary = _secondary()
    covariance0 = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])

    conjunctions = sidereon.find_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        secondary,
        covariance0,
        covariance0,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
    )

    golden = core_goldens()["orbital_dynamics"]["covariance_transport"]
    assert len(conjunctions) == golden["conjunction_count"]
    first = conjunctions[0]
    assert first.candidate.tca_seconds_since_window_start == hex_to_f64(
        golden["first_tca_s"]
    )
    assert first.candidate.miss_distance_km == hex_to_f64(golden["first_miss_km"])
    assert list(first.candidate.relative_position_km) == [
        hex_to_f64(value) for value in golden["first_rel_pos_km"]
    ]
    assert list(first.candidate.relative_velocity_km_s) == [
        hex_to_f64(value) for value in golden["first_rel_vel_km_s"]
    ]
    assert [first.pc, first.miss_km, first.sigma_x_km, first.sigma_z_km] == [
        hex_to_f64(value) for value in golden["collision"]
    ]


def test_covariances_of_one_array_cost_as_much_as_separate_arrays():
    def call(covariances):
        # The first satellite is refused as soon as the arguments have been read.
        secondaries = [(None, covariance) for covariance in covariances]
        with pytest.raises(TypeError, match="satellite 0"):
            sidereon.screen_tca_conjunctions_with_propagated_covariance(
                PRIMARY,
                np.eye(6),
                secondaries,
                WINDOW_START,
                WINDOW_END,
                miss_distance_threshold_km=3000.0,
                hard_body_radius_km=0.02,
            )

    covariances = np.tile(np.eye(6), (20_000, 1, 1))
    assert_views_cost_as_separate_arrays(
        call, covariances, [covariance.copy() for covariance in covariances]
    )


def test_screen_tca_conjunctions_with_propagated_covariance_matches_pairwise():
    secondary = _secondary()
    covariance0 = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])

    pairwise = sidereon.find_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        secondary,
        covariance0,
        covariance0,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
    )
    hits = sidereon.screen_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        covariance0,
        [(secondary, covariance0)],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
        hard_body_radius_km=0.02,
    )

    golden = core_goldens()["orbital_dynamics"]["covariance_transport"]
    assert len(hits) == len(pairwise) == golden["conjunction_count"]
    hit = hits[0]
    assert hit.secondary_index == 0
    assert hit.conjunction.pc == pairwise[0].pc
    assert hit.conjunction.miss_km == hex_to_f64(golden["collision"][1])
    assert (
        hit.conjunction.candidate.tca_seconds_since_window_start
        == pairwise[0].candidate.tca_seconds_since_window_start
        == hex_to_f64(golden["first_tca_s"])
    )


def test_tca_defaults_use_skyfield_and_positive_controls_select_fixed_step():
    secondary = _secondary()
    covariance0 = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])
    golden = core_goldens()["orbital_dynamics"]["covariance_transport"]

    default_tca = hex_to_f64(golden["first_tca_s"])
    default_miss = hex_to_f64(golden["first_miss_km"])
    default_pos = [hex_to_f64(value) for value in golden["first_rel_pos_km"]]
    default_vel = [hex_to_f64(value) for value in golden["first_rel_vel_km_s"]]
    default_collision = [hex_to_f64(value) for value in golden["collision"]]

    fixed_tca = hex_to_f64(golden["fixed_step_first_tca_s"])
    fixed_miss = hex_to_f64(golden["fixed_step_first_miss_km"])
    fixed_collision = [hex_to_f64(value) for value in golden["fixed_step_collision"]]
    assert default_tca != fixed_tca

    # All six TCA entry points default to Skyfield 1.54 range minima (0.0, 0.0).
    cand_default = sidereon.find_tca_candidates(
        PRIMARY, secondary, WINDOW_START, WINDOW_END
    )
    cand_zero = sidereon.find_tca_candidates(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        coarse_step_seconds=0.0,
        time_tolerance_seconds=0.0,
    )
    conj_default = sidereon.find_tca_conjunctions(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
    )
    prop_default = sidereon.find_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        secondary,
        covariance0,
        covariance0,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
    )
    screen_cand_default = sidereon.screen_tca_candidates(
        PRIMARY,
        [secondary],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
    )
    screen_conj_default = sidereon.screen_tca_conjunctions(
        PRIMARY,
        [secondary],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
        hard_body_radius_km=0.02,
    )
    screen_prop_default = sidereon.screen_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        covariance0,
        [(secondary, covariance0)],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
        hard_body_radius_km=0.02,
    )

    for candidate in (
        cand_default[0],
        cand_zero[0],
        conj_default[0].candidate,
        prop_default[0].candidate,
        screen_cand_default[0].candidate,
        screen_conj_default[0].conjunction.candidate,
        screen_prop_default[0].conjunction.candidate,
    ):
        assert candidate.tca_seconds_since_window_start == default_tca
        assert candidate.miss_distance_km == default_miss
        assert list(candidate.relative_position_km) == default_pos
        assert list(candidate.relative_velocity_km_s) == default_vel

    for conjunction in (prop_default[0], screen_prop_default[0].conjunction):
        assert [
            conjunction.pc,
            conjunction.miss_km,
            conjunction.sigma_x_km,
            conjunction.sigma_z_km,
        ] == default_collision

    # Explicit positive controls select the fixed-step scan across all six entry points.
    cand_fixed = sidereon.find_tca_candidates(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        coarse_step_seconds=60.0,
        time_tolerance_seconds=1.0e-3,
    )
    cand_step_only = sidereon.find_tca_candidates(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        coarse_step_seconds=60.0,
    )
    cand_tol_only = sidereon.find_tca_candidates(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        time_tolerance_seconds=1.0e-3,
    )
    conj_fixed = sidereon.find_tca_conjunctions(
        PRIMARY,
        secondary,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
        coarse_step_seconds=60.0,
        time_tolerance_seconds=1.0e-3,
    )
    prop_fixed = sidereon.find_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        secondary,
        covariance0,
        covariance0,
        WINDOW_START,
        WINDOW_END,
        hard_body_radius_km=0.02,
        coarse_step_seconds=60.0,
        time_tolerance_seconds=1.0e-3,
    )
    screen_cand_fixed = sidereon.screen_tca_candidates(
        PRIMARY,
        [secondary],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
        coarse_step_seconds=60.0,
        time_tolerance_seconds=1.0e-3,
    )
    screen_conj_fixed = sidereon.screen_tca_conjunctions(
        PRIMARY,
        [secondary],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
        hard_body_radius_km=0.02,
        coarse_step_seconds=60.0,
        time_tolerance_seconds=1.0e-3,
    )
    screen_prop_fixed = sidereon.screen_tca_conjunctions_with_propagated_covariance(
        PRIMARY,
        covariance0,
        [(secondary, covariance0)],
        WINDOW_START,
        WINDOW_END,
        miss_distance_threshold_km=3000.0,
        hard_body_radius_km=0.02,
        coarse_step_seconds=60.0,
        time_tolerance_seconds=1.0e-3,
    )

    assert len(prop_fixed) == golden["fixed_step_conjunction_count"]
    for candidate in (
        cand_fixed[0],
        cand_step_only[0],
        cand_tol_only[0],
        conj_fixed[0].candidate,
        prop_fixed[0].candidate,
        screen_cand_fixed[0].candidate,
        screen_conj_fixed[0].conjunction.candidate,
        screen_prop_fixed[0].conjunction.candidate,
    ):
        assert candidate.tca_seconds_since_window_start == fixed_tca
        assert candidate.miss_distance_km == fixed_miss

    for conjunction in (prop_fixed[0], screen_prop_fixed[0].conjunction):
        assert [
            conjunction.pc,
            conjunction.miss_km,
            conjunction.sigma_x_km,
            conjunction.sigma_z_km,
        ] == fixed_collision


@pytest.mark.parametrize("function", ["find", "screen"])
def test_tca_covariance_transport_applies_the_largest_step(function):
    secondary = _secondary()
    covariance0 = np.diag([1.0e-6, 1.2e-6, 1.4e-6, 1.0e-10, 1.1e-10, 1.2e-10])

    def sigma(**options):
        if function == "find":
            conjunction = sidereon.find_tca_conjunctions_with_propagated_covariance(
                PRIMARY,
                secondary,
                covariance0,
                covariance0,
                WINDOW_START,
                WINDOW_END,
                hard_body_radius_km=0.02,
                **options,
            )[0]
        else:
            conjunction = sidereon.screen_tca_conjunctions_with_propagated_covariance(
                PRIMARY,
                covariance0,
                [(secondary, covariance0)],
                WINDOW_START,
                WINDOW_END,
                miss_distance_threshold_km=3000.0,
                hard_body_radius_km=0.02,
                **options,
            )[0].conjunction
        return conjunction.sigma_x_km

    short, long = sigma(max_step_s=60.0), sigma()
    assert short != long
    assert short == pytest.approx(long, rel=1e-9)


@pytest.mark.parametrize(
    ("argument", "named"),
    [("primary_covariance_km2", "object1"), ("secondary_covariance_km2", "object2")],
)
def test_tca_collision_covariances_belong_to_their_objects(argument, named):
    secondary = _secondary()
    with pytest.raises(sidereon.SolveError, match=rf"{named}\.covariance_km2"):
        sidereon.find_tca_conjunctions(
            PRIMARY,
            secondary,
            WINDOW_START,
            WINDOW_END,
            hard_body_radius_km=0.02,
            **{argument: np.diag([-1.0, 2.0, 3.0])},
        )


def _decayed():
    # The whole orbit lies inside the Earth.
    return sidereon.Tle(
        PRIMARY_L1,
        _fix_checksum(PRIMARY_L2[:52] + "17.90000000" + PRIMARY_L2[63:]),
    )


def _screenings():
    covariance = np.eye(6)
    window = (WINDOW_START, WINDOW_END, 1.0e9)

    def candidates(secondaries):
        return sidereon.screen_tca_candidates(PRIMARY, secondaries, *window)

    def conjunctions(secondaries):
        return sidereon.screen_tca_conjunctions(
            PRIMARY, secondaries, *window, hard_body_radius_km=0.02
        )

    def propagated(secondaries):
        return sidereon.screen_tca_conjunctions_with_propagated_covariance(
            PRIMARY,
            covariance,
            [(secondary, covariance) for secondary in secondaries],
            *window,
            hard_body_radius_km=0.02,
        )

    return {
        "candidates": candidates,
        "conjunctions": conjunctions,
        "propagated": propagated,
    }


@pytest.mark.parametrize("screen", _screenings().values(), ids=_screenings())
@pytest.mark.parametrize("position", [0, 1, 2, 3, 4])
def test_a_screening_names_the_secondary_that_fails(screen, position):
    good = _secondary()
    secondaries = [good] * position + [_decayed()] + [good] * (4 - position)
    with pytest.raises(sidereon.SolveError, match=f"^secondary {position}: ") as error:
        screen(secondaries)
    assert error.value.detail["secondary_index"] == position
    assert error.value.detail["object"] == "secondary"
    assert error.value.detail["kind"] == "propagate"

    lines = (PRIMARY_L1, PRIMARY_L2)
    with pytest.raises(TypeError):
        screen([good] * position + [lines] + [good] * (4 - position))


def test_a_screening_with_a_bad_primary_names_no_secondary():
    with pytest.raises(sidereon.SolveError) as error:
        sidereon.screen_tca_candidates(
            _decayed(), [_secondary()], WINDOW_START, WINDOW_END, 10.0
        )
    assert error.value.detail["object"] == "primary"
    assert "secondary_index" not in error.value.detail
