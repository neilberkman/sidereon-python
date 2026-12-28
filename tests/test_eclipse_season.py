"""Bit-exact tests for eclipse_season module and Orekit 640-case oracle."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _fx():
    return core_goldens()["api_460"]["eclipse_season"]


def test_season_geometry_matches_all_640_orekit_oracle_cases_bit_for_bit():
    oracle_path = Path(CORE_FIXTURES) / "eclipse" / "orekit_season_oracle.json"
    oracle = json.loads(oracle_path.read_text("utf-8"))
    cases = oracle["cases"]
    assert len(cases) == 640

    spherical_opts = sidereon.SeasonOptions(earth=sidereon.EarthShadowModel.SPHERICAL)
    oblate_opts = sidereon.SeasonOptions(earth=sidereon.EarthShadowModel.WGS84_OBLATE)

    for case in cases:
        pos = [hex_to_f64(h) for h in case["position_m_bits"]]
        vel = [hex_to_f64(h) for h in case["velocity_m_s_bits"]]
        sun = [hex_to_f64(h) for h in case["sun_m_bits"]]
        sample = sidereon.AttitudeSample(pos, vel, sun)

        g_sph = sidereon.season_geometry(sample, spherical_opts)
        assert float(g_sph.beta_rad).hex() == hex_to_f64(case["beta_bits"]).hex()
        assert (
            float(g_sph.penumbra_function_rad).hex()
            == hex_to_f64(case["spherical"]["penumbra_bits"]).hex()
        )
        assert (
            float(g_sph.umbra_function_rad).hex()
            == hex_to_f64(case["spherical"]["umbra_bits"]).hex()
        )

        g_obl = sidereon.season_geometry(sample, oblate_opts)
        assert float(g_obl.beta_rad).hex() == hex_to_f64(case["beta_bits"]).hex()
        assert (
            float(g_obl.penumbra_function_rad).hex()
            == hex_to_f64(case["wgs84"]["penumbra_bits"]).hex()
        )
        assert (
            float(g_obl.umbra_function_rad).hex()
            == hex_to_f64(case["wgs84"]["umbra_bits"]).hex()
        )


def test_turn_limits_and_yaw_rate_beta_limit():
    fx = _fx()
    got = sidereon.yaw_rate_beta_limit_rad(math.radians(0.00836), math.radians(0.20))
    assert float(got).hex() == hex_to_f64(fx["beta_limit_iir_rad"]).hex()

    law_iif = sidereon.GnssAttitudeLaw.for_block(sidereon.GnssBlock.GPS_IIF)
    limits_iif = sidereon.gnss_turn_limits(law_iif)
    assert limits_iif.noon is not None
    assert limits_iif.noon.mode == sidereon.AttitudeMode.NOON_TURN
    assert limits_iif.noon.limit.kind == "yaw_rate"
    assert limits_iif.midnight is not None
    assert limits_iif.midnight.mode == sidereon.AttitudeMode.SHADOW
    assert limits_iif.midnight.limit.kind == "fixed"
    assert limits_iif.low_beta is None

    law_bds2 = sidereon.GnssAttitudeLaw.for_block(sidereon.GnssBlock.BEIDOU2_IGSO)
    limits_bds2 = sidereon.gnss_turn_limits(law_bds2)
    assert limits_bds2.low_beta is not None
    assert limits_bds2.low_beta.mode == sidereon.AttitudeMode.ORBIT_NORMAL
    assert limits_bds2.low_beta.limit.kind == "hysteresis"
    assert limits_bds2.low_beta.limit.enter_rad is not None
    assert limits_bds2.low_beta.limit.exit_rad is not None

    assert sidereon.EclipseSeasonLimit.PENUMBRA.kind == "penumbra"
    assert sidereon.EclipseSeasonLimit.UMBRA.kind == "umbra"
    beta_lim = sidereon.EclipseSeasonLimit.beta(math.radians(10.0))
    assert beta_lim.kind == "beta"
    assert beta_lim.limit_rad == math.radians(10.0)


def test_eclipse_and_turn_seasons_and_constellation_parallel():
    fx = _fx()
    start_s = hex_to_f64(fx["start_s"])
    end_s = hex_to_f64(fx["end_s"])

    orbit0 = sidereon.EcksteinHechlerPropagator.from_mean_elements(
        start_s,
        sidereon.CircularElements(
            26_560.0, 0.003, -0.004, math.radians(55.0), 0.0, 0.4
        ),
        sidereon.ZonalHarmonics.earth(),
    )
    orbit1 = sidereon.EcksteinHechlerPropagator.from_mean_elements(
        start_s,
        sidereon.CircularElements(
            26_560.0, 0.0, 0.0, math.radians(55.0), math.radians(60.0), 0.0
        ),
        sidereon.ZonalHarmonics.earth(),
    )
    traj0 = sidereon.OrbitAttitudeTrajectory.from_eckstein_hechler(orbit0)
    traj1 = sidereon.OrbitAttitudeTrajectory.from_eckstein_hechler(orbit1)

    seasons = sidereon.eclipse_seasons(traj0, start_s, end_s)
    assert len(seasons) == fx["season_count"]
    s0 = seasons[0]
    assert float(s0.span.entry_s).hex() == hex_to_f64(fx["first_entry_s"]).hex()
    assert float(s0.span.exit_s).hex() == hex_to_f64(fx["first_exit_s"]).hex()
    assert (
        float(s0.span.min_abs_beta_rad).hex()
        == hex_to_f64(fx["first_min_abs_beta_rad"]).hex()
    )
    assert (
        float(s0.span.min_abs_beta_epoch_s).hex()
        == hex_to_f64(fx["first_min_abs_beta_epoch_s"]).hex()
    )
    assert s0.span.duration_s() == s0.span.exit_s - s0.span.entry_s
    assert len(s0.passes) == fx["first_pass_count"]
    longest = s0.longest_pass()
    assert longest is not None
    assert (
        float(longest.deepest_s).hex() == hex_to_f64(fx["longest_pass_deepest_s"]).hex()
    )
    assert (
        float(longest.duration_s).hex()
        == hex_to_f64(fx["longest_pass_duration_s"]).hex()
    )
    assert (
        float(longest.umbra_duration_s).hex()
        == hex_to_f64(fx["longest_pass_umbra_duration_s"]).hex()
    )

    law_iif = sidereon.GnssAttitudeLaw.for_block(sidereon.GnssBlock.GPS_IIF)
    law_iii = sidereon.GnssAttitudeLaw.for_block(sidereon.GnssBlock.GPS_III)
    fast_opts = sidereon.SeasonOptions().with_shadow_passes(False)

    turns = sidereon.gnss_turn_seasons(law_iif, traj0, start_s, end_s)
    with pytest.raises(sidereon.SeasonError, match="shadow_passes"):
        sidereon.gnss_turn_seasons(law_iif, traj0, start_s, end_s, fast_opts)
    assert len(turns.noon) == fx["turns_noon_count"]
    assert len(turns.midnight) == fx["turns_midnight_count"]
    assert (
        float(turns.noon[0].span.entry_s).hex()
        == hex_to_f64(fx["turns_noon_0_entry_s"]).hex()
    )
    assert (
        float(turns.noon[0].span.exit_s).hex()
        == hex_to_f64(fx["turns_noon_0_exit_s"]).hex()
    )
    assert (
        float(turns.midnight[0].span.entry_s).hex()
        == hex_to_f64(fx["turns_midnight_0_entry_s"]).hex()
    )

    laws = [law_iif, law_iii, None]
    trajs = [traj0, traj1, traj1]
    serial = sidereon.constellation_seasons_serial(
        laws, trajs, start_s, end_s, fast_opts
    )
    parallel = sidereon.constellation_seasons_parallel(
        laws, trajs, start_s, end_s, fast_opts
    )
    assert serial == parallel
    assert isinstance(serial[1], sidereon.SatelliteSeasons)
    assert (
        float(serial[1].eclipse[0].span.entry_s).hex()
        == hex_to_f64(fx["constellation_sat1_eclipse_entry_s"]).hex()
    )
    assert (
        float(serial[1].turns.noon[0].span.entry_s).hex()
        == hex_to_f64(fx["constellation_sat1_noon_entry_s"]).hex()
    )
    assert isinstance(serial[2], sidereon.SatelliteSeasons)
    assert serial[2].turns.noon == []
    assert serial[2].turns.midnight == []

    # Callable trajectory and per-satellite failure isolation.
    cb_seasons = sidereon.eclipse_seasons(
        lambda t_s: traj0.sample(t_s), start_s, end_s, fast_opts
    )
    assert cb_seasons == serial[0].eclipse

    mixed = sidereon.constellation_seasons_serial(
        [law_iif, law_iii],
        [traj0, lambda _t: None],
        start_s,
        end_s,
        fast_opts,
    )
    assert isinstance(mixed[0], sidereon.SatelliteSeasons)
    assert isinstance(mixed[1], sidereon.SeasonError)
    assert mixed[1].detail["kind"] == "trajectory_unavailable"

    with pytest.raises(sidereon.SeasonError) as exc_info:
        sidereon.eclipse_seasons(traj0, end_s, start_s)
    assert exc_info.value.detail["kind"] == "invalid_input"


@pytest.mark.parametrize("satellites", [0, 1])
@pytest.mark.parametrize(
    "search",
    [sidereon.constellation_seasons_serial, sidereon.constellation_seasons_parallel],
)
def test_the_seasons_of_a_constellation_refuse_a_reversed_window(search, satellites):
    orbit = sidereon.EcksteinHechlerPropagator.from_mean_elements(
        0.0,
        sidereon.CircularElements(
            26_560.0, 0.003, -0.004, math.radians(55.0), 0.0, 0.4
        ),
        sidereon.ZonalHarmonics.earth(),
    )
    trajectory = sidereon.OrbitAttitudeTrajectory.from_eckstein_hechler(orbit)
    laws, trajectories = [None] * satellites, [trajectory] * satellites
    with pytest.raises(sidereon.SeasonError) as error:
        search(laws, trajectories, 10.0, 0.0)
    assert error.value.detail["kind"] == "invalid_input"
    assert error.value.detail["field"] == "end_s"
    assert error.value.detail["reason"] == "before start_s"
    assert len(search(laws, trajectories, 0.0, 0.0)) == satellites
