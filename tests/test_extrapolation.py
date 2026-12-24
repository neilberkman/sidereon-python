"""States outside the records of a precise product are refused, unless stated."""

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES
from test_broadcast_fallback import _first_epoch_config

L1_HZ = 1_575.42e6
C_M_S = 299_792_458.0
RECEIVER = np.array(_first_epoch_config().initial_guess[:3])


@pytest.fixture(scope="module")
def sp3():
    with open(
        f"{CORE_FIXTURES}/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3", "rb"
    ) as handle:
        return s.load_sp3(handle.read())


@pytest.fixture(scope="module")
def sources(sp3):
    samples = s.PreciseEphemerisSamples.from_samples(sp3.precise_ephemeris_samples())
    return {
        "sp3": sp3,
        "samples": samples,
        "interpolant": s.PreciseEphemerisInterpolant.from_sp3(sp3),
    }


def _last(sp3):
    return float(sp3.epochs_j2000_seconds[-1])


def _states(source, satellite, epoch):
    return source.observable_states_at_shared_j2000_s([satellite], epoch)


def test_states_outside_the_records(sp3, sources):
    last = _last(sp3)
    for source in sources.values():
        assert source.extrapolate is False
        allowed = source.with_extrapolate(True)
        assert allowed.extrapolate is True and source.extrapolate is False
        assert allowed.with_extrapolate(False).extrapolate is False
    inside = sp3.interpolate("G05", np.array([last]))
    assert np.isfinite(inside.position_m).all()
    late = np.array([last + 300.0])
    with pytest.raises(s.SolveError, match="out of range"):
        sp3.interpolate("G05", late)
    state = sp3.with_extrapolate(True).interpolate("G05", late)
    assert 1e5 < np.linalg.norm(state.position_m - inside.position_m) < 2e6
    interpolant = sources["interpolant"]
    with pytest.raises(s.SolveError, match="out of range"):
        interpolant.position_at_j2000_seconds("G05", late[0])
    allowed = interpolant.with_extrapolate(True)
    np.testing.assert_array_equal(
        allowed.position_at_j2000_seconds("G05", late[0]).position_m,
        state.position_m[0],
    )


def test_an_artifact_is_opened_with_the_choice(sp3, tmp_path):
    data = sp3.precise_interpolant_artifact_bytes()
    path = tmp_path / "store"
    path.write_bytes(data)
    late = _last(sp3) + 300.0
    opens = s.PreciseInterpolantArtifact
    checksum = opens.from_bytes(data).checksum64
    for open_artifact in (
        lambda **k: opens.from_bytes(data, **k),
        lambda **k: opens.from_path(path, **k),
        lambda **k: opens.from_path_attested(path, checksum, **k),
    ):
        artifact = open_artifact()
        assert artifact.extrapolate is False
        with pytest.raises(s.SolveError, match="out of range"):
            artifact.position_at_j2000_seconds("G05", late)
        artifact = open_artifact(extrapolate=True)
        assert artifact.extrapolate is True
        artifact.position_at_j2000_seconds("G05", late)


def test_predictions_outside_the_records(sp3):
    late = _last(sp3) + 300.0
    with pytest.raises(s.SolveError, match="out of range"):
        s.observe(sp3, "G05", RECEIVER, late, L1_HZ)
    allowed = s.observe(sp3, "G05", RECEIVER, late, L1_HZ, extrapolate=True)
    assert allowed.geometric_range_m > 2e7

    requests = [s.RangePredictionRequest("G05", RECEIVER, late)]
    with pytest.raises(s.SolveError, match="out of range"):
        s.predict_ranges(sp3, requests)
    assert len(s.predict_ranges(sp3, requests, extrapolate=True)) == 1

    receivers, epochs = RECEIVER.reshape(1, 3), np.array([late])
    batch = s.observe_batch(sp3, ["G05"], receivers, epochs, L1_HZ, extrapolate=True)
    assert batch[0].geometric_range_m == allowed.geometric_range_m
    with pytest.raises(s.SolveError, match="out of range"):
        s.observe_batch(sp3, ["G05"], receivers, epochs, L1_HZ)


def _config(sp3, epoch):
    interpolant = s.PreciseEphemerisInterpolant.from_sp3(sp3).with_extrapolate(True)
    observations = []
    for satellite in sp3.satellites:
        if satellite[0] != "G":
            continue
        seen = s.observe(sp3, satellite, RECEIVER, epoch, L1_HZ, extrapolate=True)
        clock = interpolant.position_at_j2000_seconds(satellite, epoch).clock_s
        if seen.elevation_deg < 10.0 or clock is None:
            continue
        code = seen.geometric_range_m - C_M_S * clock
        observations.append(s.SppObservation(satellite, code))
    return s.SppConfig(
        observations=observations,
        t_rx_j2000_s=epoch,
        t_rx_second_of_day_s=0.0,
        day_of_year=177.0,
        initial_guess=[*RECEIVER, 0.0],
        corrections=s.SppCorrections(ionosphere=False, troposphere=False),
    )


def test_a_solve_names_the_satellites_it_extrapolated(sp3):
    last = _last(sp3)
    start = RECEIVER.tolist()
    for epoch, outside in ((last - 7200.0, False), (last + 300.0, True)):
        config = _config(sp3, epoch)
        solution = s.solve_spp(sp3, config)
        assert len(solution.used_sats) >= 5
        expected = solution.used_sats if outside else []
        assert solution.extrapolated_sats == expected
        static = s.solve_static(
            sp3,
            [s.StaticEpoch(config)],
            s.StaticSolveOptions(initial_position_m=start),
        )
        assert static.extrapolated_sats == [expected]
        rates = [s.VelocityObservation(sat, 0.0, L1_HZ) for sat in solution.used_sats]
        velocity = s.solve_velocity(sp3, rates, RECEIVER, epoch)
        assert velocity.extrapolated_sats == expected
