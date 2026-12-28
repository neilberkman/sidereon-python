"""Frame conversions with tables and polar motion of the caller, and at any epoch."""

import numpy as np
import pytest
import sidereon as s

PERMISSIVE = s.ValidityMode.PERMISSIVE
DAY_US = 86_400_000_000
EPOCH = s.Instant.from_utc(2020, 6, 25, 9)
FAR = s.Instant.from_utc(2100, 1, 1)
US = np.array([EPOCH.unix_micros, EPOCH.unix_micros + DAY_US], dtype=np.int64)
FAR_US = np.array([EPOCH.unix_micros, FAR.unix_micros], dtype=np.int64)
POSITION = np.array([[7000.0, -1200.0, 3400.0], [-6500.0, 2300.0, 1500.0]])
VELOCITY = np.array([[1.0, 7.0, 0.5], [2.0, -6.0, 3.0]])
POLE = s.PolarMotion.from_arcseconds(0.1, 0.4)


def test_teme_and_gcrs_states_are_inverse():
    gcrs = s.teme_to_gcrs(POSITION, VELOCITY, US)
    teme = s.gcrs_to_teme(gcrs.position_km, gcrs.velocity_km_s, US)
    np.testing.assert_allclose(teme.position_km, POSITION, rtol=0, atol=1e-9)
    np.testing.assert_allclose(teme.velocity_km_s, VELOCITY, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        s.gcrs_to_teme(POSITION, VELOCITY[:1], US)


def test_the_built_in_tables_can_be_stated():
    tables = s.TimeTables.embedded()
    for stated, plain in [
        (s.gcrs_to_itrs(POSITION, US, tables=tables), s.gcrs_to_itrs(POSITION, US)),
        (s.itrs_to_gcrs(POSITION, US, tables=tables), s.itrs_to_gcrs(POSITION, US)),
        (
            s.teme_to_gcrs(POSITION, VELOCITY, US, tables=tables).position_km,
            s.teme_to_gcrs(POSITION, VELOCITY, US).position_km,
        ),
    ]:
        assert np.array_equal(stated, plain)


def test_tables_of_the_caller_take_effect():
    # UT1 later by 1 s turns the Earth by 15.04 arcseconds.
    def tables(offset):
        days = [s.Ut1Entry(59020 + day, offset) for day in range(10)]
        return s.TimeTables([s.LeapSecondEntry(57754, 37)], days)

    first = s.gcrs_to_itrs(POSITION, US, tables=tables(0.0))
    later = s.gcrs_to_itrs(POSITION, US, tables=tables(1.0))
    turned = np.linalg.norm(later - first, axis=1)
    radius = np.linalg.norm(POSITION[:, :2], axis=1)
    np.testing.assert_allclose(turned, radius * 7.292115e-5, rtol=2e-2)

    outside = np.array([s.Instant.from_utc(2021, 1, 1).unix_micros], dtype=np.int64)
    with pytest.raises(s.Ut1OutsideCoverageError):
        s.gcrs_to_itrs(POSITION[:1], outside, tables=tables(0.0))


def test_polar_motion():
    plain = s.gcrs_to_itrs(POSITION, US)
    turned = s.gcrs_to_itrs(POSITION, US, polar_motion=POLE)
    assert 1e-4 < np.abs(turned - plain).max() < 0.05
    each = s.gcrs_to_itrs(POSITION, US, polar_motion=[s.PolarMotion(0.0, 0.0), POLE])
    assert np.array_equal(each[0], plain[0])
    assert np.array_equal(each[1], turned[1])
    back = s.itrs_to_gcrs(turned, US, polar_motion=POLE)
    np.testing.assert_allclose(back, POSITION, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="same length"):
        s.gcrs_to_itrs(POSITION, US, polar_motion=[POLE])
    with pytest.raises(TypeError):
        s.itrs_to_gcrs(POSITION, US, polar_motion=0.1)


def test_the_rule_outside_the_ut1_table():
    for plain, stated in [
        (s.gcrs_to_itrs, s.gcrs_to_itrs_with_validity),
        (s.itrs_to_gcrs, s.itrs_to_gcrs_with_validity),
    ]:
        inside, reason = stated(POSITION, US)
        assert reason is None
        assert np.array_equal(inside, plain(POSITION, US))
        with pytest.raises(s.Ut1OutsideCoverageError):
            plain(POSITION, FAR_US)
        with pytest.raises(s.Ut1OutsideCoverageError):
            stated(POSITION, FAR_US)
        positions, reason = stated(POSITION, FAR_US, validity=PERMISSIVE)
        assert reason == "after_coverage"
        assert np.array_equal(positions[0], inside[0])
        assert np.isfinite(positions).all()


def test_matrices_at_an_epoch():
    resolved = EPOCH.time_scales_with_tables(s.TimeTables.embedded())
    for matrix in (
        s.gcrs_to_itrs_matrix,
        s.itrs_to_gcrs_matrix,
        s.mean_of_date_to_itrs_matrix,
        s.gcrs_to_true_of_date_matrix,
        s.gcrs_to_mean_of_date_matrix,
        s.teme_to_gcrs_matrix,
    ):
        rotation = matrix(EPOCH)
        assert np.array_equal(rotation, matrix(resolved)), matrix.__name__
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-14)
        with pytest.raises(TypeError):
            matrix(2459025.5)

    forward = s.gcrs_to_itrs_matrix(EPOCH, polar_motion=POLE)
    assert np.array_equal(forward.T, s.itrs_to_gcrs_matrix(EPOCH, polar_motion=POLE))
    moved = s.gcrs_to_itrs(POSITION, US, polar_motion=POLE)
    np.testing.assert_allclose(forward @ POSITION[0], moved[0], rtol=0, atol=1e-8)
    mean = s.mean_of_date_to_itrs_matrix(EPOCH) @ s.gcrs_to_mean_of_date_matrix(EPOCH)
    np.testing.assert_allclose(mean, s.gcrs_to_itrs_matrix(EPOCH), atol=1e-12)


def test_look_angles_from_positions():
    station = (47.0, 8.0, 0.4)
    fixed = s.gcrs_to_itrs(POSITION, US)
    from_gcrs = s.gcrs_to_topocentric(POSITION[0], *station, EPOCH)
    from_itrs = s.itrs_to_topocentric(fixed[0], *station)
    assert from_gcrs == pytest.approx(from_itrs, abs=1e-8)
    azimuth, elevation, distance = from_itrs
    assert 0.0 <= azimuth < 360.0 and -90.0 <= elevation <= 90.0 and distance > 0.0
    with pytest.raises(ValueError):
        s.itrs_to_topocentric(fixed[0], 91.0, 8.0, 0.4)


def test_with_ut1_validity():
    with pytest.raises(s.Ut1OutsideCoverageError):
        s.gcrs_to_itrs_matrix(FAR)
    matrix, reason = s.with_ut1_validity(
        FAR, s.gcrs_to_itrs_matrix, validity=PERMISSIVE
    )
    assert reason == "after_coverage"
    positions, _ = s.gcrs_to_itrs_with_validity(POSITION, FAR_US, validity=PERMISSIVE)
    np.testing.assert_allclose(matrix @ POSITION[1], positions[1], rtol=0, atol=1e-8)
    inside, reason = s.with_ut1_validity(EPOCH, s.gcrs_to_itrs_matrix)
    assert reason is None
    assert np.array_equal(inside, s.gcrs_to_itrs_matrix(EPOCH))

    calls = []
    with pytest.raises(s.Ut1OutsideCoverageError):
        s.with_ut1_validity(FAR, calls.append)
    assert calls == []

    def refuse(scales):
        raise KeyError(scales.jd_whole)

    with pytest.raises(KeyError):
        s.with_ut1_validity(EPOCH, refuse)


def test_eclipse_status_with_model():
    sun = [1.496e8, 0.0, 0.0]
    for model in (s.EarthShadowModel.SPHERICAL, s.EarthShadowModel.WGS84_OBLATE):
        assert s.status_with_model([-7000.0, 0.0, 0.0], sun, model) == (
            s.EclipseStatus.UMBRA
        )
        assert s.status_with_model([7000.0, 0.0, 0.0], sun, model) == (
            s.EclipseStatus.SUNLIT
        )
