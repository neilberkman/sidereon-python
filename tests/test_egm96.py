"""EGM96 geoid binding tests (genuine embedded 1-degree model)."""

import math

import numpy as np
import pytest
import sidereon


def test_undulation_height_round_trip():
    lat = math.radians(45.0)
    lon = math.radians(10.0)
    n = sidereon.egm96_undulation(lat, lon)
    # H = h - N and h = H + N are exact inverses through the same undulation.
    ortho = sidereon.egm96_orthometric_height_m(100.0, lat, lon)
    assert ortho == pytest.approx(100.0 - n)
    ellip = sidereon.egm96_ellipsoidal_height_m(ortho, lat, lon)
    assert ellip == pytest.approx(100.0)


def test_undulation_in_plausible_global_band():
    # EGM96 geoid undulation lies within roughly +/- 110 m globally.
    for lat_deg in (-80.0, -30.0, 0.0, 30.0, 80.0):
        for lon_deg in (0.0, 90.0, 180.0, 270.0):
            n = sidereon.egm96_undulation(math.radians(lat_deg), math.radians(lon_deg))
            assert -120.0 < n < 120.0


def test_the_plain_functions_read_egm96_and_the_coarse_ones_the_30_degree_grid():
    lat = math.radians(37.0)
    lon = math.radians(-122.0)
    fine = sidereon.egm96_undulation(lat, lon)
    coarse = sidereon.coarse_geoid_undulation(lat, lon)
    assert sidereon.geoid_undulation(lat, lon) == fine
    assert coarse != fine
    points = np.array([[lat, lon], [0.0, 0.0]])
    degrees = np.degrees(points)
    for function, scalar in (
        (sidereon.geoid_undulations_rad, sidereon.geoid_undulation),
        (sidereon.coarse_geoid_undulations_rad, sidereon.coarse_geoid_undulation),
    ):
        assert function(points).tolist() == [scalar(*point) for point in points]
    np.testing.assert_allclose(
        sidereon.coarse_geoid_undulations_deg(degrees),
        sidereon.coarse_geoid_undulations_rad(points),
        rtol=1e-12,
    )
    assert sidereon.orthometric_height_m(100.0, lat, lon) == 100.0 - fine
    assert sidereon.ellipsoidal_height_m(100.0, lat, lon) == 100.0 + fine
    assert sidereon.coarse_orthometric_height_m(100.0, lat, lon) == 100.0 - coarse
    assert sidereon.coarse_ellipsoidal_height_m(100.0, lat, lon) == 100.0 + coarse
