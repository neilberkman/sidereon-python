"""The covariance and the error ellipse of a geometry, without a solve."""

import numpy as np
import pytest
import sidereon as s

RECEIVER = s.Wgs84Geodetic(0.9, 0.3, 120.0)
DIRECTIONS = [(10.0, 70.0), (80.0, 25.0), (150.0, 40.0), (230.0, 15.0), (310.0, 55.0)]
WEIGHTS = np.array([1.0, 0.5, 0.8, 0.25, 0.9])


def rows():
    return np.array(
        [s.line_of_sight_from_az_el_deg(az, el, RECEIVER) for az, el in DIRECTIONS]
    )


def cofactor(weights):
    design = np.hstack([-rows(), np.ones((len(DIRECTIONS), 1))])
    return np.linalg.inv(design.T @ np.diag(weights) @ design)


def test_a_line_of_sight():
    turn = s.ecef_to_enu_rotation(RECEIVER.lat_rad, RECEIVER.lon_rad)
    np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-15)
    az, el = np.radians(DIRECTIONS).T
    enu = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]).T
    np.testing.assert_allclose(rows() @ turn.T, enu, atol=1e-14)
    with pytest.raises(ValueError, match="lon_rad must be finite"):
        s.ecef_to_enu_rotation(0.0, np.inf)
    with pytest.raises(ValueError, match="invalid DOP input"):
        s.line_of_sight_from_az_el_deg(np.nan, 10.0, RECEIVER)


@pytest.mark.parametrize("weights", [None, WEIGHTS], ids=["unit", "weighted"])
def test_the_cofactor_matrix(weights):
    expected = cofactor(np.ones(5) if weights is None else weights)
    found = s.geometry_cofactor(rows(), RECEIVER, weights)
    np.testing.assert_allclose(found.state, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(found.position_ecef, found.state[:3, :3])
    turn = s.ecef_to_enu_rotation(RECEIVER.lat_rad, RECEIVER.lon_rad)
    enu = turn @ expected[:3, :3] @ turn.T
    np.testing.assert_allclose(found.position_enu, enu, atol=1e-10)

    dop = s.gnss_dop_with_convention(
        rows(), RECEIVER, s.EnuConvention.GEODETIC_NORMAL, weights
    )
    assert dop.vdop == pytest.approx(np.sqrt(found.position_enu[2, 2]), rel=1e-12)
    assert dop.tdop == pytest.approx(np.sqrt(found.state[3, 3]), rel=1e-12)
    radial = s.geometry_cofactor(
        rows(), RECEIVER, weights, convention="geocentric_radial"
    )
    np.testing.assert_array_equal(radial.state, found.state)
    assert np.any(radial.position_enu != found.position_enu)


def test_the_cofactor_matrix_of_design_rows():
    design = np.hstack([-rows(), np.ones((len(DIRECTIONS), 1))])
    turn = s.ecef_to_enu_rotation(RECEIVER.lat_rad, RECEIVER.lon_rad)
    found = s.geometry_cofactor_from_design_rows(design, turn, WEIGHTS)
    same = s.geometry_cofactor(rows(), RECEIVER, WEIGHTS)
    np.testing.assert_allclose(found.state, same.state, rtol=1e-12)
    np.testing.assert_allclose(found.position, same.position_ecef, rtol=1e-12)
    np.testing.assert_allclose(found.position_rotated, same.position_enu, atol=1e-10)

    plane = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, 0.2, 1.0]])
    flat = s.geometry_cofactor_from_design_rows(plane, np.eye(3))
    assert flat.state.shape == (3, 3)
    np.testing.assert_allclose(flat.state, np.linalg.inv(plane.T @ plane), atol=1e-12)
    assert not flat.position[2].any()
    with pytest.raises(ValueError, match="at least 3 rows"):
        s.geometry_cofactor_from_design_rows(plane[:2], np.eye(3))
    with pytest.raises(ValueError, match="position columns and a clock column"):
        s.geometry_cofactor_from_design_rows(np.ones((6, 5)), np.eye(3))


def test_the_covariance_and_the_ellipse():
    variance = 4.0
    found = s.position_covariance_from_geometry(rows(), RECEIVER, variance)
    unit = s.geometry_cofactor(rows(), RECEIVER)
    np.testing.assert_allclose(found.ecef_m2, variance * unit.position_ecef, rtol=1e-12)
    np.testing.assert_allclose(found.enu_m2, variance * unit.position_enu, rtol=1e-12)
    np.testing.assert_allclose(
        s.rotate_covariance_ecef_to_enu(found.ecef_m2, RECEIVER),
        found.enu_m2,
        atol=1e-9,
    )

    ellipse = s.error_ellipse_from_geometry(rows(), RECEIVER, variance, 0.95)
    other = s.horizontal_error_ellipse(found.enu_m2, 0.95)
    scale = -2.0 * np.log(0.05)
    minor, major = np.sqrt(scale * np.linalg.eigvalsh(found.enu_m2[:2, :2]))
    for result in (ellipse, other):
        assert result.confidence == 0.95
        assert result.chi_square_scale == pytest.approx(scale, rel=1e-9)
        assert result.semi_major_m == pytest.approx(major, rel=1e-9)
        assert result.semi_minor_m == pytest.approx(minor, rel=1e-9)
    direction = [np.cos(ellipse.orientation_rad), np.sin(ellipse.orientation_rad)]
    assert np.sqrt(
        scale * (direction @ found.enu_m2[:2, :2] @ direction)
    ) == pytest.approx(major, rel=1e-9)


def test_a_geometry_that_gives_no_covariance():
    for call in (
        lambda los, **k: s.geometry_cofactor(los, RECEIVER, **k),
        lambda los, **k: s.position_covariance_from_geometry(los, RECEIVER, 1.0, **k),
        lambda los, **k: s.error_ellipse_from_geometry(los, RECEIVER, 1.0, 0.5, **k),
    ):
        with pytest.raises(ValueError, match="at least four geometry rows"):
            call(rows()[:3])
        with pytest.raises(s.SolveError):
            call(np.repeat(rows()[:1], 5, axis=0))
        with pytest.raises(ValueError, match="same length"):
            call(rows(), weights=np.ones(4))
    with pytest.raises(ValueError, match="range_variance_scale_m2"):
        s.position_covariance_from_geometry(rows(), RECEIVER, -1.0)
    with pytest.raises(ValueError, match="confidence"):
        s.horizontal_error_ellipse(np.eye(3), 1.0)
