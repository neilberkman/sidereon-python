"""Vertical and slant electron content from a regular grid of the caller."""

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import sidereon as s
from _helpers import CORE_FIXTURES

L1 = 1575.42e6
EPOCH = 1_704_067_200_000_000_000
STEP = 3_600_000_000_000
RADIUS = 6_371_000.0


def number(bits):
    return struct.unpack(">d", int(bits, 16).to_bytes(8, "big"))[0]


@lru_cache(maxsize=None)
def reference():
    path = Path(CORE_FIXTURES) / "tec_grid" / "tec_grid.json"
    data = json.loads(path.read_text("utf-8"))
    axes = [
        np.array([number(bits) for bits in data[name]])
        for name in ("epochs_bits", "lats_bits", "lons_bits")
    ]
    values = np.array([number(bits) for bits in data["values_bits"]])
    grid = s.TecGrid(*axes, values.reshape([len(axis) for axis in axes]))
    return grid, data["regular_grid_probes"]


def small(mask=None):
    """20 TECU at the first epoch and 30 at the second, a node for every 10 degrees."""
    latitudes, longitudes = np.arange(-80.0, 81.0, 10.0), np.arange(-180.0, 181.0, 10.0)
    values = np.empty((2, len(latitudes), len(longitudes)))
    values[0], values[1] = 20.0, 30.0
    return s.TecGrid([EPOCH, EPOCH + STEP], latitudes, longitudes, values, mask)


def spherical(xyz):
    x, y, z = xyz
    distance = math.sqrt(x * x + y * y + z * z)
    longitude = math.degrees(math.atan2(y, x))
    return longitude, math.degrees(math.asin(z / distance)), distance - RADIUS


def test_the_grid_gives_the_reference_values():
    grid, probes = reference()
    for probe in probes:
        epoch, latitude, longitude = map(number, probe["point_bits"])
        found = grid.vertical_tec(int(epoch), latitude, longitude)
        assert found.value == number(probe["value_bits"])
        assert found.degraded is None


def test_the_value_is_between_the_epochs():
    grid = small()
    assert grid.vertical_tec(EPOCH + STEP // 4, 5.0, 5.0).value == pytest.approx(22.5)
    assert grid.values.shape == (2, 17, 37)
    assert grid.mask.all()
    assert grid.epochs_ns.tolist() == [EPOCH, EPOCH + STEP]


def missing_node():
    mask = np.ones((2, 17, 37), dtype=bool)
    mask[0, 8, 18] = False
    return small(mask)


def test_a_missing_node_is_an_error_or_left_out():
    grid = missing_node()
    assert math.isnan(grid.values[0, 8, 18])
    assert not grid.mask[0, 8, 18]
    with pytest.raises(s.SolveError, match="not available"):
        grid.vertical_tec(EPOCH, 5.0, 5.0)
    around = grid.vertical_tec(EPOCH, 5.0, 5.0, s.IonexMissingNodePolicy.RENORMALIZE)
    assert around.value == pytest.approx(20.0)
    assert around.degraded.earlier.missing_00


def test_the_slant_content_follows_the_elevation():
    grid = small()
    receiver = [RADIUS, 0.0, 0.0]
    above = grid.slant_tec_xyz(EPOCH, receiver, [2.6e7, 0.0, 0.0], spherical)
    assert above.vertical_tecu == above.slant_tecu == pytest.approx(20.0)
    elevation = math.radians(30.0)
    low = [RADIUS + 2e7 * math.sin(elevation), 2e7 * math.cos(elevation), 0.0]
    slant = grid.slant_tec_xyz(EPOCH, receiver, low, spherical)
    ratio = RADIUS / (RADIUS + 450_000.0) * math.cos(elevation)
    factor = 1.0 / math.sqrt(1.0 - ratio * ratio)
    assert slant.slant_tecu == pytest.approx(20.0 * factor, rel=1e-9)
    delay = grid.slant_delay_xyz(EPOCH, receiver, low, L1, spherical)
    expected = 40.308193e16 * slant.slant_tecu / L1**2
    assert delay.value == pytest.approx(expected, rel=1e-14)
    higher = grid.slant_tec_xyz(
        EPOCH, receiver, low, spherical, shell_height_m=1_000_000.0
    )
    assert higher.slant_tecu < slant.slant_tecu
    limited = grid.slant_tec_xyz(
        EPOCH, receiver, low, spherical, min_elevation_rad=math.pi / 2
    )
    assert limited.slant_tecu == pytest.approx(20.0)


def test_the_point_is_converted_by_the_caller():
    grid = small()
    receiver, satellite = [RADIUS, 0.0, 0.0], [2.6e7, 0.0, 0.0]
    points = []

    def first_without_coordinates(xyz):
        points.append(np.linalg.norm(xyz))
        return spherical(xyz) if len(points) > 1 else (math.nan, 0.0, 0.0)

    found = grid.slant_tec_xyz(EPOCH, receiver, satellite, first_without_coordinates)
    assert found.vertical_tecu == pytest.approx(20.0)
    assert points == pytest.approx([RADIUS + 450_000.0, RADIUS])

    def failing(xyz):
        raise KeyError("no coordinates")

    with pytest.raises(KeyError, match="no coordinates"):
        grid.slant_tec_xyz(EPOCH, receiver, satellite, failing)
    with pytest.raises(KeyError, match="no coordinates"):
        grid.slant_delay_xyz(EPOCH, receiver, satellite, L1, failing)


def test_a_missing_node_marks_the_delay():
    grid = missing_node()
    ray = (EPOCH, [RADIUS, 0.0, 0.0], [2.6e7, 0.0, 0.0])
    renormalize = {"missing_nodes": s.IonexMissingNodePolicy.RENORMALIZE}

    def beside(xyz):
        return 5.0, 5.0, 0.0

    with pytest.raises(s.SolveError, match="not available"):
        grid.slant_delay_xyz(*ray, L1, beside)
    assert grid.slant_delay_xyz(*ray, L1, beside, **renormalize).degraded is not None
    assert grid.slant_tec_xyz(*ray, beside, **renormalize).degraded is not None


def test_bad_values_are_refused():
    grid = small()
    with pytest.raises(ValueError, match="out of TEC grid bounds"):
        grid.vertical_tec(EPOCH + 2 * STEP, 0.0, 0.0)
    ray = ([RADIUS, 0.0, 0.0], [2.6e7, 0.0, 0.0])
    with pytest.raises(ValueError, match="frequency_hz"):
        grid.slant_delay_xyz(EPOCH, *ray, 0.0, spherical)
    with pytest.raises(ValueError, match="shell_height_m"):
        grid.slant_tec_xyz(EPOCH, *ray, spherical, shell_height_m=-1.0)
    axes = ([0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="does not match the axes"):
        s.TecGrid(*axes, np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="strictly increasing"):
        s.TecGrid([1.0, 0.0], *axes[1:], np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="mask"):
        s.TecGrid(*axes, np.full((2, 2, 2), math.nan))
