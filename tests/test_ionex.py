"""IONEX parse + slant-delay round-trip against the core golden, bit-exact.

The golden is the same JSON the Rust core asserts on. Numbers are stored as C99
hex-float literals and decoded with ``float.fromhex`` (NOT the big-endian bit
pattern helper in ``_helpers``). The golden certifies 0 ULP on
aarch64-apple-darwin, so every comparison is exact bit equality, not a tolerance.
"""

from __future__ import annotations

import json
import math
import os
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _load_golden():
    with open(os.path.join(CORE_FIXTURES, "ionex_golden.json")) as handle:
        return json.load(handle)


GOLDEN = _load_golden()


def _ionex_path():
    name = GOLDEN["ionex_file"]["name"]
    return os.path.join(CORE_FIXTURES, "ionex", name)


def _bits(value):
    """Little-endian IEEE-754 float64 byte pattern of a Python float."""
    return struct.pack("<d", value)


def _assert_bit_exact(got, want_hex, where):
    want = float.fromhex(want_hex)
    assert got == want, f"{where}: got {got!r}, want {want!r}"
    assert _bits(got) == _bits(want), f"{where}: not bit-identical"


@pytest.fixture(scope="module")
def grid_from_bytes():
    with open(_ionex_path(), "rb") as handle:
        return sidereon.load_ionex(handle.read())


@pytest.fixture(scope="module")
def grid_from_path():
    return sidereon.load_ionex(_ionex_path())


def test_load_ionex_accepts_bytes_and_path(grid_from_bytes, grid_from_path):
    # Both input forms reach the same parser; the parsed surface must agree.
    assert grid_from_bytes.exponent == grid_from_path.exponent
    np.testing.assert_array_equal(
        grid_from_bytes.lat_nodes_deg, grid_from_path.lat_nodes_deg
    )
    np.testing.assert_array_equal(grid_from_bytes.tec_maps, grid_from_path.tec_maps)
    np.testing.assert_array_equal(grid_from_bytes.tec_mask, grid_from_path.tec_mask)
    np.testing.assert_array_equal(grid_from_bytes.tec_valid, grid_from_path.tec_valid)


def test_parsed_grid_matches_golden(grid_from_bytes):
    expected = GOLDEN["ionex_file"]

    assert grid_from_bytes.exponent == int(round(expected["exponent"]))

    lat = grid_from_bytes.lat_nodes_deg
    assert lat.dtype == np.float64
    assert lat.shape == (len(expected["lat_arr"]),)
    for index, want_hex in enumerate(expected["lat_arr"]):
        _assert_bit_exact(float(lat[index]), want_hex, f"lat_arr[{index}]")

    lon = grid_from_bytes.lon_nodes_deg
    assert lon.dtype == np.float64
    assert lon.shape == (len(expected["lon_arr"]),)
    for index, want_hex in enumerate(expected["lon_arr"]):
        _assert_bit_exact(float(lon[index]), want_hex, f"lon_arr[{index}]")

    epochs = grid_from_bytes.map_epochs_j2000_s
    assert epochs.dtype == np.int64
    assert list(epochs) == list(expected["map_epochs_s"])

    tec = grid_from_bytes.tec_maps
    assert tec.dtype == np.float64
    maps_vtec = expected["maps_vtec"]
    assert tec.shape == (
        len(maps_vtec),
        len(maps_vtec[0]),
        len(maps_vtec[0][0]),
    )
    for ei, grid in enumerate(maps_vtec):
        for li, band in enumerate(grid):
            for oi, want_hex in enumerate(band):
                _assert_bit_exact(
                    float(tec[ei, li, oi]), want_hex, f"maps_vtec[{ei}][{li}][{oi}]"
                )

    assert grid_from_bytes.tec_mask.dtype == bool
    assert grid_from_bytes.tec_mask.shape == tec.shape
    assert np.all(grid_from_bytes.tec_mask)
    np.testing.assert_array_equal(grid_from_bytes.tec_mask, grid_from_bytes.tec_valid)
    assert not grid_from_bytes.has_rms
    assert not grid_from_bytes.has_height


def test_slant_delay_cases_bit_exact(grid_from_bytes):
    # The synthetic grid includes the hold-at-edge extension beyond RTKLIB coverage.
    cases = GOLDEN["cases"]
    assert len(cases) == 12
    expected = core_goldens()["measurements"]["delays"]["ionex"]
    for case, bits in zip(cases, expected, strict=True):
        inputs = case["inputs"]
        got = grid_from_bytes.slant_delay(
            float.fromhex(inputs["lat_deg"]),
            float.fromhex(inputs["lon_deg"]),
            float.fromhex(inputs["az_deg"]),
            float.fromhex(inputs["el_deg"]),
            int(inputs["epoch_s"]),
            float.fromhex(inputs["frequency_hz"]),
            # The golden set includes epochs outside the fixture's map span;
            # the pinned values are the documented hold-at-edge behavior, now
            # requested explicitly.
            hold_out_of_coverage=True,
        )
        assert _bits(got) == _bits(hex_to_f64(bits)), case["name"]


def test_slant_delay_matches_rtklib_iontec():
    name = "COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"
    directory = os.path.join(CORE_FIXTURES, "ionex")
    with open(os.path.join(directory, "rtklib_iontec_oracle.json")) as handle:
        oracle = json.load(handle)
    product = next(product for product in oracle["products"] if product["file"] == name)
    grid = sidereon.load_ionex(os.path.join(directory, name))
    frequencies = [hex_to_f64(bits) for bits in oracle["frequencies_hz"]]
    tested = set()

    for index, case in enumerate(product["cases"]):
        lat, lon, height, az, el = (hex_to_f64(bits) for bits in case["in"])
        if height != 0.0 or case["iontec"] != 1 or case["w"] is None:
            continue
        # Compare interpolated cells from every map with a nonzero weight.
        earlier, later = case["cells"]
        weight = hex_to_f64(case["w"][1])
        if not earlier[-1] or (weight != 0.0 and not later[-1]):
            continue
        radians = (lat, lon, az, el)
        degrees = tuple(math.degrees(angle) for angle in radians)
        # The public entry points take degrees. Use angles that retain the
        # oracle's radian bits through the degrees-to-radians conversion.
        round_trip = tuple(map(math.radians, degrees))
        if tuple(map(_bits, round_trip)) != tuple(map(_bits, radians)):
            continue
        utc_s, gpst_s, nanos = case["t"]
        epoch = sidereon.ClockInstant.from_nanos(
            sidereon.TimeScale.GPST, gpst_s * 1_000_000_000 + nanos
        )
        assert [row[1] for row in case["rescode"]] == oracle["frequencies_hz"]
        assert case["rescode"][0][2] == case["delay"]
        for frequency, (_l1_delay, _freq_hex, delay) in zip(
            frequencies, case["rescode"], strict=True
        ):
            expected = _bits(hex_to_f64(delay))
            instant_delay = grid.slant_delay_at_instant(*degrees, epoch, frequency)
            assert _bits(instant_delay) == expected, index
            if nanos == 0:
                scalar_delay = grid.slant_delay(*degrees, utc_s, frequency)
                assert _bits(scalar_delay) == expected, index
        tested.add(nanos)

    assert 0 in tested and any(tested)


def test_repr_and_dtypes(grid_from_bytes):
    assert "Ionex(" in repr(grid_from_bytes)
    assert grid_from_bytes.map_epochs_j2000_s.dtype == np.int64
    assert grid_from_bytes.tec_maps.dtype == np.float64
    assert grid_from_bytes.tec_maps.ndim == 3
    assert grid_from_bytes.tec_mask.dtype == bool
    assert grid_from_bytes.tec_valid.dtype == bool
    assert isinstance(grid_from_bytes.shell_height_km, float)
    assert isinstance(grid_from_bytes.exponent, int)


def test_slant_delay_rejects_invalid_elevation(grid_from_bytes):
    a_case = GOLDEN["cases"][0]["inputs"]
    with pytest.raises(ValueError):
        grid_from_bytes.slant_delay(
            float.fromhex(a_case["lat_deg"]),
            float.fromhex(a_case["lon_deg"]),
            float.fromhex(a_case["az_deg"]),
            999.0,
            int(a_case["epoch_s"]),
            float.fromhex(a_case["frequency_hz"]),
        )


def test_slant_delay_rejects_non_finite(grid_from_bytes):
    a_case = GOLDEN["cases"][0]["inputs"]
    with pytest.raises(ValueError):
        grid_from_bytes.slant_delay(
            float("nan"),
            float.fromhex(a_case["lon_deg"]),
            float.fromhex(a_case["az_deg"]),
            float.fromhex(a_case["el_deg"]),
            int(a_case["epoch_s"]),
            float.fromhex(a_case["frequency_hz"]),
        )


def test_load_ionex_malformed_raises_ionex_parse_error():
    # Malformed IONEX raises the product-specific IonexParseError (a ParseError),
    # not the SP3 parse error.
    assert issubclass(sidereon.IonexParseError, sidereon.ParseError)
    with pytest.raises(sidereon.IonexParseError):
        sidereon.load_ionex(b"this is not an IONEX file")


def test_to_ionex_string_round_trips_product(grid_from_bytes):
    reparsed = sidereon.load_ionex(grid_from_bytes.to_ionex_string().encode("utf-8"))

    assert reparsed.exponent == grid_from_bytes.exponent
    np.testing.assert_array_equal(reparsed.lat_nodes_deg, grid_from_bytes.lat_nodes_deg)
    np.testing.assert_array_equal(reparsed.lon_nodes_deg, grid_from_bytes.lon_nodes_deg)
    np.testing.assert_array_equal(
        reparsed.map_epochs_j2000_s, grid_from_bytes.map_epochs_j2000_s
    )
    np.testing.assert_array_equal(reparsed.tec_maps, grid_from_bytes.tec_maps)
    np.testing.assert_array_equal(reparsed.rms_maps, grid_from_bytes.rms_maps)
    np.testing.assert_array_equal(reparsed.tec_mask, grid_from_bytes.tec_mask)
    np.testing.assert_array_equal(reparsed.tec_valid, grid_from_bytes.tec_valid)


def test_extraction_constructor_roundtrip_retaining_optional_map_distinctions(
    grid_from_bytes,
):
    # Extract fields from parsed product with absent optional maps
    assert not grid_from_bytes.has_rms
    assert not grid_from_bytes.has_height
    assert grid_from_bytes.rms_maps.shape == (0, 0, 0)
    assert grid_from_bytes.rms_mask.shape == (0, 0, 0)
    assert grid_from_bytes.height_maps.shape == (0, 0, 0)
    assert grid_from_bytes.height_mask.shape == (0, 0, 0)

    # Reconstruct TecGridSamples transparently using the extracted arrays
    samples = sidereon.TecGridSamples(
        map_epochs_j2000_s=grid_from_bytes.map_epochs_j2000_s,
        lat_nodes_deg=grid_from_bytes.lat_nodes_deg,
        lon_nodes_deg=grid_from_bytes.lon_nodes_deg,
        dlat_deg=grid_from_bytes.dlat_deg,
        dlon_deg=grid_from_bytes.dlon_deg,
        shell_height_km=grid_from_bytes.shell_height_km,
        base_radius_km=grid_from_bytes.base_radius_km,
        exponent=grid_from_bytes.exponent,
        tec_maps=grid_from_bytes.tec_maps,
        rms_maps=grid_from_bytes.rms_maps,
        height_maps=grid_from_bytes.height_maps,
        tec_mask=grid_from_bytes.tec_mask,
        rms_mask=grid_from_bytes.rms_mask,
        height_mask=grid_from_bytes.height_mask,
        header=grid_from_bytes.header,
    )
    reconstructed = sidereon.Ionex.from_samples(samples)

    assert not reconstructed.has_rms
    assert not reconstructed.has_height
    assert reconstructed.rms_maps.shape == (0, 0, 0)
    assert reconstructed.rms_mask.shape == (0, 0, 0)
    assert reconstructed.height_maps.shape == (0, 0, 0)
    assert reconstructed.height_mask.shape == (0, 0, 0)
    assert reconstructed.exponent == grid_from_bytes.exponent
    np.testing.assert_array_equal(
        reconstructed.lat_nodes_deg, grid_from_bytes.lat_nodes_deg
    )
    np.testing.assert_array_equal(
        reconstructed.lon_nodes_deg, grid_from_bytes.lon_nodes_deg
    )
    np.testing.assert_array_equal(
        reconstructed.map_epochs_j2000_s, grid_from_bytes.map_epochs_j2000_s
    )
    np.testing.assert_array_equal(reconstructed.tec_maps, grid_from_bytes.tec_maps)
    np.testing.assert_array_equal(reconstructed.tec_mask, grid_from_bytes.tec_mask)
