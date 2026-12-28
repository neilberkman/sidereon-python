"""SPK (JPL/NAIF DAF `.bsp`) ephemeris-kernel binding tests.

Proves the Python `Spk` surface end-to-end against the same Type 21 kernel the
core asserts on (`real_type21_kernel_matches_cspice_reference` in
`sidereon-core/src/astro/spk.rs`), so a query through Python reproduces the
CSPICE reference state. Also covers segment metadata, path vs bytes loading,
and the malformed-input error path.
"""

import gzip
import os
import pathlib
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, FIXTURES

SPK_FIXTURES = os.path.join(FIXTURES, "spk")
EROS_TYPE21 = os.path.join(SPK_FIXTURES, "horizons_eros_type21.bsp")

# NAIF ids for the Type 21 Eros kernel.
EROS = 20000433
SUN = 10

# (et seconds past J2000 TDB, [x, y, z, vx, vy, vz]) km, km/s, taken verbatim
# from the core's CSPICE reference set. A subset is enough to prove agreement.
REFERENCE = [
    (
        757339200.0,
        [
            198083634.33689928,
            56306354.00566181,
            67761020.0290685,
            -14.136880898003753,
            18.729945253375007,
            8.080580941541488,
        ],
    ),
    (
        765244800.0,
        [
            14324682.473833444,
            151855494.96957216,
            88809564.6055465,
            -29.543141519840074,
            1.384349579197926,
            -4.552338928064369,
        ],
    ),
    (
        788961600.0,
        [
            -2423286.488811064,
            -220785626.12491044,
            -125794359.14041424,
            20.360009383792537,
            -4.508637229520069,
            1.1193915696949732,
        ],
    ),
]


def test_load_spk_from_path_segment_metadata():
    spk = sidereon.load_spk(pathlib.Path(EROS_TYPE21))

    segments = spk.segments
    assert len(segments) == 1
    seg = segments[0]
    assert seg.target == EROS
    assert seg.center == SUN
    assert seg.data_type == 21
    assert seg.start_et < seg.stop_et
    assert spk.internal_name  # DAF header internal name is populated.
    assert "Spk(" in repr(spk)
    assert "SpkSegment(" in repr(seg)


def test_type21_state_matches_cspice_reference():
    spk = sidereon.load_spk(EROS_TYPE21)

    max_position_error = 0.0
    max_velocity_error = 0.0
    for et, expected in REFERENCE:
        state = spk.state(EROS, SUN, et)
        assert state.target == EROS
        assert state.center == SUN
        pos = np.asarray(state.position_km, dtype=np.float64)
        vel = state.velocity_km_s
        assert vel is not None, "Type 21 segment must yield velocity"
        vel = np.asarray(vel, dtype=np.float64)
        assert pos.shape == (3,)
        assert vel.shape == (3,)
        max_position_error = max(
            max_position_error, float(np.max(np.abs(pos - expected[:3])))
        )
        max_velocity_error = max(
            max_velocity_error, float(np.max(np.abs(vel - expected[3:])))
        )

    # Same ~1-ULP bar the core asserts at these magnitudes (|pos|~2.2e8 km,
    # |vel|~20 km/s): position < 5e-8 km, velocity < 5e-15 km/s.
    assert max_position_error < 5e-8, max_position_error
    assert max_velocity_error < 5e-15, max_velocity_error


def test_load_spk_from_bytes_matches_path():
    with open(EROS_TYPE21, "rb") as handle:
        data = handle.read()

    spk = sidereon.load_spk(data)
    et, expected = REFERENCE[0]
    state = spk.state(EROS, SUN, et)
    np.testing.assert_allclose(
        np.asarray(state.position_km), expected[:3], rtol=0, atol=5e-8
    )


def test_unknown_body_raises_value_error():
    spk = sidereon.load_spk(EROS_TYPE21)
    with pytest.raises(ValueError):
        spk.state(999999, SUN, REFERENCE[0][0])


def test_bad_bytes_raise_parse_error_not_panic():
    with pytest.raises(sidereon.SpkParseError):
        sidereon.load_spk(b"this is not a DAF/SPK kernel")


def _f64_from_hex16(word: str) -> float:
    return struct.unpack(">d", struct.pack(">Q", int(word, 16)))[0]


def _f64_bits(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def _assert_spk_table_bit_exact(
    kernels: list[sidereon.Spk], table_path: pathlib.Path
) -> set[int]:
    lines = table_path.read_text(encoding="utf-8").splitlines()[1:]
    pool = sidereon.SpkKernels(kernels)
    seen_types: set[int] = set()
    for row in lines:
        fields = row.split()
        kind, target, center, frame = (int(fields[i]) for i in range(4))
        seen_types.add(kind)
        et = _f64_from_hex16(fields[4])
        expected = [int(fields[5 + i], 16) for i in range(6)]
        for kernel in kernels:
            state = kernel.state_in_frame(target, center, et, frame)
            actual = [
                _f64_bits(state.position_km[0]),
                _f64_bits(state.position_km[1]),
                _f64_bits(state.position_km[2]),
                _f64_bits(state.velocity_km_s[0]),
                _f64_bits(state.velocity_km_s[1]),
                _f64_bits(state.velocity_km_s[2]),
            ]
            assert actual == expected, (
                f"type {kind} target {target} center {center} frame {frame} et {et}"
            )
        pooled = pool.state_in_frame(target, center, et, frame)
        actual_pool = [
            _f64_bits(pooled.position_km[0]),
            _f64_bits(pooled.position_km[1]),
            _f64_bits(pooled.position_km[2]),
            _f64_bits(pooled.velocity_km_s[0]),
            _f64_bits(pooled.velocity_km_s[1]),
            _f64_bits(pooled.velocity_km_s[2]),
        ]
        assert actual_pool == expected
    return seen_types


def test_spk_segment_types_match_engine_cspice_bit_for_bit():
    core_spk = pathlib.Path(CORE_FIXTURES) / "spk"

    galileo = sidereon.load_spk(core_spk / "galileo_type1.bsp")
    seen_galileo = _assert_spk_table_bit_exact(
        [galileo], core_spk / "galileo_type1.txt"
    )
    assert seen_galileo == {1}

    little_bytes = gzip.decompress((core_spk / "segment_types.bsp.gz").read_bytes())
    big_bytes = gzip.decompress((core_spk / "segment_types_big.bsp.gz").read_bytes())
    little = sidereon.load_spk(little_bytes)
    big = sidereon.load_spk(big_bytes)

    seen_types = _assert_spk_table_bit_exact(
        [little, big], core_spk / "segment_types.txt"
    )
    assert seen_types == {1, 5, 8, 9, 12, 13, 14, 15, 17, 18, 19}
    assert {seg.data_type for seg in little.segments} == {
        1,
        5,
        8,
        9,
        12,
        13,
        14,
        15,
        17,
        18,
        19,
    }


def test_spk_unknown_frame_raises_typed_non_inertial_error():
    core_spk = pathlib.Path(CORE_FIXTURES) / "spk"
    little_bytes = gzip.decompress((core_spk / "segment_types.bsp.gz").read_bytes())
    little = sidereon.load_spk(little_bytes)
    seg = little.segments[0]

    with pytest.raises(sidereon.SolveError) as exc:
        little.state_in_frame(seg.target, seg.center, seg.start_et, 100_001)
    assert exc.value.detail["family"] == "spk"
    assert exc.value.detail["kind"] == "NonInertialFrameRotation"
    assert exc.value.detail["from"] == seg.frame
    assert exc.value.detail["to"] == 100_001


def test_one_segment_by_itself():
    path = pathlib.Path(EROS_TYPE21)
    data = path.read_bytes()
    kernel = sidereon.load_spk(data)
    segment = kernel.segments[0]
    for et, _ in REFERENCE:
        through_kernel = kernel.state(segment.target, segment.center, et)
        for source in (data, bytearray(data), path, str(path)):
            state = sidereon.spk_segment_state(source, segment, et)
            assert (state.target, state.center, state.frame) == (
                segment.target,
                segment.center,
                segment.frame,
            )
            assert np.array_equal(state.position_km, through_kernel.position_km)
            assert np.array_equal(state.velocity_km_s, through_kernel.velocity_km_s)

    with pytest.raises(sidereon.SolveError) as outside:
        sidereon.spk_segment_state(data, segment, segment.stop_et + 1.0e9)
    assert outside.value.detail["kind"] == "OutOfCoverage"
    with pytest.raises(sidereon.SpkParseError):
        sidereon.spk_segment_state(b"not a kernel", segment, REFERENCE[0][0])
    with pytest.raises(ValueError, match="spk_segment_state expects"):
        sidereon.spk_segment_state(3, segment, REFERENCE[0][0])
