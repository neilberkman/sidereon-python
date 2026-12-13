"""GPS Klobuchar delay against RTKLIB demo5 75a2e562 ionmodel."""

import json
import os
import struct

import sidereon
from _helpers import CORE_FIXTURES, hex_to_f64

GOLDEN = os.path.join(CORE_FIXTURES, "rtklib_media.json")


def _bits(x):
    return struct.unpack(">Q", struct.pack(">d", x))[0]


def _load():
    with open(GOLDEN) as fh:
        return json.load(fh)


def _case_args(case):
    return (
        [hex_to_f64(bits) for bits in case["alpha_bits"]],
        [hex_to_f64(bits) for bits in case["beta_bits"]],
        hex_to_f64(case["lat_deg_bits"]),
        hex_to_f64(case["lon_deg_bits"]),
        hex_to_f64(case["az_deg_bits"]),
        hex_to_f64(case["el_deg_bits"]),
        hex_to_f64(case["t_gps_s_bits"]),
    )


def test_klobuchar_native_matches_rtklib_l1_delay_bit_exact():
    golden = _load()
    f_l1 = hex_to_f64(golden["constants"]["f_l1_hz_bits"])
    cases = golden["klobuchar_native"]
    assert len(cases) == 11
    for case in cases:
        delay = sidereon.klobuchar_native(*_case_args(case), f_l1)
        assert _bits(delay) == int(case["rtklib_delay_l1_m_bits"], 16), case["name"]


def test_klobuchar_native_is_dispersive_in_frequency():
    # At a lower frequency the group delay is larger by exactly (f_l1 / f)^2.
    golden = _load()
    f_l1 = hex_to_f64(golden["constants"]["f_l1_hz_bits"])
    args = _case_args(golden["klobuchar_native"][0])
    d_l1 = sidereon.klobuchar_native(*args, f_l1)
    f_l2 = 1227.60e6
    d_l2 = sidereon.klobuchar_native(*args, f_l2)
    assert d_l2 > d_l1 > 0.0
    ratio = (f_l1 / f_l2) ** 2
    assert abs(d_l2 / d_l1 - ratio) < 1.0e-9
