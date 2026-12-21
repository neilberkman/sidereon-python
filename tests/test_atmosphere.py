"""NRLMSISE-00 neutral-atmosphere density.

`atmosphere_density` wraps `sidereon_core::astro::atmosphere`:
`nrlmsise00_with_lst` in daily-Ap mode and `gtd7d` with `Flags::metric()` and
`switches[9] = -1` when a 7-element 3-hour Ap history (`ap_array`) is supplied.
"""

import array
import math
import os
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

SPACE_WEATHER_FILE = os.path.join(
    CORE_FIXTURES, "space_weather", "SW-All-20260702-trim.csv"
)


def _bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(value)))[0]


def _assert_neutral_bits(actual: sidereon.NeutralDensity, expected: dict[str, str]):
    assert _bits(actual.density_kg_m3) == _bits(hex_to_f64(expected["density_kg_m3"]))
    assert _bits(actual.temperature_k) == _bits(hex_to_f64(expected["temperature_k"]))


def _ap_history_golden() -> dict:
    return core_goldens()["api_470_requests"]["atmosphere_ap_history"]


def test_metric_sea_level_matches_core_reference():
    # Mirrors sidereon-core's `nrlmsise00_metric_units` test: reference case 10,
    # sea level, lst pinned to 16.0 h. Total mass density 1.26106566 kg/m^3.
    out = sidereon.atmosphere_density(
        g_lat_deg=60.0,
        g_long_deg=-70.0,
        alt_km=0.0,
        year=0,
        doy=172,
        sec=29000.0,
        f107=150.0,
        f107a=150.0,
        ap=4.0,
        lst=16.0,
    )
    assert abs(out.density_kg_m3 - 1.26106566111855011) < 1.0e-6
    assert 270.0 < out.temperature_k < 290.0


def test_default_lst_is_derived_and_density_falls_with_altitude():
    # No lst supplied: the binding derives it from the core helper.
    def rho(alt_km):
        return sidereon.atmosphere_density(
            g_lat_deg=60.0,
            g_long_deg=-70.0,
            alt_km=alt_km,
            year=0,
            doy=172,
            sec=29000.0,
            f107=150.0,
            f107a=150.0,
            ap=4.0,
        )

    sea = rho(0.0)
    mid = rho(200.0)
    high = rho(400.0)
    for out in (sea, mid, high):
        assert out.density_kg_m3 > 0.0
        assert out.temperature_k > 0.0
    # Total mass density is monotonically decreasing with altitude here.
    assert sea.density_kg_m3 > mid.density_kg_m3 > high.density_kg_m3
    # Thermospheric temperature at 400 km is hot.
    assert 500.0 < high.temperature_k < 1500.0


def test_altitude_above_model_domain_raises():
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.atmosphere_density(
            g_lat_deg=0.0,
            g_long_deg=0.0,
            alt_km=2000.0,  # above the NRLMSISE-00 1000 km domain
            year=0,
            doy=172,
            sec=29000.0,
            f107=150.0,
            f107a=150.0,
            ap=4.0,
        )
    assert isinstance(exc.value, sidereon.SidereonError)
    assert exc.value.detail == {
        "family": "AtmosphereError",
        "kind": "out_of_domain",
        "field": "alt",
    }


@pytest.mark.parametrize("bad_doy", [0, -1, 367])
def test_doy_out_of_domain_raises_structured_error(bad_doy):
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.atmosphere_density(
            g_lat_deg=40.0,
            g_long_deg=-105.0,
            alt_km=300.0,
            year=2024,
            doy=bad_doy,
            sec=43200.0,
            f107=150.0,
            f107a=150.0,
            ap=4.0,
        )
    assert exc.value.detail == {
        "family": "AtmosphereError",
        "kind": "out_of_domain",
        "field": "doy",
    }


@pytest.mark.parametrize("bad_lat", [-90.1, 90.1])
def test_latitude_out_of_domain_raises_structured_error(bad_lat):
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.atmosphere_density(
            g_lat_deg=bad_lat,
            g_long_deg=0.0,
            alt_km=300.0,
            year=2024,
            doy=172,
            sec=43200.0,
            f107=150.0,
            f107a=150.0,
            ap=4.0,
        )
    assert exc.value.detail == {
        "family": "AtmosphereError",
        "kind": "out_of_domain",
        "field": "g_lat",
    }


def test_non_finite_input_raises_structured_error():
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.atmosphere_density(
            g_lat_deg=float("nan"),
            g_long_deg=0.0,
            alt_km=300.0,
            year=2024,
            doy=172,
            sec=43200.0,
            f107=150.0,
            f107a=150.0,
            ap=4.0,
        )
    assert exc.value.detail == {
        "family": "AtmosphereError",
        "kind": "non_finite_input",
        "field": "g_lat",
    }


@pytest.mark.parametrize(("doy", "lat"), [(1, -90.0), (366, 90.0)])
def test_doy_and_latitude_domain_boundaries_succeed(doy, lat):
    out = sidereon.atmosphere_density(
        g_lat_deg=lat,
        g_long_deg=0.0,
        alt_km=300.0,
        year=2024,
        doy=doy,
        sec=43200.0,
        f107=150.0,
        f107a=150.0,
        ap=4.0,
    )
    assert out.density_kg_m3 > 0.0
    assert out.temperature_k > 0.0


def _base_atmosphere_kwargs() -> dict:
    return {
        "g_lat_deg": 60.0,
        "g_long_deg": -70.0,
        "alt_km": 400.0,
        "year": 2003,
        "doy": 172,
        "sec": 29000.0,
        "f107": 150.0,
        "f107a": 150.0,
        "ap": 4.0,
    }


def test_omitted_and_none_ap_array_keep_daily_bits():
    g = _ap_history_golden()
    base = _base_atmosphere_kwargs()

    _assert_neutral_bits(
        sidereon.atmosphere_density(**base, lst=16.0),
        g["daily_explicit_lst"],
    )
    _assert_neutral_bits(
        sidereon.atmosphere_density(**base, lst=16.0, ap_array=None),
        g["daily_explicit_lst"],
    )
    _assert_neutral_bits(
        sidereon.atmosphere_density(**base),
        g["daily_derived_lst"],
    )
    _assert_neutral_bits(
        sidereon.atmosphere_density(**base, ap_array=None),
        g["daily_derived_lst"],
    )


@pytest.mark.parametrize(
    ("golden", "changes"),
    [
        ("strong_ap_50_km", {"alt_km": 50.0, "ap": 700.0}),
        (
            "strong_ap_polar_118_km",
            {"alt_km": 118.0, "g_lat_deg": 90.0, "g_long_deg": 0.0, "ap": 275.0},
        ),
        ("daily_200_km", {"alt_km": 200.0}),
    ],
)
def test_strong_ap_and_200_km_match_engine_bits(golden, changes):
    _assert_neutral_bits(
        sidereon.atmosphere_density(**(_base_atmosphere_kwargs() | changes), lst=16.0),
        _ap_history_golden()[golden],
    )


def test_ap_array_quiet_and_storm_histories_match_engine_bits():
    g = _ap_history_golden()
    base = _base_atmosphere_kwargs()
    quiet = [hex_to_f64(v) for v in g["quiet_ap"]]
    storm = [hex_to_f64(v) for v in g["storm_ap"]]

    # Quiet history across accepted sequence shapes and positional/keyword calls.
    strided = np.repeat(np.asarray(quiet, dtype=np.float64), 2)[::2]
    for candidate in (
        quiet,
        tuple(quiet),
        array.array("d", quiet),
        [int(v) for v in quiet],
        np.asarray(quiet, dtype=np.float64),
        strided,
        np.asarray([int(v) for v in quiet], dtype=np.int64),
        np.asarray(quiet, dtype=np.float32),
    ):
        _assert_neutral_bits(
            sidereon.atmosphere_density(**base, lst=16.0, ap_array=candidate),
            g["quiet_explicit_lst"],
        )
        _assert_neutral_bits(
            sidereon.atmosphere_density(**base, ap_array=candidate),
            g["quiet_derived_lst"],
        )

    positional = sidereon.atmosphere_density(
        60.0, -70.0, 400.0, 2003, 172, 29000.0, 150.0, 150.0, 4.0, 16.0, quiet
    )
    _assert_neutral_bits(positional, g["quiet_explicit_lst"])

    # Storm history with explicit and derived local solar time.
    storm_explicit = sidereon.atmosphere_density(**base, lst=16.0, ap_array=storm)
    storm_derived = sidereon.atmosphere_density(**base, ap_array=storm)
    _assert_neutral_bits(storm_explicit, g["storm_explicit_lst"])
    _assert_neutral_bits(storm_derived, g["storm_derived_lst"])
    assert storm_derived.density_kg_m3 > hex_to_f64(
        g["quiet_derived_lst"]["density_kg_m3"]
    )

    # Reordering the 3-hour slots changes the result, pinning ApArray slot order.
    reordered = [storm[0], storm[6], storm[2], storm[3], storm[4], storm[5], storm[1]]
    reordered_out = sidereon.atmosphere_density(**base, ap_array=reordered)
    assert _bits(reordered_out.density_kg_m3) != _bits(storm_derived.density_kg_m3)

    # A constant quiet baseline [4.0] * 7 gives zero geomagnetic perturbation,
    # matching daily ap = 4.0 bit for bit.
    _assert_neutral_bits(
        sidereon.atmosphere_density(**base, ap_array=[4.0] * 7),
        g["daily_derived_lst"],
    )


def test_ap_array_differs_from_daily_ap_and_governs_over_scalar_ap():
    g = _ap_history_golden()
    base = _base_atmosphere_kwargs()
    differs = [hex_to_f64(v) for v in g["differs_ap"]]

    daily = sidereon.atmosphere_density(**base)
    history = sidereon.atmosphere_density(**base, ap_array=differs)
    _assert_neutral_bits(daily, g["daily_derived_lst"])
    _assert_neutral_bits(history, g["differs_from_daily"])
    assert _bits(history.density_kg_m3) != _bits(daily.density_kg_m3)
    assert _bits(history.temperature_k) != _bits(daily.temperature_k)

    # In 3-hour history mode (switches[9] = -1), scalar `ap` is validated but
    # `ap_array` governs the evaluation.
    other_daily_ap = sidereon.atmosphere_density(
        **{**base, "ap": 100.0}, ap_array=differs
    )
    _assert_neutral_bits(other_daily_ap, g["differs_from_daily"])


def test_ap_array_from_space_weather_table_matches_engine_bits():
    g = _ap_history_golden()
    table = sidereon.load_space_weather(SPACE_WEATHER_FILE)
    epoch_j2000_s = hex_to_f64(g["table_epoch_j2000_s"])
    sw = table.space_weather_at(epoch_j2000_s)
    ap_list = table.ap_array_at(epoch_j2000_s)
    ap_sample = table.ap_history_at_with_policy(epoch_j2000_s)

    assert [_bits(v) for v in ap_list] == [_bits(hex_to_f64(v)) for v in g["table_ap"]]
    assert ap_sample.ap == ap_list

    kwargs = {
        "g_lat_deg": 45.0,
        "g_long_deg": 15.0,
        "alt_km": 400.0,
        "year": 2003,
        "doy": 303,
        "sec": 43200.0,
        "f107": sw.f107,
        "f107a": sw.f107a,
        "ap": sw.ap,
    }
    daily = sidereon.atmosphere_density(**kwargs)
    from_array = sidereon.atmosphere_density(**kwargs, ap_array=ap_list)
    from_sample_ap = sidereon.atmosphere_density(**kwargs, ap_array=ap_sample.ap)
    from_sample = sidereon.atmosphere_density(**kwargs, ap_array=ap_sample)

    _assert_neutral_bits(daily, g["table_daily"])
    for out in (from_array, from_sample_ap, from_sample):
        _assert_neutral_bits(out, g["table_history"])
    assert _bits(from_array.density_kg_m3) != _bits(daily.density_kg_m3)


def test_ap_array_zero_boundary_succeeds():
    out = sidereon.atmosphere_density(**_base_atmosphere_kwargs(), ap_array=[0.0] * 7)
    assert out.density_kg_m3 > 0.0
    assert out.temperature_k > 0.0


@pytest.mark.parametrize(
    "bad_length",
    [
        [],
        [4.0],
        [4.0] * 6,
        [4.0] * 8,
        (4.0,) * 6,
        np.full(6, 4.0, dtype=np.float64),
        np.full(8, 4.0, dtype=np.float64),
        np.full(6, 4, dtype=np.int64),
        np.full((1, 7), 4.0, dtype=np.float64),
        np.full((7, 1), 4.0, dtype=np.float64),
        np.array(4.0, dtype=np.float64),
    ],
)
def test_ap_array_wrong_length_raises_value_error(bad_length):
    with pytest.raises(ValueError, match="length-7"):
        sidereon.atmosphere_density(**_base_atmosphere_kwargs(), ap_array=bad_length)


@pytest.mark.parametrize("index", [0, 3, 6])
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_ap_array_non_finite_raises_structured_error(index, bad_value):
    values = [4.0] * 7
    values[index] = bad_value
    for candidate in (values, np.asarray(values, dtype=np.float64)):
        with pytest.raises(sidereon.SolveError) as exc:
            sidereon.atmosphere_density(**_base_atmosphere_kwargs(), ap_array=candidate)
        assert isinstance(exc.value, sidereon.SidereonError)
        assert exc.value.detail == {
            "family": "AtmosphereError",
            "kind": "non_finite_input",
            "field": "ap_array",
        }


@pytest.mark.parametrize("index", [0, 3, 6])
@pytest.mark.parametrize("bad_value", [-1.0, -1.0e-9])
def test_ap_array_negative_raises_structured_error(index, bad_value):
    values = [4.0] * 7
    values[index] = bad_value
    for candidate in (values, np.asarray(values, dtype=np.float64)):
        with pytest.raises(sidereon.SolveError) as exc:
            sidereon.atmosphere_density(**_base_atmosphere_kwargs(), ap_array=candidate)
        assert isinstance(exc.value, sidereon.SidereonError)
        assert exc.value.detail == {
            "family": "AtmosphereError",
            "kind": "out_of_domain",
            "field": "ap_array",
        }


@pytest.mark.parametrize(
    "bad_type",
    [
        4.0,
        "1234567",
        b"1234567",
        bytearray(b"1234567"),
        {i: 4.0 for i in range(7)},
        {4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0},
        [4.0, 4.0, 4.0, 4.0, 4.0, 4.0, "bad"],
        np.asarray(["a"] * 7),
    ],
)
def test_ap_array_wrong_type_raises_type_error(bad_type):
    with pytest.raises(TypeError):
        sidereon.atmosphere_density(**_base_atmosphere_kwargs(), ap_array=bad_type)


@pytest.mark.parametrize(
    ("bad_ap", "expected_kind"),
    [(math.nan, "non_finite_input"), (-1.0, "out_of_domain")],
)
def test_invalid_scalar_ap_still_refused_with_ap_array(bad_ap, expected_kind):
    kwargs = {**_base_atmosphere_kwargs(), "ap": bad_ap}
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.atmosphere_density(**kwargs, ap_array=[4.0] * 7)
    assert exc.value.detail == {
        "family": "AtmosphereError",
        "kind": expected_kind,
        "field": "ap",
    }
