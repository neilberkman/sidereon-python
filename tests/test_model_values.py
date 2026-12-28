"""Values of single models, the rows of tables and the fields of a GGA sentence."""

import math

import numpy as np
import pytest
import sidereon as s
from test_atmosphere import SPACE_WEATHER_FILE

# The first case of the driver published with NRLMSISE-00.
CASE = {
    "g_lat_deg": 60.0,
    "g_long_deg": -70.0,
    "alt_km": 400.0,
    "doy": 172,
    "sec": 29000.0,
    "f107": 150.0,
    "f107a": 150.0,
    "ap": 4.0,
    "lst": 16.0,
}
CGS = [0] + [1] * 23


def test_the_published_atmosphere():
    out = s.nrlmsise00(**CASE, switches=CGS, anomalous_oxygen_in_total=False)
    assert not out.metric
    printed = {
        "helium": 6.665e5,
        "oxygen": 1.139e8,
        "nitrogen_molecules": 1.998e7,
        "oxygen_molecules": 4.023e5,
        "argon": 3.557e3,
        "mass_density": 4.075e-15,
        "hydrogen": 3.475e4,
        "nitrogen": 4.096e6,
        "anomalous_oxygen": 2.667e4,
        "exospheric_temperature_k": 1250.54,
        "temperature_k": 1241.42,
    }
    for name, value in printed.items():
        assert getattr(out, name) == pytest.approx(value, rel=2e-4), name


def test_switches():
    metric = s.nrlmsise00(**CASE)
    plain = s.atmosphere_density(year=2000, **CASE)
    assert metric.mass_density == plain.density_kg_m3
    assert metric.temperature_k == plain.temperature_k
    cgs = s.nrlmsise00(**CASE, switches=CGS)
    assert metric.helium == pytest.approx(cgs.helium * 1e6)
    assert metric.mass_density == pytest.approx(cgs.mass_density * 1e3)
    less = s.nrlmsise00(**CASE, anomalous_oxygen_in_total=False)
    assert less.mass_density < metric.mass_density
    still = s.nrlmsise00(**CASE, switches=[1] * 7 + [0] + [1] * 16)
    assert still != metric

    history = {**CASE, "ap_array": [100.0] * 7}
    with_history = [1] * 9 + [-1] + [1] * 14
    out = s.nrlmsise00(**history)
    assert out == s.nrlmsise00(**history, switches=with_history)
    old = s.atmosphere_density(year=2000, **history)
    assert out.mass_density == old.density_kg_m3
    for refused in ([1] * 24, [2] + [1] * 23, [1, 3] + [1] * 22, [1] * 23):
        with pytest.raises(ValueError):
            s.nrlmsise00(**history, switches=refused)
    with pytest.raises(s.SolveError) as refusal:
        s.nrlmsise00(**CASE, switches=with_history)
    assert refusal.value.detail["kind"] == "missing_ap_array"


def test_local_solar_time():
    assert s.local_solar_time(43200.0, 15.0) == 13.0
    assert s.local_solar_time(0.0, -15.0) == 23.0
    derived = {name: value for name, value in CASE.items() if name != "lst"}
    stated = {**derived, "lst": s.local_solar_time(29000.0, -70.0)}
    assert s.nrlmsise00(**derived) == s.nrlmsise00(**stated)
    with pytest.raises(ValueError):
        s.local_solar_time(math.nan, 0.0)


def test_space_weather_rows():
    table = s.load_space_weather(SPACE_WEATHER_FILE)
    days = table.days()
    first = days[0]
    assert table.day(first.year, first.month, first.day) == first
    assert table.day(1900, 1, 1) is None
    assert first.kp_10[0] == round(first.kp(0) * 10)
    assert first.class_kind == s.ObservationClass.OBSERVED
    assert first.cp == first.cp_10 / 10
    assert sum(first.kp_10) == pytest.approx(first.kp_sum_10, abs=5)
    assert len(first.ap) == 8
    with pytest.raises(IndexError):
        first.kp(8)
    assert all(
        row.class_kind == s.ObservationClass.MONTHLY_PREDICTED
        for row in table.monthly()
    )


def test_composite_signals():
    plus, minus = (
        s.SignalModulation.cboc_6_1_1_over_11(sign)
        for sign in (s.CbocSign.PLUS, s.CbocSign.MINUS)
    )
    part = s.WeightedComponent
    boc11, boc61 = (s.SignalModulation.boc_sine(m, 1.0) for m in (1.0, 6.0))
    multiplexed = s.SignalModulation.mboc_6_1_1_over_11()
    weighted = s.SignalModulation.weighted(
        [part(10.0 / 11.0, boc11), part(1.0 / 11.0, boc61)]
    )
    for offset in (0.3e6, 1.1e6, 6.2e6):
        mean = (plus.psd_hz(offset) + minus.psd_hz(offset)) / 2
        assert weighted.psd_hz(offset) == multiplexed.psd_hz(offset)
        assert mean == pytest.approx(multiplexed.psd_hz(offset), rel=1e-9)
    assert plus.psd_hz(6.2e6) != minus.psd_hz(6.2e6)
    assert weighted.code_rate_hz() == 1.023e6
    assert part(0.5, boc11).weight == 0.5
    for refused in ([], [part(0.5, boc11)], [part(-1.0, boc11), part(2.0, boc61)]):
        with pytest.raises(ValueError):
            s.SignalModulation.weighted(refused)


def test_the_planar_distance_to_a_fence():
    def place(lat, lon):
        return s.Wgs84Geodetic(math.radians(lat), math.radians(lon), 0.0)

    fence = s.Geofence(
        [place(48.0, 11.0), place(48.0, 11.01), place(48.01, 11.01), place(48.01, 11.0)]
    )
    inside, far = place(48.004, 11.005), place(50.0, 11.0)
    fast = fence.distance_to_boundary_planar_fast(inside)
    assert fast == pytest.approx(fence.distance_to_boundary(inside), abs=0.01)
    assert fast > 0
    assert not fence.planar_fast_path_applies(far)
    assert fence.distance_to_boundary_planar_fast(far) is None


def test_a_covariance_over_an_arc():
    covariance = np.diag([1.0, 2.0, 3.0, 1e-6, 2e-6, 3e-6])
    stm = np.eye(6)
    stm[:3, 3:] = 60.0 * np.eye(3)
    carried = s.propagate_covariance6_with_stm(covariance, stm)
    np.testing.assert_allclose(carried, stm @ covariance @ stm.T, rtol=1e-14)
    with pytest.raises(ValueError, match="stm"):
        s.propagate_covariance6_with_stm(covariance, np.full((6, 6), np.nan))
    with pytest.raises(ValueError, match="covariance"):
        s.propagate_covariance6_with_stm(-covariance, stm)
    with pytest.raises(ValueError, match="non-finite"):
        s.propagate_covariance6_with_stm(covariance, stm * 1e200)


def test_the_galileo_ionisation_level():
    level = s.galileo_effective_ionisation_level
    assert level(100.0, 0.5, 0.01, 20.0) == pytest.approx(114.0)
    assert level(0.0, 0.0, 0.0, 20.0) == 63.7
    assert level(500.0, 0.0, 0.0, 0.0) == 400.0
    for refused in ((math.nan, 0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 91.0)):
        with pytest.raises(ValueError):
            level(*refused)


def test_gga_fields():
    fields = s.NmeaGga(
        time=(12, 35, 19, 0, 2),
        lat_deg=48.1173,
        lon_deg=11.516666667,
        quality=2,
        satellites_used=8,
        hdop=0.9,
        altitude_msl_m=545.4,
        geoid_separation_m=46.9,
        differential_age_s=3.0,
        differential_station_id=12,
        minute_decimals=3,
    )
    sentence = s.write_gga_fields(fields)
    assert sentence.startswith(
        "$GPGGA,123519.00,4807.038,N,01131.000,E,2,08,0.90,545.4,M,46.9,M,3.0,0012*"
    )
    read = s.parse_nmea_sentence(sentence).gga
    assert read.differential_station_id == 12
    assert read.geoid_separation_m == 46.9
    empty = s.write_gga_fields(s.NmeaGga(), talker="GN")
    assert empty.startswith("$GNGGA,,,,,,,,,,,,,,*")
    for refused in (
        {"satellites_used": 100},
        {"differential_station_id": 10000},
        {"hdop": -1.0},
        {"altitude_msl_m": math.nan},
        {"geoid_separation_m": math.inf},
        {"differential_age_s": math.nan},
        {"lat_deg": 91.0},
        {"time": (24, 0, 0, 0, 2)},
        {"time": (12, 0, 0, 5, 2)},
        {"lat_deg": 1.0, "lon_deg": 1.0, "minute_decimals": 10},
        {"lat_deg": 1.0},
    ):
        with pytest.raises(ValueError):
            s.NmeaGga(**refused)


def test_the_start_of_an_nmea_stream():
    log = s.write_gga_fields(s.NmeaGga(time=(12, 0, 0, 0, 2))).encode()

    def date(**options):
        accumulator = s.NmeaAccumulator(**options)
        accumulator.push_bytes(log)
        return accumulator.finish().date

    assert date() is None
    assert date(start_date=(2026, 7, 12)) == (2026, 7, 12)
    assert date(max_sentences_per_epoch=16) is None
    for refused in ({"start_date": (2026, 2, 30)}, {"max_sentences_per_epoch": 15}):
        with pytest.raises(ValueError):
            s.NmeaAccumulator(**refused)
