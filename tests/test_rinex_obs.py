"""RINEX OBS parsing through the Python binding uses real committed fixtures."""

import os

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, FIXTURES

OBS_FIXTURES = os.path.join(FIXTURES, "obs")
NAV_FIXTURES = os.path.join(FIXTURES, "nav")
ESBC_TRIM = "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
ESBC_NAV = "ESBC00DNK_R_20201770000_01D_MN.rnx"


def _read_obs(name=ESBC_TRIM):
    with open(os.path.join(OBS_FIXTURES, name), encoding="utf-8") as fh:
        return fh.read()


def _row_index(series, satellite, code):
    return next(
        index
        for index, (sat, candidate) in enumerate(zip(series.satellites, series.codes))
        if sat == satellite and candidate == code
    )


def test_parse_rinex_obs_header_and_epochs_from_fixture():
    obs = sidereon.parse_rinex_obs(_read_obs())

    assert obs.epoch_count == 2
    assert len(obs.epochs) == 2
    assert "RinexObs(" in repr(obs)

    header = obs.header
    assert header.version == 3.05
    assert header.marker_name == "ESBC00DNK"
    assert header.interval_s == 30.0
    np.testing.assert_allclose(
        header.approx_position_m,
        np.array([3582105.2910, 532589.7313, 5232754.8054]),
        rtol=0.0,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        header.antenna_delta_hen_m,
        np.array([0.2160, 0.0, 0.0]),
        rtol=0.0,
        atol=1e-12,
    )
    assert sidereon.GnssSystem.GPS in header.systems
    assert header.obs_codes(sidereon.GnssSystem.GPS)[:5] == [
        "C1C",
        "C1W",
        "C2L",
        "C2W",
        "C5Q",
    ]
    assert header.obs_codes(sidereon.GnssSystem.BEIDOU)[0] == "C2I"
    assert len(header.phase_shifts) >= 20
    assert header.time_of_first_obs[0].year == 2020
    assert header.time_of_first_obs[1] == sidereon.TimeScale.GPST
    assert (1, 1) in header.glonass_slots

    epoch0 = obs.epoch(0)
    assert epoch0.flag == 0
    assert epoch0.satellite_count == 43
    assert epoch0.epoch.second == 0.0
    assert "G05" in epoch0.satellites
    assert obs.epoch(1).epoch.second == 30.0


def test_rinex_obs_pseudoranges_are_numpy_series():
    obs = sidereon.parse_rinex_obs(_read_obs())
    ranges = obs.pseudoranges(0)

    assert isinstance(ranges.ranges_m, np.ndarray)
    assert ranges.ranges_m.dtype == np.float64
    assert ranges.ranges_m.shape == (39,)
    by_sat = dict(zip(ranges.satellites, ranges.ranges_m))

    assert by_sat["C05"] == 40715949.461
    assert by_sat["E01"] == 27616185.992
    assert by_sat["G05"] == 20947300.931
    assert by_sat["R01"] == 19307563.721

    gps_policy = sidereon.SignalPolicy([(sidereon.GnssSystem.GPS, ["C1C"])])
    # The other systems keep their lists.
    gps_ranges = obs.pseudoranges(0, gps_policy)
    assert gps_ranges.satellites == ranges.satellites
    assert sum(sat.startswith("G") for sat in gps_ranges.satellites) == 12
    other = obs.pseudoranges(
        0, sidereon.SignalPolicy([(sidereon.GnssSystem.GPS, ["C5Q"])])
    )
    changed = dict(zip(other.satellites, other.ranges_m))
    assert changed["R01"] == by_sat["R01"]
    assert 0 < sum(sat.startswith("G") for sat in changed) < 12


def test_rinex_obs_raw_values_and_carrier_rows_are_filtered_numpy_series():
    obs = sidereon.parse_rinex_obs(_read_obs())
    filt = sidereon.ObservationFilter([(sidereon.GnssSystem.GPS, ["C1C", "L1C"])])
    rows = obs.observation_values(0, filt)

    assert isinstance(rows.values, np.ndarray)
    assert rows.values.dtype == np.float64
    assert len(rows) == 24

    c_idx = _row_index(rows, "G05", "C1C")
    l_idx = _row_index(rows, "G05", "L1C")
    assert rows.kinds[c_idx] == sidereon.ObservationKind.PSEUDORANGE
    assert rows.kinds[l_idx] == sidereon.ObservationKind.CARRIER_PHASE
    assert rows.values[c_idx] == 20947300.931
    assert rows.values[l_idx] == 110078836.389
    assert rows.ssi[c_idx] == 8.0
    assert np.isnan(rows.lli[c_idx])

    phase = obs.carrier_phase_rows(
        0,
        sidereon.ObservationFilter([(sidereon.GnssSystem.GPS, ["L1C"])]),
    )
    p_idx = _row_index(phase, "G05", "L1C")
    assert isinstance(phase.value_cycles, np.ndarray)
    assert phase.value_cycles[p_idx] == 110078836.389
    assert phase.frequency_hz[p_idx] == 1575420000.0
    np.testing.assert_allclose(
        phase.value_m[p_idx],
        phase.value_cycles[p_idx] * phase.wavelength_m[p_idx],
        rtol=0.0,
        atol=1e-9,
    )
    assert phase.phase_shift_cycles[p_idx] == 0.0


def test_load_rinex_obs_accepts_path_and_bytes_and_errors_are_typed():
    path = os.path.join(OBS_FIXTURES, ESBC_TRIM)
    text = _read_obs()

    assert sidereon.load_rinex_obs(path).epoch_count == 2
    assert sidereon.load_rinex_obs(text.encode("utf-8")).epoch_count == 2

    nav_text = "     3.05           N: GNSS NAV DATA    M (MIXED)           RINEX VERSION / TYPE\n"  # noqa: E501
    with pytest.raises(sidereon.RinexObsParseError):
        sidereon.parse_rinex_obs(nav_text)

    with pytest.raises(ValueError):
        sidereon.parse_rinex_obs(text).epoch(99)


def test_rinex2_oversized_epoch_count_is_rejected_before_allocation():
    def header_line(body, label):
        return f"{body:<60}{label}"

    text = "\n".join(
        [
            header_line(
                "     2.11           OBSERVATION DATA    G (GPS)",
                "RINEX VERSION / TYPE",
            ),
            header_line(
                "     6    L1    L2    C1    P1    S1    S2",
                "# / TYPES OF OBSERV",
            ),
            header_line("", "END OF HEADER"),
            "5 10 5 5 0 5 0 155444444444444",
        ]
    )

    with pytest.raises(sidereon.RinexObsParseError, match="I3 field maximum of 999"):
        sidereon.parse_rinex_obs(text)


def test_to_rinex_string_round_trips_header_and_epochs():
    obs = sidereon.parse_rinex_obs(_read_obs())
    written = obs.to_rinex_string()
    reparsed = sidereon.parse_rinex_obs(written)

    assert reparsed.epoch_count == obs.epoch_count
    assert reparsed.header.version == obs.header.version
    assert reparsed.header.marker_name == obs.header.marker_name
    np.testing.assert_array_equal(
        reparsed.header.approx_position_m, obs.header.approx_position_m
    )
    for system in obs.header.systems:
        assert reparsed.obs_codes(system) == obs.obs_codes(system)
    # The core writer returns text only after parsing it back and applying the
    # RinexObs PartialEq implementation. Repeating the write makes that equality
    # contract observable through the public binding without inventing a Python
    # identity operator for an owned native handle.
    assert reparsed.to_rinex_string() == written
    assert reparsed.skipped_records == obs.skipped_records
    # The pseudorange rows of the first epoch survive the re-encode bit-for-bit.
    original = obs.pseudoranges(0)
    again = reparsed.pseudoranges(0)
    assert again.satellites == original.satellites
    np.testing.assert_array_equal(again.ranges_m, original.ranges_m)


def test_rinex_obs_spp_inputs_and_solve_convenience_with_broadcast_nav():
    obs = sidereon.load_rinex_obs(os.path.join(OBS_FIXTURES, ESBC_TRIM))
    nav = sidereon.load_rinex_nav(os.path.join(NAV_FIXTURES, ESBC_NAV))
    options = sidereon.RinexSppOptions(
        obs,
        signal_policy=sidereon.SignalPolicy([(sidereon.GnssSystem.GPS, ["C1C"])]),
        satellites=[sat for sat in obs.epochs[0].satellites if sat.startswith("G")],
        corrections=sidereon.SppCorrections(ionosphere=False, troposphere=True),
        qzss_clock=sidereon.QzssClock.SEPARATE,
        troposphere_model=sidereon.TroposphereModel.SAASTAMOINEN_NIELL,
    )

    inputs = sidereon.spp_inputs_from_rinex_obs(nav, obs, options)
    assert len(inputs) == obs.epoch_count
    assert inputs[0].epoch_index == 0
    assert inputs[0].epoch == obs.epochs[0].epoch
    assert inputs[0].observation_count >= 5
    assert inputs[0].qzss_clock == sidereon.QzssClock.SEPARATE
    assert inputs[0].troposphere_model == sidereon.TroposphereModel.SAASTAMOINEN_NIELL
    assert all(sat.startswith("G") for sat in inputs[0].satellites)
    assert inputs[0].observations[0].satellite_id == inputs[0].satellites[0]

    solved = sidereon.solve_spp_from_rinex_obs(nav, obs, options)
    assert len(solved) == len(inputs)
    assert solved[0].solved
    assert solved[0].solution is not None
    assert solved[0].solution.geodetic is not None
    assert solved[0].solution.position.shape == (3,)
    assert np.all(np.isfinite(solved[0].solution.position))


def test_rinex_spp_utc_leap_second_converts_to_gps_model_time():
    text = _read_obs().split("\n> 2020 06 25 00 00 30.0000000", 1)[0]
    text = text.replace(
        "  2020     6    25     0     0    0.0000000     GPS         TIME OF FIRST OBS",
        "  2016    12    31    23    59   60.5000000     UTC         TIME OF FIRST OBS",
    ).replace("> 2020 06 25 00 00 00.0000000", "> 2016 12 31 23 59 60.5000000", 1)
    obs = sidereon.parse_rinex_obs(text)
    assert obs.header.time_of_first_obs[1] == sidereon.TimeScale.UTC
    nav = sidereon.load_rinex_nav(os.path.join(NAV_FIXTURES, ESBC_NAV))
    (row,) = sidereon.spp_inputs_from_rinex_obs(nav, obs, sidereon.RinexSppOptions(obs))
    epoch = row.epoch
    # The epoch label keeps the file's UTC leap second while model arguments
    # convert 2016-12-31 23:59:60.5 UTC to 2017-01-01 00:00:17.5 GPS.
    assert (epoch.year, epoch.month, epoch.day) == (2016, 12, 31)
    assert (epoch.hour, epoch.minute, epoch.second) == (23, 59, 60.5)
    assert row.t_rx_second_of_day_s == 17.5
    assert row.day_of_year == 1.0 + 17.5 / 86_400.0
    assert row.inputs.day_of_year == row.day_of_year
    assert row.inputs.t_rx_second_of_day_s == row.t_rx_second_of_day_s


def test_rinex_spp_config_preserves_fractional_receive_epoch():
    text = _read_obs().replace(
        "> 2020 06 25 00 00 00.0000000", "> 2020 06 25 00 00 00.0000001", 1
    )
    obs = sidereon.parse_rinex_obs(text)
    sp3 = sidereon.load_sp3(
        os.path.join(CORE_FIXTURES, "sp3", "COD0MGXFIN_20201770000_01D_05M_ORB.SP3")
    )
    # An SP3 product states no ionosphere coefficients.
    options = sidereon.RinexSppOptions(
        obs, corrections=sidereon.SppCorrections(ionosphere=False)
    )
    row = sidereon.spp_inputs_from_rinex_obs(sp3, obs, options)[0]
    expected = sidereon.solve_spp_from_rinex_obs(sp3, obs, options)[0].solution
    assert expected is not None
    assert row.epoch.second == 0.0000001
    receive_epoch = row.exact_receive_epoch
    assert receive_epoch is not None

    explicit = sidereon.solve_spp_exact(sp3, row.inputs, receive_epoch)
    single = sidereon.solve_spp(sp3, row.inputs)
    [serial] = sidereon.solve_spp_batch(sp3, [row.inputs], parallel=False)
    [parallel] = sidereon.solve_spp_batch(sp3, [row.inputs])
    position_only = sidereon.solve_spp_with_doppler_velocity(sp3, row.inputs, [])
    assert position_only.velocity is None
    assert position_only.velocity_error_detail is None
    for result in (explicit, single, serial, parallel, position_only.receiver):
        assert result.position.tobytes() == expected.position.tobytes()
        assert result.rx_clock_s.hex() == expected.rx_clock_s.hex()
