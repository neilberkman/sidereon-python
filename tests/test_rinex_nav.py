"""RINEX NAV parsing through the Python binding uses real committed fixtures."""

import collections
import json
import os
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, FIXTURES

NAV_FIXTURES = os.path.join(FIXTURES, "nav")
MESSAGE_BY_GOLDEN = {
    "GPS_LNAV": sidereon.NavMessage.GPS_LNAV,
    "GPS_CNAV": sidereon.NavMessage.GPS_CNAV,
    "GPS_CNAV2": sidereon.NavMessage.GPS_CNAV2,
    "QZSS_CNAV": sidereon.NavMessage.QZSS_CNAV,
    "QZSS_CNAV2": sidereon.NavMessage.QZSS_CNAV2,
    "GAL_INAV": sidereon.NavMessage.GALILEO_INAV,
    "GAL_FNAV": sidereon.NavMessage.GALILEO_FNAV,
    "BDS_D1": sidereon.NavMessage.BEIDOU_D1,
    "BDS_D2": sidereon.NavMessage.BEIDOU_D2,
}


def _read_nav(name):
    with open(os.path.join(NAV_FIXTURES, name), encoding="utf-8") as fh:
        return fh.read()


def _count_by(records, key):
    return collections.Counter(key(record) for record in records)


def _float_from_hex_bits(value):
    return struct.unpack(">d", int(value, 16).to_bytes(8, "big"))[0]


def _float_bits(value):
    return struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def _golden_case(name):
    path = os.path.join(CORE_FIXTURES, "broadcast_golden.json")
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return next(case for case in doc["cases"] if case["name"] == name)


def _matching_record(records, case):
    message = MESSAGE_BY_GOLDEN[case["message"]]
    expected = case["elements_hex"]
    matches = [
        record
        for record in records
        if record.satellite == case["sat"]
        and record.message == message
        and _float_bits(record.elements.toe_sow) == int(expected["toe_sow"], 16)
        and _float_bits(record.elements.sqrt_a) == int(expected["sqrt_a"], 16)
        and _float_bits(record.elements.e) == int(expected["e"], 16)
    ]
    assert len(matches) == 1
    return matches[0]


def test_parse_mixed_nav_records_and_default_store():
    text = _read_nav("ESBC00DNK_R_20201770000_01D_MN.rnx")

    records = sidereon.parse_rinex_nav_records(text)
    assert len(records) == 2216
    assert _count_by(records, lambda r: r.satellite[0]) == {
        "G": 257,
        "E": 1602,
        "C": 357,
    }

    galileo_messages = _count_by(
        [r for r in records if r.satellite.startswith("E")],
        lambda r: r.message.label,
    )
    assert galileo_messages["galileo_inav"] == 821
    assert galileo_messages["galileo_fnav"] == 781

    g01 = next(r for r in records if r.satellite == "G01")
    assert g01.message == sidereon.NavMessage.GPS_LNAV
    assert g01.week == 2111
    assert 5100.0 < g01.elements.sqrt_a < 5200.0
    assert 0.0 < g01.elements.e < 0.05
    assert g01.clock.toc_sow == g01.elements.toe_sow
    assert g01.fit_interval_s == 14400.0

    store = sidereon.parse_rinex_nav(text)
    assert store.leap_seconds == 18.0
    assert store.record_count > 0
    assert store.glonass_record_count == 0
    # The store keeps unhealthy records and excludes them at query time, as
    # RTKLIB `satexclude` does.
    assert any(r.sv_health != 0.0 for r in store.records)
    assert all(r.message != sidereon.NavMessage.GALILEO_FNAV for r in store.records)
    assert any(r.satellite == "C05" for r in store.records)

    iono = store.iono_corrections
    assert isinstance(iono.gps.alpha, np.ndarray)
    assert iono.gps.alpha.shape == (4,)
    assert iono.gps.beta.shape == (4,)
    assert abs(iono.gps.alpha[0] - 4.6566e-09) < 1e-19
    assert abs(iono.gps.beta[0] - 8.1920e04) < 1e-3
    assert iono.beidou is None
    assert "BroadcastEphemeris(" in repr(store)


def test_parse_brdc_header_ionosphere_and_glonass_records():
    name = "BRDC00GOP_R_20210010000_01D_MN.rnx"
    path = os.path.join(NAV_FIXTURES, name)
    text = _read_nav(name)

    records = sidereon.parse_rinex_nav_records(text)
    assert _count_by(records, lambda r: r.satellite[0]) == {"C": 1, "E": 1}

    glonass = sidereon.parse_rinex_glonass_records(text)
    assert len(glonass) == 1
    r10 = glonass[0]
    assert r10.satellite == "R10"
    assert r10.sv_health == 0.0
    assert r10.position_m.shape == (3,)
    assert r10.velocity_m_s.shape == (3,)
    assert r10.acceleration_m_s2.shape == (3,)
    assert 25_000_000.0 < np.linalg.norm(r10.position_m) < 26_000_000.0

    iono = sidereon.parse_rinex_iono_corrections(text)
    assert iono.gps is not None
    assert iono.beidou is not None
    np.testing.assert_allclose(
        iono.beidou.alpha,
        np.array([1.1180e-08, 2.9800e-08, -4.1720e-07, 6.5570e-07]),
    )
    np.testing.assert_allclose(
        iono.beidou.beta,
        np.array([1.4130e05, -5.2430e05, 1.6380e06, -4.5880e05]),
    )
    assert sidereon.parse_rinex_leap_seconds(text) == 18.0

    from_path = sidereon.load_rinex_nav(path)
    from_bytes = sidereon.load_rinex_nav(text.encode("utf-8"))
    assert from_path.glonass_record_count == 1
    assert from_bytes.glonass_records[0].satellite == "R10"


def test_parse_rinex_v4_nav_fixture_records():
    text = _read_nav("KMS300DNK_R_20221591000_01H_MN.rnx")

    records = sidereon.parse_rinex_nav_records(text)
    assert len(records) == 175
    assert _count_by(records, lambda r: r.satellite[0]) == {
        "G": 30,
        "E": 108,
        "C": 36,
        "J": 1,
    }
    assert _count_by(records, lambda r: r.message.label) == {
        "gps_lnav": 30,
        "galileo_inav": 55,
        "galileo_fnav": 53,
        "beidou_d1": 33,
        "beidou_d2": 3,
        "qzss_lnav": 1,
    }

    store = sidereon.parse_rinex_nav(text)
    assert store.record_count > 0
    assert store.leap_seconds == 18.0


@pytest.mark.parametrize(
    "case_name",
    ["gps_at_toe", "gal_plus_2h", "bds_geo_plus_2h", "bds_meo_week_fold"],
)
def test_broadcast_record_evaluate_matches_core_golden(case_name):
    case = _golden_case(case_name)
    records = sidereon.parse_rinex_nav_records(
        _read_nav("ESBC00DNK_R_20201770000_01D_MN.rnx")
    )
    record = _matching_record(records, case)

    t_sow_s = _float_from_hex_bits(case["t_sow_hex"])
    state = record.evaluate(t_sow_s)
    expected = case["expect_hex"]

    assert isinstance(state.position_m, np.ndarray)
    assert state.position_m.shape == (3,)
    assert state.position_m.dtype == np.float64
    assert _float_bits(state.t_sow_s) == int(case["t_sow_hex"], 16)
    assert _float_bits(state.x_m) == int(expected["x_m"], 16)
    assert _float_bits(state.y_m) == int(expected["y_m"], 16)
    assert _float_bits(state.z_m) == int(expected["z_m"], 16)
    assert [_float_bits(value) for value in state.position_m] == [
        int(expected["x_m"], 16),
        int(expected["y_m"], 16),
        int(expected["z_m"], 16),
    ]
    assert _float_bits(state.clock_s) == int(expected["dt_clock_total_s"], 16)
    assert _float_bits(state.clock_polynomial_s) == int(expected["dt_clock_poly_s"], 16)
    assert _float_bits(state.relativistic_clock_s) == int(expected["dt_rel_s"], 16)
    assert _float_bits(state.group_delay_s) == int(expected["tgd_s"], 16)
    assert state.kepler_iterations == case["kepler_iterations"]
    assert "BroadcastEvaluation(" in repr(state)


def test_broadcast_record_evaluate_rejects_non_finite_epoch():
    record = sidereon.parse_rinex_nav_records(
        _read_nav("ESBC00DNK_R_20201770000_01D_MN.rnx")
    )[0]

    with pytest.raises(ValueError):
        record.evaluate(float("nan"))


def test_cnav_rinex4_eval_and_accessors_match_orekit():
    path = os.path.join(CORE_FIXTURES, "nav", "BRD400DLR_S_20261800000_01H_MN_trim.rnx")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    records = sidereon.parse_rinex_nav_records(text)
    oracle = os.path.join(CORE_FIXTURES, "orekit_cnav_oracle.json")
    with open(oracle, encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    case = next(
        row
        for row in cases
        if (row["satellite"], row["message"], row["variant"], row["offset_s"])
        == ("G01", "CNAV", "broadcast", 0.0)
    )
    (record,) = [
        row
        for row in records
        if row.satellite == case["satellite"]
        and row.message == sidereon.NavMessage.GPS_CNAV
    ]

    assert record.is_cnav_family
    assert record.cnav is not None
    assert record.week == case["toe_week"]
    assert _float_bits(record.elements.toe_sow) == int(case["toe_sow"], 16)
    assert record.cnav.ura_ed_index == 0
    assert record.cnav.ura_ed_m == pytest.approx(2.0)
    assert record.cnav.ura_ned_m(
        record.cnav.top_week, record.cnav.top_tow_s
    ) == pytest.approx(1.0)
    assert record.group_delays.cnav_isc_l1ca_s == pytest.approx(-2.910383045673e-10)
    assert record.cnav_single_frequency_correction_s(
        sidereon.CnavSignal.L1_CA
    ) == pytest.approx(record.group_delay_s)
    assert sidereon.cnav_ura_nominal_m(1) == pytest.approx(2.8)
    assert sidereon.cnav_ura_ned_m(
        record.cnav, record.cnav.top_week, record.cnav.top_tow_s
    ) == pytest.approx(1.0)

    state = record.evaluate(_float_from_hex_bits(case["toe_sow"]))
    assert [_float_bits(value) for value in state.position_m] == [
        int(value, 16) for value in case["position_m"]
    ]
    assert _float_bits(state.clock_polynomial_s) == int(case["clock_poly_s"], 16)
    assert _float_bits(state.relativistic_clock_s) == int(case["clock_rel_s"], 16)
    assert _float_bits(state.group_delay_s) == int(case["group_delay_s"], 16)
    assert _float_bits(state.clock_s) == int(case["l1ca_clock_s"], 16)


def test_rinex4_lenient_parse_lint_and_message_preference_are_exposed():
    path = os.path.join(CORE_FIXTURES, "nav", "BRD400DLR_S_20261800000_01H_MN_trim.rnx")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()

    # Each satellite contributes its legacy record plus its CNAV-family records;
    # nothing in this fixture is skipped.
    parsed = sidereon.parse_rinex_nav_lenient(text)
    assert parsed.record_count == 7
    assert parsed.skipped_count == 0
    assert [(record.satellite, record.message) for record in parsed.records] == [
        ("G01", sidereon.NavMessage.GPS_LNAV),
        ("G01", sidereon.NavMessage.GPS_CNAV),
        ("G03", sidereon.NavMessage.GPS_LNAV),
        ("G03", sidereon.NavMessage.GPS_CNAV),
        ("J02", sidereon.NavMessage.QZSS_LNAV),
        ("J02", sidereon.NavMessage.QZSS_CNAV),
        ("J02", sidereon.NavMessage.QZSS_CNAV2),
    ]
    assert parsed.skipped == []

    report = sidereon.lint_rinex_nav(text)
    assert report.is_clean
    assert report.count(sidereon.RinexLintSeverity.ERROR) == 0
    assert [
        finding for finding in report.findings if finding.kind == "NavDroppedBlock"
    ] == []

    store = sidereon.parse_rinex_nav(text)
    assert store.message_preference == sidereon.NavMessagePreference.PREFER_LEGACY
    store.set_message_preference(sidereon.NavMessagePreference.PREFER_MODERN)
    assert store.message_preference == sidereon.NavMessagePreference.PREFER_MODERN


def test_rinex_nav_parse_error_is_typed():
    bogus = (
        "     3.05           OBSERVATION DATA   M                   RINEX VERSION / TYPE\n"  # noqa: E501
        "                                                            END OF HEADER\n"
    )
    with pytest.raises(sidereon.RinexNavParseError):
        sidereon.parse_rinex_nav_records(bogus)


def _header_line(content, label):
    # A header record's label sits in columns 61-80 exactly.
    return content.ljust(60) + label + "\n"


def test_public_header_helpers_surface_malformed_fields():
    version = _header_line(
        "     3.05           NAVIGATION DATA     M", "RINEX VERSION / TYPE"
    )
    end = _header_line("", "END OF HEADER")
    bad_iono = version + _header_line("GPSA not-a-float", "IONOSPHERIC CORR") + end
    bad_leap = version + _header_line("bad", "LEAP SECONDS") + end

    with pytest.raises(sidereon.RinexNavParseError):
        sidereon.parse_rinex_iono_corrections(bad_iono)
    with pytest.raises(sidereon.RinexNavParseError):
        sidereon.parse_rinex_leap_seconds(bad_leap)


def _with_beidou_set(text, alpha, beta):
    rows = "".join(
        _header_line(
            label + " " + "".join(f"{value:12.4E}" for value in values),
            "IONOSPHERIC CORR",
        )
        for label, values in (("BDSA", alpha), ("BDSB", beta))
    )
    end = text.rindex("\n", 0, text.index("END OF HEADER")) + 1
    return text[:end] + rows + text[end:]


# A period of 4.6 days: at local midnight, the time of the observations, every set with
# a period of about a day gives the same constant delay.
BEIDOU_SET = ([2.0e-08, 0.0, 0.0, 0.0], [4.0e05, 0.0, 0.0, 0.0])
ZERO_SET = ([0.0] * 4, [0.0] * 4)


def test_a_header_set_of_zeros_counts_as_not_transmitted():
    text = _read_nav("ESBC00DNK_R_20201770000_01D_MN.rnx")
    for values, stated in ((BEIDOU_SET, True), (ZERO_SET, False)):
        changed = _with_beidou_set(text, *values)
        for iono in (
            sidereon.parse_rinex_iono_corrections(changed),
            sidereon.parse_rinex_nav(changed).iono_corrections,
            sidereon.repair_rinex_nav(changed).iono_corrections,
        ):
            assert (iono.beidou is not None) is stated
            assert iono.gps is not None


def test_a_frame_of_zeros_leaves_the_set_of_the_header():
    text = _read_nav("KMS300DNK_R_20221591000_01H_MN.rnx")
    head, frame = text.split("> ION C08 D1D2\n")
    lines = frame.split("\n")
    zero = " 0.000000000000E+00"
    lines[:3] = [lines[0][:23] + zero * 3, "    " + zero * 4, "    " + zero * 2]
    zeros = head + "> ION C08 D1D2\n" + "\n".join(lines)

    def beidou(text):
        iono = sidereon.parse_rinex_iono_corrections(text)
        stored = sidereon.parse_rinex_nav(text).iono_corrections
        assert (iono.beidou is None) is (stored.beidou is None)
        return iono.beidou

    assert beidou(text).alpha[0] == 2.142041921616e-08
    assert beidou(zeros) is None
    assert beidou(_with_beidou_set(text, *BEIDOU_SET)).alpha[0] == 2.142041921616e-08
    assert beidou(_with_beidou_set(zeros, *BEIDOU_SET)).alpha[0] == 2.0e-08


def test_a_solve_takes_a_set_of_zeros_only_when_it_is_stated():
    text = _read_nav("ESBC00DNK_R_20201770000_01D_MN.rnx")
    obs = sidereon.load_rinex_obs(
        os.path.join(
            CORE_FIXTURES, "obs", "ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx"
        )
    )
    options = sidereon.RinexSppOptions(
        obs,
        signal_policy=sidereon.SignalPolicy(
            [
                (sidereon.GnssSystem.GPS, ["C1C"]),
                (sidereon.GnssSystem.BEIDOU, ["C2I"]),
            ]
        ),
    )

    def solve(text, **stated):
        nav = sidereon.parse_rinex_nav(text)
        assembled = sidereon.solve_spp_from_rinex_obs(nav, obs, options)[0].solution
        inputs = sidereon.spp_inputs_from_rinex_obs(nav, obs, options)[0].inputs
        gps = nav.iono_corrections.gps
        config = sidereon.SppConfig(
            inputs.observations,
            inputs.t_rx_j2000_s,
            46_800.0,  # the ionosphere of 13:00, where the sets differ
            inputs.day_of_year,
            inputs.initial_guess,
            klobuchar=sidereon.SppKlobucharCoeffs(list(gps.alpha), list(gps.beta)),
            **stated,
        )
        position = sidereon.solve_broadcast(nav, config).position
        return list(assembled.position), list(position)

    none = solve(text)
    assert solve(_with_beidou_set(text, *ZERO_SET)) == none
    transmitted = solve(_with_beidou_set(text, *BEIDOU_SET))
    assert transmitted[0] != none[0]
    assert transmitted[1] != none[1]
    # Eight zeros state no set, as in the file.
    zeros = sidereon.SppKlobucharCoeffs()
    assert solve(text, beidou_klobuchar=zeros) == none
    assert solve(_with_beidou_set(text, *BEIDOU_SET), beidou_klobuchar=zeros) == (
        transmitted
    )


def test_encode_rinex_nav_round_trips_records():
    text = _read_nav("BRDC00GOP_R_20210010000_01D_MN.rnx")
    records = sidereon.parse_rinex_nav_records(text)
    assert records, "fixture should yield at least one Keplerian record"

    reparsed = sidereon.parse_rinex_nav_records(sidereon.encode_rinex_nav(records))
    assert len(reparsed) == len(records)
    for original, again in zip(records, reparsed):
        assert again.satellite == original.satellite
        assert again.message == original.message
        assert again.week == original.week
        assert _float_bits(again.elements.sqrt_a) == _float_bits(
            original.elements.sqrt_a
        )
        assert _float_bits(again.clock.af0) == _float_bits(original.clock.af0)


def test_a_malformed_leap_seconds_row_leaves_the_records_readable():
    text = _read_nav("ESBC00DNK_R_20201770000_01D_MN.rnx")
    lines = text.split("\n")
    row = next(i for i, line in enumerate(lines) if "LEAP SECONDS" in line)
    whole = sidereon.parse_rinex_nav(text)
    assert whole.leap_seconds == 18.0
    lines[row] = "bad".ljust(60) + "LEAP SECONDS"
    changed = "\n".join(lines)
    parsed = sidereon.parse_rinex_nav(changed)
    assert parsed.leap_seconds is None
    assert parsed.record_count == whole.record_count
    with pytest.raises(sidereon.RinexNavParseError):
        sidereon.parse_rinex_leap_seconds(changed)
