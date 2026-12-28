"""Tests for RINEX 4 BeiDou-3 CNAV-1/2/3 and NavIC L1 navigation records,
message preference, code-specific group delays in positioning, and typed
missing-delay / parse / write error payloads.
"""

import pathlib
import struct

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

MODERN_NAV_FIXTURES = pathlib.Path(CORE_FIXTURES) / "rinex_nav_modern"


def _f64_bits(value: float) -> int:
    return struct.unpack(">Q", struct.pack(">d", float(value)))[0]


def _assert_bits(actual: float, expected_hex: str, label: str = "") -> None:
    expected = int(expected_hex, 16)
    got = _f64_bits(actual)
    assert got == expected, f"{label}: {got:#018x} != {expected:#018x}"


def _assert_vec_bits(actual, expected_hexes: list[str], label: str = "") -> None:
    arr = np.asarray(actual, dtype=np.float64)
    assert arr.shape == (len(expected_hexes),)
    for i, exp in enumerate(expected_hexes):
        _assert_bits(float(arr[i]), exp, f"{label}[{i}]")


def _assert_eval(
    ev: sidereon.ModernBroadcastEvaluation, expected: dict, label: str
) -> None:
    assert isinstance(ev.position_m, np.ndarray)
    assert isinstance(ev.velocity_m_s, np.ndarray)
    _assert_vec_bits(ev.position_m, expected["position_m"], f"{label}.pos")
    _assert_vec_bits(ev.velocity_m_s, expected["velocity_m_s"], f"{label}.vel")
    _assert_bits(ev.clock_s, expected["clock_s"], f"{label}.clk")
    _assert_bits(ev.clock_polynomial_s, expected["clock_poly_s"], f"{label}.poly")
    _assert_bits(
        ev.relativistic_clock_s, expected["relativistic_clock_s"], f"{label}.rel"
    )
    _assert_bits(ev.group_delay_s, expected["group_delay_s"], f"{label}.tgd")
    assert ev.kepler_iterations == expected["kepler_iterations"]


def test_parse_and_evaluate_beidou_cnav_and_navic_l1_bit_exact():
    g = core_goldens()["api_470_final"]["rinex_nav_modern"]
    bds_text = (MODERN_NAV_FIXTURES / "beidou.rnx").read_text(encoding="utf-8")
    navic_text = (MODERN_NAV_FIXTURES / "navic.rnx").read_text(encoding="utf-8")

    bds_records = sidereon.parse_rinex_nav_modern(bds_text)
    navic_records = sidereon.parse_rinex_nav_modern(navic_text)
    assert len(bds_records) == 6
    assert len(navic_records) == 1

    sig_map = {
        "b3i": sidereon.BeidouSppSignal.B3I,
        "b1c_pilot": sidereon.BeidouSppSignal.B1C_PILOT,
        "b1c_data": sidereon.BeidouSppSignal.B1C_DATA,
        "b2a_pilot": sidereon.BeidouSppSignal.B2A_PILOT,
        "b2a_data": sidereon.BeidouSppSignal.B2A_DATA,
        "b2b_i": sidereon.BeidouSppSignal.B2B_I,
    }

    for rec, exp in zip(bds_records, g["parsed_beidou"], strict=True):
        assert rec.satellite == exp["satellite"]
        assert rec.message.rinex_token == exp["message"]
        assert rec.issue == exp["issue"]
        assert rec.is_usable == exp["is_usable"]
        if exp["delta_a_m"] is not None:
            _assert_bits(rec.delta_a_m, exp["delta_a_m"])
        for ev_exp in exp["evals"]:
            off = ev_exp["offset_s"]
            _assert_eval(
                rec.evaluate(off, off),
                ev_exp,
                f"{rec.satellite}_{exp['message']}_{off}",
            )
        for name, delay_hex in exp["code_delays_s"].items():
            _assert_bits(rec.beidou_code_delay_s(sig_map[name]), delay_hex, name)
        if exp["if_b1cp_b2ap_s"] is not None:
            _assert_bits(
                rec.beidou_ionosphere_free_delay_s(
                    sidereon.BeidouSppSignal.B1C_PILOT,
                    sidereon.BeidouSppSignal.B2A_PILOT,
                ),
                exp["if_b1cp_b2ap_s"],
            )
        if exp["if_b1cd_b2ap_s"] is not None:
            _assert_bits(
                rec.beidou_ionosphere_free_delay_s(
                    sidereon.BeidouSppSignal.B1C_DATA,
                    sidereon.BeidouSppSignal.B2A_PILOT,
                ),
                exp["if_b1cd_b2ap_s"],
            )

    navic_rec = navic_records[0]
    exp_n = g["parsed_navic"]
    assert navic_rec.satellite == exp_n["satellite"]
    assert navic_rec.message == sidereon.ModernNavMessage.NAVIC_L1
    assert navic_rec.issue == exp_n["issue"]
    assert navic_rec.is_usable == exp_n["is_usable"]
    for ev_exp in exp_n["evals"]:
        off = ev_exp["offset_s"]
        _assert_eval(navic_rec.evaluate(off, off), ev_exp, f"I10_{off}")
    _assert_bits(navic_rec.navic_l1_code_delay_s(False), exp_n["l1_pilot_s"])
    _assert_bits(navic_rec.navic_l1_code_delay_s(True), exp_n["l1_data_s"])
    _assert_bits(navic_rec.navic_l5_code_delay_s(), exp_n["l5_s"])

    # Verify token lookups and satellite type constants.
    assert (
        sidereon.ModernNavMessage.from_rinex(sidereon.GnssSystem.BEIDOU, "CNV1")
        == sidereon.ModernNavMessage.BEIDOU_CNAV1
    )
    assert (
        sidereon.ModernNavMessage.from_rinex(sidereon.GnssSystem.NAVIC, "L1NV")
        == sidereon.ModernNavMessage.NAVIC_L1
    )
    assert sidereon.ModernNavMessage.from_rinex(sidereon.GnssSystem.GPS, "CNV1") is None
    assert sidereon.BeidouSatelliteType.from_code(3) == sidereon.BeidouSatelliteType.MEO
    assert sidereon.BeidouSatelliteType.MEO.reference_axis_m == 27_906_100.0
    assert sidereon.BeidouSatelliteType.GEO.reference_axis_m == 42_162_200.0


def test_build_write_and_reparse_every_modern_field():
    g = core_goldens()["api_470_final"]["rinex_nav_modern"]
    bds_records = sidereon.parse_rinex_nav_modern(
        (MODERN_NAV_FIXTURES / "beidou.rnx").read_text(encoding="utf-8")
    )
    navic_rec = sidereon.parse_rinex_nav_modern(
        (MODERN_NAV_FIXTURES / "navic.rnx").read_text(encoding="utf-8")
    )[0]

    # Build BeiDou CNAV1 with every field populated.
    cnav1_fields = sidereon.BeidouCnavFields(
        satellite_type=sidereon.BeidouSatelliteType.MEO,
        top_sow=172_800.0,
        sisai=[2, -3, 1, 4],
        sismai=3,
        integrity=1,
        isc_b1cd_s=-1.25e-9,
        tgd_b1cp_s=8.5e-9,
        tgd_b2ap_s=2.25e-9,
        iode=9,
        iodc=17,
    )
    cnav1 = sidereon.ModernBroadcastRecord(
        "C19",
        sidereon.ModernNavMessage.BEIDOU_CNAV1,
        sidereon.NavEpoch(2026, 1, 4, 0, 0, 0.0),
        sidereon.GnssWeekTow(sidereon.TimeScale.BDT, 1044, 0.0),
        sidereon.GnssWeekTow(sidereon.TimeScale.BDT, 1044, 0.0),
        bds_records[0].elements,
        sidereon.ClockPolynomial(af0=-9.5e-4, af1=-3.5e-12, af2=1.0e-18, toc_sow=0.0),
        sidereon.ModernNavParameters.beidou(cnav1_fields),
        adot_m_s=-1.25e-2,
        delta_n_dot_rad_s2=1.15e-13,
        health=0,
        stated_transmission_time_sow=1800.0,
    )
    assert cnav1.to_rinex() == g["custom_cnav1_rinex"]
    reparsed_cnav1 = sidereon.ModernBroadcastRecord.from_rinex(cnav1.to_rinex())
    assert reparsed_cnav1 == cnav1
    assert reparsed_cnav1.parameters.kind == "beidou"
    assert reparsed_cnav1.parameters.navic_fields is None
    bf = reparsed_cnav1.parameters.beidou_fields
    assert bf is not None
    assert bf.satellite_type == sidereon.BeidouSatelliteType.MEO
    assert bf.top_sow == 172_800.0
    assert bf.sisai == [2, -3, 1, 4]
    assert bf.sismai == 3
    assert bf.integrity == 1
    assert bf.isc_b1cd_s == -1.25e-9
    assert bf.tgd_b1cp_s == 8.5e-9
    assert bf.tgd_b2ap_s == 2.25e-9
    assert bf.iode == 9
    assert bf.iodc == 17
    assert reparsed_cnav1.adot_m_s == -1.25e-2
    assert reparsed_cnav1.delta_n_dot_rad_s2 == 1.15e-13
    assert reparsed_cnav1.health == 0
    assert reparsed_cnav1.stated_transmission_time_sow == 1800.0
    assert reparsed_cnav1.transmission_time_sow == 1800.0
    _assert_eval(
        cnav1.evaluate(300.0, 300.0), g["custom_cnav1_eval_300"], "custom_cnav1"
    )
    _assert_bits(
        cnav1.beidou_code_delay_s(sidereon.BeidouSppSignal.B1C_DATA),
        g["custom_cnav1_b1cd_delay_s"],
    )

    # Build CNAV2 (with isc_b2ad_s) and CNAV3 (with tgd_b2bi_s) and verify fields.
    cnav2 = sidereon.ModernBroadcastRecord(
        "C19",
        sidereon.ModernNavMessage.BEIDOU_CNAV2,
        sidereon.NavEpoch(2026, 1, 4, 0, 0, 0.0),
        sidereon.GnssWeekTow(sidereon.TimeScale.BDT, 1044, 0.0),
        sidereon.GnssWeekTow(sidereon.TimeScale.BDT, 1044, 0.0),
        bds_records[0].elements,
        bds_records[0].clock,
        sidereon.BeidouCnavFields(
            satellite_type=sidereon.BeidouSatelliteType.MEO,
            top_sow=172_800.0,
            sisai=[1, -2, 0, 3],
            sismai=2,
            integrity=5,
            isc_b2ad_s=-2.5e-9,
            tgd_b1cp_s=8.5e-9,
            tgd_b2ap_s=2.25e-9,
            iode=4,
            iodc=11,
        ),
        adot_m_s=-0.01,
        delta_n_dot_rad_s2=1.0e-13,
        health=0,
        stated_transmission_time_sow=3600.0,
    )
    assert sidereon.ModernBroadcastRecord.from_rinex(cnav2.to_rinex()) == cnav2

    cnav3 = sidereon.ModernBroadcastRecord(
        "C19",
        sidereon.ModernNavMessage.BEIDOU_CNAV3,
        sidereon.NavEpoch(2026, 1, 4, 0, 0, 0.0),
        sidereon.GnssWeekTow(sidereon.TimeScale.BDT, 1044, 0.0),
        sidereon.GnssWeekTow(sidereon.TimeScale.BDT, 1044, 0.0),
        bds_records[0].elements,
        bds_records[0].clock,
        sidereon.BeidouCnavFields(
            satellite_type=sidereon.BeidouSatelliteType.MEO,
            top_sow=172_800.0,
            sisai=[0, -4, 0, 1],
            sismai=1,
            integrity=2,
            tgd_b2bi_s=-4.5e-9,
        ),
        adot_m_s=-0.01,
        delta_n_dot_rad_s2=1.0e-13,
        health=0,
        stated_transmission_time_sow=3600.0,
    )
    assert sidereon.ModernBroadcastRecord.from_rinex(cnav3.to_rinex()) == cnav3

    # Build NavIC L1NV (RSF = 0) with every applicable field populated.
    navic_fields = sidereon.NavicL1Fields(
        iodec=12,
        urai=4,
        rsf=0,
        tgd_l1p_l5_s=-3.5e-9,
        isc_s_l1p_s=1.5e-9,
        isc_l1d_l1p_s=2.75e-9,
    )
    custom_navic = sidereon.ModernBroadcastRecord(
        "I10",
        sidereon.ModernNavMessage.NAVIC_L1,
        navic_rec.clock_epoch,
        navic_rec.toc,
        navic_rec.toe,
        navic_rec.elements,
        navic_rec.clock,
        sidereon.ModernNavParameters.navic(navic_fields),
        adot_m_s=9.765625e-4,
        delta_n_dot_rad_s2=1.0e-14,
        health=0,
        stated_transmission_time_sow=300.0,
    )
    assert custom_navic.to_rinex() == g["custom_navic_rinex"]
    reparsed_navic = sidereon.ModernBroadcastRecord.from_rinex(custom_navic.to_rinex())
    assert reparsed_navic == custom_navic
    assert reparsed_navic.parameters.kind == "navic"
    assert reparsed_navic.parameters.beidou_fields is None
    nf = reparsed_navic.parameters.navic_fields
    assert nf is not None
    assert nf.iodec == 12
    assert nf.urai == 4
    assert nf.rsf == 0
    assert nf.tgd_l1p_l5_s == -3.5e-9
    assert nf.isc_s_l1p_s == 1.5e-9
    assert nf.isc_l1d_l1p_s == 2.75e-9
    _assert_eval(
        custom_navic.evaluate(300.0, 300.0), g["custom_navic_eval_300"], "custom_navic"
    )
    _assert_bits(
        custom_navic.navic_l1_code_delay_s(False), g["custom_navic_l1_pilot_s"]
    )
    _assert_bits(custom_navic.navic_l1_code_delay_s(True), g["custom_navic_l1_data_s"])
    _assert_bits(custom_navic.navic_l5_code_delay_s(), g["custom_navic_l5_s"])

    # Full RINEX 4.02 file encoding matches engine byte-for-byte.
    encoded = sidereon.encode_rinex_nav_modern([cnav1, custom_navic])
    assert encoded == g["custom_encoded"]
    reloaded = sidereon.parse_rinex_nav_modern(encoded)
    assert reloaded == [cnav1, custom_navic]

    # A record whose clock instant is not its clock epoch is not written.
    toc = navic_rec.toc
    next_week = sidereon.GnssWeekTow(toc.system, toc.week + 1, toc.tow_s)
    later = sidereon.ModernBroadcastRecord(
        "I10",
        sidereon.ModernNavMessage.NAVIC_L1,
        navic_rec.clock_epoch,
        next_week,
        next_week,
        navic_rec.elements,
        navic_rec.clock,
        sidereon.ModernNavParameters.navic(navic_fields),
        stated_transmission_time_sow=300.0,
    )
    for write in (
        later.to_rinex,
        lambda: sidereon.encode_rinex_nav_modern([later]),
    ):
        with pytest.raises(ValueError, match="toc is not the instant of clock_epoch"):
            write()

    # Verify KeplerianElements direct constructor matches parsed record.
    e = bds_records[0].elements
    rebuilt_e = sidereon.KeplerianElements(
        sqrt_a=e.sqrt_a,
        e=e.e,
        m0=e.m0,
        delta_n=e.delta_n,
        omega0=e.omega0,
        i0=e.i0,
        omega=e.omega,
        omega_dot=e.omega_dot,
        idot=e.idot,
        cuc=e.cuc,
        cus=e.cus,
        crc=e.crc,
        crs=e.crs,
        cic=e.cic,
        cis=e.cis,
        toe_sow=e.toe_sow,
    )
    assert rebuilt_e == e


def test_store_preference_issue_selection_and_station_positioning():
    g = core_goldens()["api_470_final"]["rinex_nav_modern"]
    bds_text = (MODERN_NAV_FIXTURES / "beidou.rnx").read_text(encoding="utf-8")
    store = sidereon.parse_rinex_nav(bds_text)
    assert store.modern_record_count == 6
    assert len(store.modern_records) == 6
    assert store.skipped == []
    assert store.departures == []

    sp = g["store_preference"]
    epoch = hex_to_f64(sp["epoch"])

    # Default preference is PREFER_LEGACY.
    assert store.message_preference == sidereon.NavMessagePreference.PREFER_LEGACY
    assert store.select_modern_record_at("C19", epoch) is None
    epoch_query = sidereon.ExactEpochQuery.from_binary_j2000_seconds(epoch)
    leg = store.try_position_optional_clock_selected_at_j2000_s("C19", epoch)
    assert leg is not None
    assert leg.clock_s is not None
    _assert_vec_bits(leg.position_ecef_m, sp["legacy_pos"], "legacy_pos")
    _assert_bits(leg.clock_s, sp["legacy_clk"], "legacy_clk")
    _assert_vec_bits(
        store.velocity_selected_at_epoch_query("C19", epoch_query, epoch),
        sp["legacy_vel"],
        "legacy_vel",
    )
    _assert_bits(store.single_frequency_group_delay_s("C19", epoch), sp["legacy_tgd"])

    # Checked legacy group delays via try_beidou_code_delay_m.
    d1_rec = next(r for r in store.records if r.satellite == "C19")
    d1_delays = d1_rec.group_delays
    _assert_bits(
        d1_delays.try_beidou_code_delay_m(sidereon.BeidouSppSignal.B1I),
        sp["d1_try_b1i_m"],
    )
    _assert_bits(
        d1_delays.try_beidou_code_delay_m(sidereon.BeidouSppSignal.B2I),
        sp["d1_try_b2i_m"],
    )
    _assert_bits(
        d1_delays.try_beidou_code_delay_m(sidereon.BeidouSppSignal.B3I),
        sp["d1_try_b3i_m"],
    )

    # Under PREFER_MODERN with legacy B1I active, clock+delay query fails cleanly.
    store.set_message_preference(sidereon.NavMessagePreference.PREFER_MODERN)
    with pytest.raises(sidereon.SolveError) as exc:
        store.try_position_optional_clock_selected_at_j2000_s("C19", epoch)
    assert exc.value.detail["family"] == "CoreError"
    assert exc.value.detail["kind"] == "missing_broadcast_group_delay"

    # With B1C_PILOT configured, modern CNAV1 is selected and evaluated bit-for-bit.
    store.set_beidou_spp_signals(
        sidereon.BeidouSppSignal.B1C_PILOT, sidereon.BeidouSppSignal.B3I
    )
    selected_mod = store.select_modern_record_at("C19", epoch)
    assert selected_mod is not None
    assert selected_mod.satellite == "C19"
    mod = store.try_position_optional_clock_selected_at_j2000_s("C19", epoch)
    assert mod is not None
    assert mod.clock_s is not None
    _assert_vec_bits(mod.position_ecef_m, sp["modern_pos"], "modern_pos")
    _assert_bits(mod.clock_s, sp["modern_clk"], "modern_clk")
    _assert_vec_bits(
        store.velocity_selected_at_epoch_query("C19", epoch_query, epoch),
        sp["modern_vel"],
        "modern_vel",
    )
    _assert_bits(store.single_frequency_group_delay_s("C19", epoch), sp["modern_tgd"])

    # Issue selection on modern records and BroadcastEphemeris.from_records.
    cnv1_c19 = next(
        r
        for r in store.modern_records
        if r.satellite == "C19" and r.message == sidereon.ModernNavMessage.BEIDOU_CNAV1
    )
    assert cnv1_c19.issue is not None
    by_issue = store.select_modern_by_issue_at(
        "C19", sidereon.ModernNavMessage.BEIDOU_CNAV1, cnv1_c19.issue, epoch
    )
    assert by_issue == cnv1_c19
    rebuilt_store = sidereon.BroadcastEphemeris.from_records(modern_records=[cnv1_c19])
    assert rebuilt_store.modern_record_count == 1
    rebuilt_store.extend_modern_records([store.modern_records[1]])
    assert rebuilt_store.modern_record_count == 2

    # Station positioning (NICO00CYP) with BeiDou-3 CNAV SF, IF, RTKLIB, placement.
    st_g = g["station"]
    station_store = sidereon.parse_rinex_nav(
        (MODERN_NAV_FIXTURES / "station.rnx").read_text(encoding="utf-8")
    )
    tsv_lines = (
        (MODERN_NAV_FIXTURES / "station.tsv").read_text(encoding="utf-8").splitlines()
    )
    nominal = [float(x) for x in tsv_lines[1].split()]
    raw = [
        (cols[0], float(cols[1]), float(cols[2]))
        for line in tsv_lines[2:]
        for cols in [line.split()]
    ]
    t_rx = hex_to_f64(st_g["t_rx_j2000_s"])
    rx_epoch = sidereon.RtklibEpoch.from_civil(2026, 1, 4, 0, 0, 0.0)
    initial_guess = [nominal[0] + 30.0, nominal[1] + 30.0, nominal[2] + 30.0, 0.0]
    corr = sidereon.SppCorrections(ionosphere=False, troposphere=True)

    # B1C_PILOT single-frequency
    station_store.set_beidou_spp_signals(
        sidereon.BeidouSppSignal.B1C_PILOT, sidereon.BeidouSppSignal.B3I
    )
    cfg_b1cp = sidereon.SppConfig(
        observations=[sidereon.SppObservation(sat, p1) for sat, p1, _ in raw],
        t_rx_j2000_s=t_rx,
        t_rx_second_of_day_s=0.0,
        day_of_year=4.0,
        initial_guess=initial_guess,
        corrections=corr,
    )
    sol_b1cp = sidereon.solve_broadcast(station_store, cfg_b1cp)
    _assert_vec_bits(sol_b1cp.position, st_g["spp_b1cp"]["position"], "spp_b1cp.pos")
    _assert_bits(sol_b1cp.rx_clock_s, st_g["spp_b1cp"]["rx_clock_s"], "spp_b1cp.clk")

    # RTKLIB SPP on B1C_PILOT
    rtk_b1cp = sidereon.solve_rtklib(station_store, cfg_b1cp, rx_epoch)
    _assert_vec_bits(
        rtk_b1cp.position_m, st_g["rtklib_b1cp"]["position_m"], "rtklib_b1cp.pos"
    )
    _assert_bits(
        rtk_b1cp.gps_clock_s, st_g["rtklib_b1cp"]["gps_clock_s"], "rtklib_b1cp.gps_clk"
    )
    for actual_clk, exp_clk in zip(
        rtk_b1cp.inter_system_clock_s,
        st_g["rtklib_b1cp"]["inter_system_clock_s"],
        strict=True,
    ):
        _assert_bits(actual_clk, exp_clk, "rtklib_b1cp.isb")

    # B2A_PILOT single-frequency
    station_store.set_beidou_spp_signals(
        sidereon.BeidouSppSignal.B2A_PILOT, sidereon.BeidouSppSignal.B3I
    )
    cfg_b2ap = sidereon.SppConfig(
        observations=[sidereon.SppObservation(sat, p2) for sat, _, p2 in raw],
        t_rx_j2000_s=t_rx,
        t_rx_second_of_day_s=0.0,
        day_of_year=4.0,
        initial_guess=initial_guess,
        corrections=corr,
    )
    sol_b2ap = sidereon.solve_broadcast(station_store, cfg_b2ap)
    _assert_vec_bits(sol_b2ap.position, st_g["spp_b2ap"]["position"], "spp_b2ap.pos")
    _assert_bits(sol_b2ap.rx_clock_s, st_g["spp_b2ap"]["rx_clock_s"], "spp_b2ap.clk")

    # B1C_PILOT / B2A_PILOT ionosphere-free
    f1 = sidereon.BeidouSppSignal.B1C_PILOT.frequency_hz
    f2 = sidereon.BeidouSppSignal.B2A_PILOT.frequency_hz
    station_store.set_beidou_spp_signals(
        sidereon.BeidouSppSignal.B1C_PILOT, sidereon.BeidouSppSignal.B2A_PILOT
    )
    cfg_if = sidereon.SppConfig(
        observations=[
            sidereon.SppObservation(sat, sidereon.ionosphere_free(p1, p2, f1, f2))
            for sat, p1, p2 in raw
        ],
        t_rx_j2000_s=t_rx,
        t_rx_second_of_day_s=0.0,
        day_of_year=4.0,
        initial_guess=initial_guess,
        corrections=corr,
        pseudorange_code=sidereon.PseudorangeCode.IONOSPHERE_FREE,
    )
    sol_if = sidereon.solve_broadcast(station_store, cfg_if)
    _assert_vec_bits(sol_if.position, st_g["spp_if"]["position"], "spp_if.pos")
    _assert_bits(sol_if.rx_clock_s, st_g["spp_if"]["rx_clock_s"], "spp_if.clk")

    # Placement pseudoranges with beidou_ionosphere_free_code_at.
    placed_obs = [
        sidereon.SppObservation(
            sat,
            station_store.beidou_ionosphere_free_code_at(sat, rx_epoch, p1, p2),
        )
        for sat, p1, p2 in raw
    ]
    cfg_placed = sidereon.SppConfig(
        observations=placed_obs,
        t_rx_j2000_s=t_rx,
        t_rx_second_of_day_s=0.0,
        day_of_year=4.0,
        initial_guess=initial_guess,
        corrections=corr,
        pseudorange_code=sidereon.PseudorangeCode.IONOSPHERE_FREE,
    )
    placement = sidereon.SppPlacementOptions(
        {sat: p1 for sat, p1, _ in raw}, beidou_if_bias_corrected=True
    )
    sol_placed = sidereon.solve_with_placement_pseudoranges(
        station_store, cfg_placed, placement
    )
    _assert_vec_bits(
        sol_placed.position,
        st_g["spp_placed_if_bias_corrected"]["position"],
        "spp_placed.pos",
    )
    _assert_bits(
        sol_placed.rx_clock_s,
        st_g["spp_placed_if_bias_corrected"]["rx_clock_s"],
        "spp_placed.clk",
    )


def test_missing_group_delay_parse_and_write_typed_errors():
    bds_text = (MODERN_NAV_FIXTURES / "beidou.rnx").read_text(encoding="utf-8")
    bds_records = sidereon.parse_rinex_nav_modern(bds_text)
    cnv1 = bds_records[0]

    # Missing code delay on ModernBroadcastRecord (CNV1 has no B2b_I).
    with pytest.raises(ValueError) as exc:
        cnv1.beidou_code_delay_s(sidereon.BeidouSppSignal.B2B_I)
    assert exc.value.detail["family"] == "CoreError"
    assert exc.value.detail["kind"] == "missing_broadcast_group_delay"
    assert isinstance(exc.value.detail["delay_message"], str)

    # Missing legacy delay on BroadcastGroupDelays.
    delays = sidereon.BroadcastGroupDelays.beidou(1.0e-8, 2.0e-8)
    with pytest.raises(ValueError) as exc:
        delays.try_beidou_code_delay_m(sidereon.BeidouSppSignal.B1C_PILOT)
    assert exc.value.detail["family"] == "CoreError"
    assert exc.value.detail["kind"] == "missing_broadcast_group_delay"

    with pytest.raises(ValueError) as exc:
        delays.beidou_code_delay_m(sidereon.BeidouSppSignal.B1C_PILOT)
    assert exc.value.detail["family"] == "BroadcastGroupDelaysError"

    # Missing group delay in solve_broadcast and solve_rtklib on station.rnx.
    station_store = sidereon.parse_rinex_nav(
        (MODERN_NAV_FIXTURES / "station.rnx").read_text(encoding="utf-8")
    )
    tsv_lines = (
        (MODERN_NAV_FIXTURES / "station.tsv").read_text(encoding="utf-8").splitlines()
    )
    nominal = [float(x) for x in tsv_lines[1].split()]
    raw = [
        (cols[0], float(cols[1]), float(cols[2]))
        for line in tsv_lines[2:]
        for cols in [line.split()]
    ]
    t_rx = hex_to_f64(
        core_goldens()["api_470_final"]["rinex_nav_modern"]["station"]["t_rx_j2000_s"]
    )
    rx_epoch = sidereon.RtklibEpoch.from_civil(2026, 1, 4, 0, 0, 0.0)
    initial_guess = [nominal[0] + 30.0, nominal[1] + 30.0, nominal[2] + 30.0, 0.0]

    station_store.set_beidou_spp_signals(
        sidereon.BeidouSppSignal.B2A_DATA, sidereon.BeidouSppSignal.B3I
    )
    cfg_missing = sidereon.SppConfig(
        observations=[sidereon.SppObservation(sat, p2) for sat, _, p2 in raw],
        t_rx_j2000_s=t_rx,
        t_rx_second_of_day_s=0.0,
        day_of_year=4.0,
        initial_guess=initial_guess,
        corrections=sidereon.SppCorrections(ionosphere=False, troposphere=False),
    )
    with pytest.raises(sidereon.SolveError) as exc:
        sidereon.solve_broadcast(station_store, cfg_missing)
    assert exc.value.detail["family"] == "SppError"
    assert exc.value.detail["kind"] == "invalid_input"
    assert exc.value.detail["reason"] == "missing"

    with pytest.raises(sidereon.RtklibSppError) as exc:
        sidereon.solve_rtklib(station_store, cfg_missing, rx_epoch)
    assert exc.value.detail["kind"] == "missing_group_delay"

    # NavIC L1 missing RSF raises MissingBroadcastGroupDelay on record & positioning.
    navic_rec = sidereon.parse_rinex_nav_modern(
        (MODERN_NAV_FIXTURES / "navic.rnx").read_text(encoding="utf-8")
    )[0]
    navic_no_rsf = sidereon.ModernBroadcastRecord(
        "I10",
        sidereon.ModernNavMessage.NAVIC_L1,
        navic_rec.clock_epoch,
        navic_rec.toc,
        navic_rec.toe,
        navic_rec.elements,
        navic_rec.clock,
        sidereon.NavicL1Fields(),
    )
    with pytest.raises(ValueError) as exc:
        navic_no_rsf.navic_l1_code_delay_s(False)
    assert exc.value.detail["kind"] == "missing_broadcast_group_delay"
    with pytest.raises(ValueError) as exc:
        navic_no_rsf.navic_l5_code_delay_s()
    assert exc.value.detail["kind"] == "missing_broadcast_group_delay"

    # RinexNavParseError and RinexNavWriteError attach structured detail.
    assert sidereon.RinexNavParseError("manual").detail is None
    assert sidereon.RinexNavWriteError("manual").detail is None

    with pytest.raises(sidereon.RinexNavParseError) as exc:
        sidereon.parse_rinex_nav_modern("not a RINEX header\n")
    assert exc.value.detail["family"] == "NavParseError"
    assert exc.value.detail["kind"] == "missing_header_end"

    bad_ver = (
        "     9.99           NAVIGATION DATA     M                   "
        "RINEX VERSION / TYPE\n" + " " * 60 + "END OF HEADER\n"
    )
    with pytest.raises(sidereon.RinexNavParseError) as exc:
        sidereon.parse_rinex_nav_frames(bad_ver)
    assert exc.value.detail["family"] == "NavParseError"
    assert exc.value.detail["kind"] == "unsupported_header"

    with pytest.raises(sidereon.RinexNavParseError) as exc:
        sidereon.ModernBroadcastRecord.from_rinex("> EPH C19 CNV1\ntruncated\n")
    assert exc.value.detail["family"] == "NavParseError"

    # Unrepresentable huge finite value triggers RinexNavWriteError with detail.
    huge_clock = sidereon.ClockPolynomial(af0=1.0e120, af1=0.0, af2=0.0, toc_sow=0.0)
    unwritable = sidereon.ModernBroadcastRecord(
        "C19",
        sidereon.ModernNavMessage.BEIDOU_CNAV1,
        cnv1.clock_epoch,
        cnv1.toc,
        cnv1.toe,
        cnv1.elements,
        huge_clock,
        cnv1.parameters,
    )
    with pytest.raises(sidereon.RinexNavWriteError) as exc:
        unwritable.to_rinex()
    assert exc.value.detail["family"] == "NavWriteError"
    assert exc.value.detail["kind"] == "not_representable"
