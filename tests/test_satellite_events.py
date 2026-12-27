"""Bit-exact tests for satellite_events detection, combining, and post-event seeding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64


def _fx():
    return core_goldens()["api_460"]["satellite_events"]


def _bits(value: float) -> str:
    return float(value).hex()


def _hex_bits(hex_str: str) -> str:
    return float(hex_to_f64(hex_str)).hex()


def _assert_evidence_bits(actual, expected) -> None:
    assert actual.kind == expected["kind"]
    kind = expected["kind"]
    if kind in ("sp3_maneuver_flag", "sp3_clock_event_flag"):
        assert actual.records == expected["records"]
    elif kind == "product_disagreement":
        assert _bits(actual.separation_m) == _hex_bits(expected["separation_m"])
        assert _bits(actual.bound_m) == _hex_bits(expected["bound_m"])
    elif kind == "hold_out_residual":
        assert _bits(actual.residual_m) == _hex_bits(expected["residual_m"])
        assert _bits(actual.tolerance_m) == _hex_bits(expected["tolerance_m"])
    elif kind == "arc_fit_residual":
        assert _bits(actual.rms_3d_m) == _hex_bits(expected["rms_3d_m"])
        assert _bits(actual.bound_m) == _hex_bits(expected["bound_m"])
        assert actual.samples == expected["samples"]
    elif kind == "broadcast_health":
        assert actual.health == expected["health"]
        assert actual.records == expected["records"]
    elif kind == "broadcast_upload":
        assert _bits(actual.toe_offset_s) == _hex_bits(expected["toe_offset_s"])
    elif kind == "broadcast_orbit_step":
        assert _bits(actual.separation_m) == _hex_bits(expected["separation_m"])
        assert _bits(actual.bound_m) == _hex_bits(expected["bound_m"])
        assert _bits(actual.semi_major_axis_step_m) == _hex_bits(
            expected["semi_major_axis_step_m"]
        )
        assert _bits(actual.along_track_delta_v_m_s) == _hex_bits(
            expected["along_track_delta_v_m_s"]
        )
    elif kind == "broadcast_clock_step":
        assert _bits(actual.step_s) == _hex_bits(expected["step_s"])
        assert _bits(actual.bound_s) == _hex_bits(expected["bound_s"])
    elif kind == "clock_series_step":
        assert _bits(actual.step_s) == _hex_bits(expected["step_s"])
        assert _bits(actual.noise_s) == _hex_bits(expected["noise_s"])
        assert _bits(actual.threshold_sigmas) == _hex_bits(expected["threshold_sigmas"])
    else:
        raise AssertionError(f"unexpected evidence kind: {kind!r}")


def _assert_event_bits(actual, expected) -> None:
    assert actual.satellite == expected["satellite"]
    assert actual.kind.label == expected["kind"]
    assert _bits(actual.start_j2000_s) == _hex_bits(expected["start_j2000_s"])
    if expected["end_j2000_s"] is None:
        assert actual.end_j2000_s is None
    else:
        assert actual.end_j2000_s is not None
        assert _bits(actual.end_j2000_s) == _hex_bits(expected["end_j2000_s"])
    assert len(actual.evidence) == len(expected["evidence"])
    for ev_actual, ev_expected in zip(actual.evidence, expected["evidence"]):
        _assert_evidence_bits(ev_actual, ev_expected)
    size = actual.size()
    if expected["size"] is None:
        assert size is None
    else:
        assert size is not None
        assert size.kind == expected["size"]["kind"]
        assert _bits(size.value) == _hex_bits(expected["size"]["value"])
        if size.kind == "position_m":
            assert size.position_m is not None
            assert _bits(size.position_m) == _hex_bits(expected["size"]["value"])
            assert size.along_track_delta_v_m_s is None
            assert size.clock_s is None
        elif size.kind == "along_track_delta_v_m_s":
            assert size.along_track_delta_v_m_s is not None
            assert _bits(size.along_track_delta_v_m_s) == _hex_bits(
                expected["size"]["value"]
            )
            assert size.position_m is None
            assert size.clock_s is None
        elif size.kind == "clock_s":
            assert size.clock_s is not None
            assert _bits(size.clock_s) == _hex_bits(expected["size"]["value"])
            assert size.position_m is None
            assert size.along_track_delta_v_m_s is None


def _assert_arcs_bits(actual, expected) -> None:
    assert len(actual) == len(expected)
    for arc, exp in zip(actual, expected):
        assert arc.satellite == exp["satellite"]
        assert _bits(arc.start_j2000_s) == _hex_bits(exp["start_j2000_s"])
        assert _bits(arc.end_j2000_s) == _hex_bits(exp["end_j2000_s"])
        assert _bits(arc.duration_s()) == _hex_bits(exp["duration_s"])


def _assert_timeline_bits(actual, expected) -> None:
    assert actual is not None
    assert actual.satellite == expected["satellite"]
    assert _bits(actual.first_j2000_s) == _hex_bits(expected["first_j2000_s"])
    assert _bits(actual.last_j2000_s) == _hex_bits(expected["last_j2000_s"])
    assert len(actual.events) == len(expected["events"])
    for ev_actual, ev_expected in zip(actual.events, expected["events"]):
        _assert_event_bits(ev_actual, ev_expected)
    assert len(actual.untested) == len(expected["untested"])
    for span, exp in zip(actual.untested, expected["untested"]):
        assert _bits(span.start_j2000_s) == _hex_bits(exp["start_j2000_s"])
        assert _bits(span.end_j2000_s) == _hex_bits(exp["end_j2000_s"])
        assert span.reason.label == exp["reason"]
    for idx, exp_clean in enumerate(expected["clean_history_after_s"]):
        clean = actual.clean_history_after_s(idx)
        if exp_clean is None:
            assert clean is None
        else:
            assert clean is not None
            assert _bits(clean) == _hex_bits(exp_clean)
    assert actual.clean_history_after_s(len(actual.events) + 5) is None
    _assert_arcs_bits(
        actual.event_free_arcs(sidereon.FitTarget.ORBIT), expected["arcs_orbit"]
    )
    _assert_arcs_bits(
        actual.event_free_arcs(sidereon.FitTarget.CLOCK), expected["arcs_clock"]
    )
    _assert_arcs_bits(
        actual.event_free_arcs(sidereon.FitTarget.ORBIT_AND_CLOCK),
        expected["arcs_orbit_and_clock"],
    )


def _g03_sp3_products():
    sp3_dir = Path(CORE_FIXTURES) / "sp3"
    return [
        sidereon.load_sp3(
            (
                sp3_dir / f"IGS0OPSFIN_2024{day:03d}0000_01D_15M_ORB_G03_G04_G05.SP3"
            ).read_bytes()
        )
        for day in (4, 5, 6)
    ]


def test_options_and_value_types():
    assert sidereon.SatelliteEventKind.MANEUVER.label == "maneuver"
    assert sidereon.SatelliteEventKind.CLOCK_JUMP.label == "clock_jump"
    assert sidereon.SatelliteEventKind.OUTAGE.label == "outage"
    assert (
        len(
            {
                sidereon.SatelliteEventKind.MANEUVER,
                sidereon.SatelliteEventKind.CLOCK_JUMP,
                sidereon.SatelliteEventKind.OUTAGE,
            }
        )
        == 3
    )

    assert sidereon.UntestedReason.TOO_FEW_SAMPLES.label == "too_few_samples"
    assert sidereon.UntestedReason.GAP_TOO_LONG.label == "gap_too_long"
    assert sidereon.UntestedReason.FIT_FAILED.label == "fit_failed"
    assert sidereon.UntestedReason.CLOCK_GAP.label == "clock_gap"
    assert (
        sidereon.UntestedReason.BROADCAST_EXTRAPOLATION.label
        == "broadcast_extrapolation"
    )
    assert sidereon.UntestedReason.ISOLATED_DATA_SET.label == "isolated_data_set"
    assert sidereon.UntestedReason.RUN_END.label == "run_end"

    assert sidereon.FitTarget.ORBIT.label == "orbit"
    assert sidereon.FitTarget.CLOCK.label == "clock"
    assert sidereon.FitTarget.ORBIT_AND_CLOCK.label == "orbit_and_clock"

    sel_all = sidereon.SatelliteSelection.ALL
    assert sel_all == sidereon.SatelliteSelection()
    assert sel_all == sidereon.SatelliteSelection.all()
    assert sel_all.kind == "all"
    assert sel_all.selected_system is None
    assert sel_all.selected_satellites is None

    sel_sys = sidereon.SatelliteSelection.system(sidereon.GnssSystem.GPS)
    assert sel_sys.kind == "system"
    assert sel_sys.selected_system == sidereon.GnssSystem.GPS
    assert sel_sys.selected_satellites is None

    sel_sats = sidereon.SatelliteSelection.satellites(["G03", "G04"])
    assert sel_sats.kind == "satellites"
    assert sel_sats.selected_system is None
    assert sel_sats.selected_satellites == ["G03", "G04"]

    issue = sidereon.BroadcastIssue(46, sidereon.NavMessage.GPS_LNAV)
    assert issue.issue == 46
    assert issue.message == sidereon.NavMessage.GPS_LNAV
    assert issue == sidereon.BroadcastIssue(46, sidereon.NavMessage.GPS_LNAV)

    sample = sidereon.ClockSample(7.5e8, 1.25e-4)
    assert sample.epoch_j2000_s == 7.5e8
    assert sample.clock_s == 1.25e-4

    gap = sidereon.GapFitOptions()
    assert gap.side_s == 21600.0
    assert gap.min_side_samples == 9
    assert gap.max_gap_s == 172800.0
    assert gap.bound_m == 500.0
    assert isinstance(gap.fit, sidereon.OrbitFitOptions)
    assert gap.validity == sidereon.ValidityMode.PERMISSIVE

    custom_gap = sidereon.GapFitOptions(
        side_s=14400.0,
        min_side_samples=6,
        max_gap_s=86400.0,
        bound_m=250.0,
        fit=sidereon.OrbitFitOptions.trust_region(),
        validity=sidereon.ValidityMode.STRICT,
    )
    assert custom_gap.side_s == 14400.0
    assert custom_gap.min_side_samples == 6
    assert custom_gap.max_gap_s == 86400.0
    assert custom_gap.bound_m == 250.0
    assert custom_gap.validity == sidereon.ValidityMode.STRICT

    orbit_opts = sidereon.Sp3OrbitEventOptions()
    assert orbit_opts.satellites == sidereon.SatelliteSelection.ALL
    assert orbit_opts.product_disagreement_bound_m == 10.0
    assert orbit_opts.hold_out_tolerance_m is None
    assert orbit_opts.orbit_residual_tolerance == sidereon.Sp3OrbitResidualTolerance()
    assert orbit_opts.gap_fit is not None
    assert orbit_opts.gap_fit.bound_m == 500.0

    disabled_orbit = sidereon.Sp3OrbitEventOptions(
        satellites=sel_sats,
        product_disagreement_bound_m=None,
        orbit_residual_tolerance=None,
        gap_fit=None,
    )
    assert disabled_orbit.satellites == sel_sats
    assert disabled_orbit.product_disagreement_bound_m is None
    assert disabled_orbit.hold_out_tolerance_m is None
    assert disabled_orbit.orbit_residual_tolerance is None
    assert disabled_orbit.gap_fit is None

    clock_opts = sidereon.ClockJumpOptions()
    assert clock_opts.satellites == sidereon.SatelliteSelection.ALL
    assert clock_opts.threshold_sigmas == 5.0
    assert clock_opts.min_step_s == 1.0e-12
    assert clock_opts.min_differences == 10
    assert clock_opts.gap_factor == 1.5

    bcast_opts = sidereon.BroadcastEventOptions()
    assert bcast_opts.satellites == sidereon.SatelliteSelection.ALL
    assert bcast_opts.orbit_step_bound_m == 300.0
    assert bcast_opts.clock_step_bound_s == 1.0e-6
    assert bcast_opts.max_extrapolation_s == 3600.0


def test_sp3_orbit_and_clock_events_match_engine_bits_on_g03_20240105():
    fx = _fx()
    sp3_004, sp3_005, sp3_006 = _g03_sp3_products()

    # Passing products out of order must rank by first epoch identically.
    orbit_report = sidereon.sp3_orbit_events([sp3_006, sp3_004, sp3_005])
    assert orbit_report.time_scale == sidereon.TimeScale.GPST
    assert orbit_report.time_scale.abbrev == fx["sp3_orbit"]["time_scale"]
    assert list(orbit_report.satellites.keys()) == ["G03", "G04", "G05"]
    assert orbit_report.timeline("G99") is None
    for sat in ("G03", "G04", "G05"):
        _assert_timeline_bits(orbit_report.timeline(sat), fx["sp3_orbit"][sat])
        assert orbit_report.satellites[sat] == orbit_report.timeline(sat)
    assert len(orbit_report.events()) == 1
    assert len(orbit_report.event_free_arcs(sidereon.FitTarget.ORBIT)) == 4

    g03_only = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"])
        ),
    )
    assert list(g03_only.satellites.keys()) == ["G03"]
    assert g03_only.timeline("G03") == orbit_report.timeline("G03")
    assert (
        len(g03_only.timeline("G03").events_of(sidereon.SatelliteEventKind.MANEUVER))
        == 1
    )
    assert (
        g03_only.timeline("G03").events_of(sidereon.SatelliteEventKind.CLOCK_JUMP) == []
    )

    declined = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(gap_fit=sidereon.GapFitOptions(max_gap_s=3600.0)),
    )
    _assert_timeline_bits(declined.timeline("G03"), fx["sp3_orbit_declined_gap_g03"])

    sp3_dir = Path(CORE_FIXTURES) / "sp3"
    ultra_1800 = sidereon.load_sp3(
        (sp3_dir / "IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3").read_bytes()
    )
    ultra_0000 = sidereon.load_sp3(
        (sp3_dir / "IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3").read_bytes()
    )
    ultra_report = sidereon.sp3_orbit_events(
        [ultra_1800, ultra_0000],
        sidereon.Sp3OrbitEventOptions(
            product_disagreement_bound_m=1.0e-6,
            orbit_residual_tolerance=None,
            gap_fit=None,
        ),
    )
    assert len(ultra_report.events()) == fx["ultra_disagreement"]["event_count"]
    largest_sep = max(
        ev.size().position_m
        for ev in ultra_report.events()
        if ev.size() is not None and ev.size().position_m is not None
    )
    assert _bits(largest_sep) == _hex_bits(
        fx["ultra_disagreement"]["largest_separation_m"]
    )

    clock_report = sidereon.sp3_clock_events([sp3_004, sp3_005, sp3_006])
    assert clock_report.time_scale.abbrev == fx["sp3_clock"]["time_scale"]
    for sat in ("G03", "G04", "G05"):
        _assert_timeline_bits(clock_report.timeline(sat), fx["sp3_clock"][sat])

    step_at = sidereon.j2000_seconds(2024, 1, 5, 6, 0, 0.0)
    g05_samples = []
    for product in (sp3_004, sp3_005, sp3_006):
        epochs = product.epochs_j2000_seconds
        for idx, epoch_s in enumerate(epochs):
            clock_s = product.state("G05", idx).clock_s
            if clock_s is not None:
                offset = 2.0e-9 if float(epoch_s) >= step_at else 0.0
                g05_samples.append(
                    sidereon.ClockSample(float(epoch_s), float(clock_s) + offset)
                )
    g05_samples.reverse()
    clock_step_tl = sidereon.clock_series_jumps("G05", g05_samples)
    _assert_timeline_bits(clock_step_tl, fx["clock_series_g05_step"])


def test_the_hold_out_check_has_a_flat_and_an_orbit_tolerance():
    sp3_004, sp3_005, sp3_006 = _g03_sp3_products()

    def hold_out(**options):
        report = sidereon.sp3_orbit_events(
            [sp3_004, sp3_005, sp3_006],
            sidereon.Sp3OrbitEventOptions(
                product_disagreement_bound_m=None, gap_fit=None, **options
            ),
        )
        return report.timeline("G03")

    # The maneuver lies in a gap, so this check alone needs a tolerance of zero.
    follows = sidereon.Sp3OrbitResidualTolerance(base_m=0.0, bound_factor=0.0)
    assert hold_out().events == hold_out(hold_out_tolerance_m=1.0).events == []
    assert hold_out(hold_out_tolerance_m=0.0).events
    assert hold_out(orbit_residual_tolerance=follows).events
    assert hold_out(orbit_residual_tolerance=None).events == []
    without_limits = hold_out(
        orbit_residual_tolerance=sidereon.Sp3OrbitResidualTolerance(
            built_in_limits=False
        )
    )
    assert without_limits.events == []
    assert sidereon.UntestedReason.NO_ORBIT_LIMITS in {
        span.reason for span in without_limits.untested
    }
    with pytest.raises(ValueError, match="not both"):
        sidereon.Sp3OrbitEventOptions(
            hold_out_tolerance_m=1.0,
            orbit_residual_tolerance=sidereon.Sp3OrbitResidualTolerance(),
        )


def test_broadcast_events_combine_and_post_event_seed_match_engine_bits():
    fx = _fx()
    sp3_004, sp3_005, sp3_006 = _g03_sp3_products()
    nav_path = (
        Path(CORE_FIXTURES) / "nav" / "BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx"
    )
    nav = sidereon.parse_rinex_nav(nav_path.read_text(encoding="ascii"))

    broadcast_report = sidereon.broadcast_events(nav)
    assert broadcast_report.time_scale == sidereon.TimeScale.GPST
    assert broadcast_report.time_scale.abbrev == fx["broadcast"]["time_scale"]
    for sat in ("G03", "G04", "G05"):
        _assert_timeline_bits(broadcast_report.timeline(sat), fx["broadcast"][sat])

    orbit_report = sidereon.sp3_orbit_events([sp3_004, sp3_005, sp3_006])
    clock_report = sidereon.sp3_clock_events([sp3_004, sp3_005, sp3_006])
    combined = orbit_report.combine(clock_report).combine(broadcast_report)
    assert combined.time_scale.abbrev == fx["combined"]["time_scale"]
    for sat in ("G03", "G04", "G05"):
        _assert_timeline_bits(combined.timeline(sat), fx["combined"][sat])

    oracle_path = Path(CORE_FIXTURES) / "rtk" / "rtklib_ephpos_post_event_seed.json"
    oracle = json.loads(oracle_path.read_text(encoding="ascii"))
    g03_nav_event = broadcast_report.timeline("G03").events[0]
    g03_sp3_event = orbit_report.timeline("G03").events[0]
    assert g03_nav_event.end_j2000_s is not None
    assert g03_sp3_event.end_j2000_s is not None

    for idx, (case, exp) in enumerate(
        zip(oracle["cases"], fx["post_event_seed_cases"])
    ):
        epoch_s = float(case[0]) + hex_to_f64("0x" + case[1])
        requested = None if idx == 0 else epoch_s
        seed = sidereon.post_event_broadcast_seed(nav, g03_nav_event, requested)
        assert seed.satellite == exp["satellite"]
        assert _bits(seed.epoch_j2000_s) == _hex_bits(exp["epoch_j2000_s"])
        assert isinstance(seed.position_ecef_m, np.ndarray)
        assert isinstance(seed.velocity_ecef_m_s, np.ndarray)
        assert [_bits(v) for v in seed.position_ecef_m] == [
            _hex_bits(h) for h in exp["position_ecef_m"]
        ]
        assert [_bits(v) for v in seed.velocity_ecef_m_s] == [
            _hex_bits(h) for h in exp["velocity_ecef_m_s"]
        ]
        assert _bits(seed.clock_s) == _hex_bits(exp["clock_s"])
        assert _bits(seed.clock_drift_s_s) == _hex_bits(exp["clock_drift_s_s"])
        assert _bits(seed.toe_j2000_s) == _hex_bits(exp["toe_j2000_s"])
        assert _bits(seed.transmitted_j2000_s) == _hex_bits(exp["transmitted_j2000_s"])
        assert _bits(seed.post_event_j2000_s) == _hex_bits(exp["post_event_j2000_s"])
        assert seed.issue_of_data == sidereon.BroadcastIssue(
            46, sidereon.NavMessage.GPS_LNAV
        )
        assert seed.sv_accuracy_m is not None
        assert _bits(seed.sv_accuracy_m) == _hex_bits(exp["sv_accuracy_m"])
        assert _bits(seed.broadcast_history_s) == _hex_bits(exp["broadcast_history_s"])

        # Direct comparison with the RTKLIB ephpos oracle bits as well.
        oracle_vals = [hex_to_f64("0x" + token) for token in case[3:11]]
        actual_vals = [
            *seed.position_ecef_m.tolist(),
            *seed.velocity_ecef_m_s.tolist(),
            seed.clock_s,
            seed.clock_drift_s_s,
        ]
        assert [_bits(v) for v in actual_vals] == [_bits(v) for v in oracle_vals]

        assert (
            seed.history_s_at(sidereon.j2000_seconds(2024, 1, 5, 18, 30, 18.0))
            == 21600.0
        )
        assert seed.history_s_at(sidereon.j2000_seconds(2024, 1, 5, 12, 0, 0.0)) == 0.0

    seed_from_sp3 = sidereon.post_event_broadcast_seed(nav, g03_sp3_event)
    seed_from_nav = sidereon.post_event_broadcast_seed(nav, g03_nav_event)
    assert seed_from_sp3 == seed_from_nav


def test_open_ended_event_flags_and_hold_out_residual():
    nav_path = (
        Path(CORE_FIXTURES) / "nav" / "BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx"
    )
    nav_lines = nav_path.read_text(encoding="ascii").splitlines(keepends=True)
    header_end = (
        next(i for i, line in enumerate(nav_lines) if "END OF HEADER" in line) + 1
    )
    body = nav_lines[header_end:]
    blocks = [body[i : i + 8] for i in range(0, len(body), 8)]

    def _day_hour(block: list[str]) -> tuple[int, int]:
        parts = block[0].split()
        return (int(parts[3]), int(parts[4]))

    # Truncate G03 before the 13:59:44 post-maneuver upload so the product ends
    # mid-outage.
    truncated_blocks = [
        block
        for block in blocks
        if not (block[0].startswith("G03") and _day_hour(block) >= (5, 13))
    ]
    nav_truncated = sidereon.parse_rinex_nav(
        "".join(nav_lines[:header_end] + [line for b in truncated_blocks for line in b])
    )
    trunc_report = sidereon.broadcast_events(nav_truncated)
    open_tl = trunc_report.timeline("G03")
    assert open_tl is not None
    assert len(open_tl.events) == 1
    open_ev = open_tl.events[0]
    assert open_ev.kind == sidereon.SatelliteEventKind.OUTAGE
    assert open_ev.end_j2000_s is None
    assert open_ev.size() is None
    assert open_tl.clean_history_after_s(0) is None
    # Open-ended event stops the arc list at its start (no trailing post-event arc).
    open_arcs = open_tl.event_free_arcs(sidereon.FitTarget.ORBIT)
    assert len(open_arcs) == 1
    assert open_arcs[0].end_j2000_s == open_ev.start_j2000_s

    # Compare against an ended event from the full file.
    full_nav = sidereon.parse_rinex_nav("".join(nav_lines))
    ended_ev = sidereon.broadcast_events(full_nav).timeline("G03").events[0]
    assert ended_ev.end_j2000_s is not None
    assert open_ev != ended_ev

    # Against the truncated nav, seeding fails with no_post_event_ephemeris.
    with pytest.raises(sidereon.SatelliteEventError) as no_eph:
        sidereon.post_event_broadcast_seed(nav_truncated, open_ev)
    assert no_eph.value.detail == {
        "kind": "no_post_event_ephemeris",
        "satellite": "G03",
    }

    # Against a nav holding only pre-outage healthy G03 records (no overlapping
    # broadcast event), seeding fails with event_not_ended because open_ev has no end.
    healthy_only_blocks = [
        block
        for block in blocks
        if not (block[0].startswith("G03") and _day_hour(block) >= (5, 7))
    ]
    nav_healthy_only = sidereon.parse_rinex_nav(
        "".join(
            nav_lines[:header_end] + [line for b in healthy_only_blocks for line in b]
        )
    )
    with pytest.raises(sidereon.SatelliteEventError) as not_ended:
        sidereon.post_event_broadcast_seed(nav_healthy_only, open_ev)
    assert not_ended.value.detail == {
        "kind": "event_not_ended",
        "satellite": "G03",
    }

    # SP3 maneuver flag 'M', clock-event flag 'E', and hold-out step residual.
    sp3_004_text = (
        Path(CORE_FIXTURES)
        / "sp3"
        / "IGS0OPSFIN_20240040000_01D_15M_ORB_G03_G04_G05.SP3"
    ).read_text(encoding="ascii")

    def _edit_g04(
        text: str,
        *,
        flag_col: int | None = None,
        flag: str = "",
        shift_km: float = 0.0,
    ) -> str:
        out = []
        minutes = 0
        for line in text.splitlines():
            if line.startswith("*  "):
                parts = line[3:].split()
                minutes = int(parts[3]) * 60 + int(parts[4])
            if line.startswith("PG04"):
                if flag_col is not None and minutes == 360:
                    padded = list(line.ljust(80))
                    padded[flag_col - 1] = flag
                    line = "".join(padded)
                if shift_km != 0.0 and minutes >= 720:
                    x = float(line[4:18])
                    line = f"{line[:4]}{x + shift_km:14.6f}{line[18:]}"
            out.append(line)
        return "\n".join(out) + "\n"

    sp3_flag_m = sidereon.load_sp3(
        _edit_g04(sp3_004_text, flag_col=79, flag="M").encode("ascii")
    )
    flag_m_ev = (
        sidereon.sp3_orbit_events(
            [sp3_flag_m], sidereon.Sp3OrbitEventOptions(gap_fit=None)
        )
        .timeline("G04")
        .events[0]
    )
    assert flag_m_ev.evidence[0].kind == "sp3_maneuver_flag"
    assert flag_m_ev.evidence[0].records == 1
    assert flag_m_ev.size() is None

    sp3_flag_e = sidereon.load_sp3(
        _edit_g04(sp3_004_text, flag_col=75, flag="E").encode("ascii")
    )
    flag_e_ev = sidereon.sp3_clock_events([sp3_flag_e]).timeline("G04").events[0]
    assert flag_e_ev.evidence[0].kind == "sp3_clock_event_flag"
    assert flag_e_ev.evidence[0].records == 1
    assert flag_e_ev.size() is None

    sp3_stepped = sidereon.load_sp3(
        _edit_g04(sp3_004_text, shift_km=0.005).encode("ascii")
    )
    step_ev = (
        sidereon.sp3_orbit_events(
            [sp3_stepped], sidereon.Sp3OrbitEventOptions(gap_fit=None)
        )
        .timeline("G04")
        .events[0]
    )
    assert step_ev.evidence[0].kind == "hold_out_residual"
    # The default follows the orbit: 0.2 m and the bound of the interpolation error.
    assert 0.2 < step_ev.evidence[0].tolerance_m < 1.0
    assert step_ev.evidence[0].residual_m > 1.0
    assert step_ev.size() is not None
    assert step_ev.size().kind == "position_m"


def test_satellite_event_errors():
    sp3_004 = _g03_sp3_products()[0]
    nav_path = (
        Path(CORE_FIXTURES) / "nav" / "BRDC00IGS_R_20240050000_01D_MN_G03_G04_G05.rnx"
    )
    nav = sidereon.parse_rinex_nav(nav_path.read_text(encoding="ascii"))

    with pytest.raises(sidereon.SatelliteEventError) as no_products:
        sidereon.sp3_orbit_events([])
    assert isinstance(no_products.value, sidereon.SolveError)
    assert no_products.value.detail == {"kind": "no_products"}

    with pytest.raises(sidereon.SatelliteEventError) as no_products_clk:
        sidereon.sp3_clock_events([])
    assert no_products_clk.value.detail == {"kind": "no_products"}

    with pytest.raises(sidereon.SatelliteEventError) as empty_series:
        sidereon.clock_series_jumps("G01", [])
    assert empty_series.value.detail == {"kind": "empty_series"}

    with pytest.raises(sidereon.SatelliteEventError) as bad_opt:
        sidereon.clock_series_jumps(
            "G01",
            [sidereon.ClockSample(0.0, 0.0)],
            sidereon.ClockJumpOptions(threshold_sigmas=0.0),
        )
    assert bad_opt.value.detail == {
        "kind": "invalid_option",
        "field": "threshold_sigmas",
        "reason": "not a positive finite number",
    }

    with pytest.raises(sidereon.SatelliteEventError) as bad_bcast_opt:
        sidereon.broadcast_events(
            nav, sidereon.BroadcastEventOptions(orbit_step_bound_m=-1.0)
        )
    assert bad_bcast_opt.value.detail == {
        "kind": "invalid_option",
        "field": "orbit_step_bound_m",
        "reason": "not a positive finite number",
    }

    with pytest.raises(sidereon.SatelliteEventError) as bad_sample_nan:
        sidereon.clock_series_jumps(
            "G01",
            [sidereon.ClockSample(0.0, 0.0), sidereon.ClockSample(float("nan"), 0.0)],
        )
    assert bad_sample_nan.value.detail == {
        "kind": "invalid_sample",
        "index": 1,
        "reason": "epoch or clock is not finite",
    }

    with pytest.raises(sidereon.SatelliteEventError) as bad_sample_dup:
        sidereon.clock_series_jumps(
            "G01",
            [sidereon.ClockSample(30.0, 0.0), sidereon.ClockSample(30.0, 1.0)],
        )
    assert bad_sample_dup.value.detail == {
        "kind": "invalid_sample",
        "index": 1,
        "reason": "repeats the epoch of another sample",
    }

    with pytest.raises(sidereon.SatelliteEventError) as bad_cont:
        sidereon.sp3_orbit_events(
            [sp3_004], sidereon.Sp3OrbitEventOptions(hold_out_tolerance_m=-1.0)
        )
    assert bad_cont.value.detail == {
        "kind": "continuity",
        "field": "residual_tolerance_m",
        "value": -1.0,
        "reason": "negative",
    }

    # Mixed time scales: clone day 004 SP3 header with UTC time system.
    sp3_004_text = (
        Path(CORE_FIXTURES)
        / "sp3"
        / "IGS0OPSFIN_20240040000_01D_15M_ORB_G03_G04_G05.SP3"
    ).read_text(encoding="ascii")
    sp3_utc = sidereon.load_sp3(
        sp3_004_text.replace(" GPS ", " UTC ", 1).encode("ascii")
    )
    with pytest.raises(sidereon.SatelliteEventError) as mixed_sp3:
        sidereon.sp3_orbit_events([sp3_004, sp3_utc])
    assert mixed_sp3.value.detail == {
        "kind": "mixed_time_scales",
        "first": sidereon.TimeScale.GPST,
        "other": sidereon.TimeScale.UTC,
    }

    rep_gpst = sidereon.sp3_orbit_events(
        [sp3_004],
        sidereon.Sp3OrbitEventOptions(orbit_residual_tolerance=None, gap_fit=None),
    )
    rep_utc = sidereon.sp3_orbit_events(
        [sp3_utc],
        sidereon.Sp3OrbitEventOptions(orbit_residual_tolerance=None, gap_fit=None),
    )
    with pytest.raises(sidereon.SatelliteEventError) as mixed_combine:
        rep_gpst.combine(rep_utc)
    assert mixed_combine.value.detail == {
        "kind": "mixed_time_scales",
        "first": sidereon.TimeScale.GPST,
        "other": sidereon.TimeScale.UTC,
    }

    g03_ev = sidereon.broadcast_events(nav).timeline("G03").events[0]
    with pytest.raises(sidereon.SatelliteEventError) as outside_eph:
        sidereon.post_event_broadcast_seed(nav, g03_ev, g03_ev.end_j2000_s + 50000.0)
    assert outside_eph.value.detail["kind"] == "seed_epoch_outside_ephemeris"
    assert outside_eph.value.detail["limit_s"] == 7201.0

    # Unsupported system (GLONASS event passed to post_event_broadcast_seed).
    r01_samples = [
        sidereon.ClockSample(
            7.5e8 + i * 30.0,
            1e-4 + 1e-11 * (i * 30.0) + (1e-6 if i >= 15 else 0.0),
        )
        for i in range(30)
    ]
    r01_ev = sidereon.clock_series_jumps("R01", r01_samples).events[0]
    with pytest.raises(sidereon.SatelliteEventError) as unsup:
        sidereon.post_event_broadcast_seed(nav, r01_ev)
    assert unsup.value.detail == {
        "kind": "unsupported_system",
        "system": sidereon.GnssSystem.GLONASS,
    }

    # Short clock series untested spans: TooFewSamples and ClockGap.
    short = [
        sidereon.ClockSample(t, 1e-9 * t) for t in (0.0, 30.0, 60.0, 90.0, 120.0, 900.0)
    ]
    short_tl = sidereon.clock_series_jumps("G01", short)
    assert short_tl.events == []
    assert [(s.start_j2000_s, s.end_j2000_s, s.reason) for s in short_tl.untested] == [
        (0.0, 900.0, sidereon.UntestedReason.TOO_FEW_SAMPLES),
        (120.0, 900.0, sidereon.UntestedReason.CLOCK_GAP),
    ]

    # Numeric overflow in clock_series_jumps.
    overflow_samples = [
        sidereon.ClockSample(float(i), 1.0e308 if i >= 15 else -1.0e308)
        for i in range(30)
    ]
    with pytest.raises(sidereon.SatelliteEventError) as overflow_err:
        sidereon.clock_series_jumps("G01", overflow_samples)
    assert overflow_err.value.detail == {
        "kind": "numeric_overflow",
        "satellite": "G01",
        "quantity": "clock_step_s",
    }


def test_gap_fit_orbit_fit_options_and_geometry_thresholds():
    fx = _fx()
    sp3_004, sp3_005, sp3_006 = _g03_sp3_products()

    thresholds = sidereon.GeometryQualityThresholds(cond_cutoff=10.0, gdop_cutoff=0.5)
    custom_fit = sidereon.OrbitFitOptions(
        force_model=sidereon.ForceModelKind.two_body(),
        integrator=sidereon.Integrator.DP54,
        abs_tol=1.0e-9,
        rel_tol=1.0e-12,
        initial_step_s=60.0,
        min_step_s=1.0e-6,
        max_step_s=3600.0,
        max_steps=1_000_000,
        min_ledger_samples=4,
        estimator=sidereon.OrbitFitEstimator.TRUST_REGION,
        linear_solve=sidereon.TrustRegionSolve.NALGEBRA_LU,
        method=sidereon.IntegrationMethod.DORMAND_PRINCE_54,
        dense_output=False,
        gtol=1.0e-10,
        ftol=1.0e-11,
        xtol=1.0e-9,
        max_nfev=40,
        geometry_thresholds=thresholds,
        propagation_context=sidereon.PropagationContext(),
    )
    custom_gap = sidereon.GapFitOptions(fit=custom_fit)
    assert custom_gap.fit.estimator == sidereon.OrbitFitEstimator.TRUST_REGION
    assert custom_gap.fit.linear_solve == sidereon.TrustRegionSolve.NALGEBRA_LU
    assert custom_gap.fit.min_ledger_samples == 4
    assert custom_gap.fit.method == sidereon.IntegrationMethod.DORMAND_PRINCE_54
    assert (
        custom_gap.fit.gtol,
        custom_gap.fit.ftol,
        custom_gap.fit.xtol,
        custom_gap.fit.max_nfev,
    ) == (1.0e-10, 1.0e-11, 1.0e-9, 40)
    assert custom_gap.fit.geometry_thresholds == thresholds

    custom_report = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"]),
            gap_fit=custom_gap,
        ),
    )
    _assert_timeline_bits(
        custom_report.timeline("G03"), fx["sp3_orbit_custom_gap_fit_g03"]
    )
    default_timeline = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"]),
        ),
    ).timeline("G03")
    default_rms = default_timeline.events[0].evidence[0].rms_3d_m
    assert custom_report.timeline("G03").events == []
    assert any(
        span.reason == sidereon.UntestedReason.FIT_FAILED
        for span in custom_report.timeline("G03").untested
    )

    two_body_report = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"]),
            gap_fit=sidereon.GapFitOptions(
                fit=sidereon.OrbitFitOptions(
                    force_model=sidereon.ForceModelKind.two_body(),
                )
            ),
        ),
    )
    two_body_rms = two_body_report.timeline("G03").events[0].evidence[0].rms_3d_m
    assert two_body_rms != default_rms

    # Valid tighter geometry thresholds are accepted; gap fit uses only fit_rms_3d_m.
    threshold_only_report = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"]),
            gap_fit=sidereon.GapFitOptions(
                fit=sidereon.OrbitFitOptions(geometry_thresholds=thresholds)
            ),
        ),
    )
    _assert_timeline_bits(threshold_only_report.timeline("G03"), fx["sp3_orbit"]["G03"])

    # Invalid geometry thresholds on gap_fit.fit are refused with SatelliteEventError.
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        bad_cond = sidereon.GapFitOptions(
            fit=sidereon.OrbitFitOptions(
                geometry_thresholds=sidereon.GeometryQualityThresholds(
                    cond_cutoff=bad, gdop_cutoff=10.0
                )
            )
        )
        with pytest.raises(sidereon.SatelliteEventError) as cond_err:
            sidereon.sp3_orbit_events(
                [sp3_004], sidereon.Sp3OrbitEventOptions(gap_fit=bad_cond)
            )
        assert cond_err.value.detail == {
            "kind": "invalid_option",
            "field": "gap_fit.fit.geometry_thresholds.cond_cutoff",
            "reason": "not a positive finite number",
        }

        bad_gdop = sidereon.GapFitOptions(
            fit=sidereon.OrbitFitOptions(
                geometry_thresholds=sidereon.GeometryQualityThresholds(
                    cond_cutoff=1.0e8, gdop_cutoff=bad
                )
            )
        )
        with pytest.raises(sidereon.SatelliteEventError) as gdop_err:
            sidereon.sp3_orbit_events(
                [sp3_004], sidereon.Sp3OrbitEventOptions(gap_fit=bad_gdop)
            )
        assert gdop_err.value.detail == {
            "kind": "invalid_option",
            "field": "gap_fit.fit.geometry_thresholds.gdop_cutoff",
            "reason": "not a positive finite number",
        }

    # An evaluation budget the arc exceeds leaves the gap untested.
    failed_fit = sidereon.sp3_orbit_events(
        [sp3_004, sp3_005, sp3_006],
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"]),
            gap_fit=sidereon.GapFitOptions(fit=sidereon.OrbitFitOptions(max_nfev=1)),
        ),
    )
    assert any(
        span.reason == sidereon.UntestedReason.FIT_FAILED
        for span in failed_fit.timeline("G03").untested
    )


def _frames_context(validity):
    provider = sidereon.Iers2010EarthOrientationProvider(
        [
            sidereon.Iers2010EopSample(mjd, 0.1, 0.2, -0.2, 0.001, 0.0, 0.0)
            for mjd in (60313, 60314)
        ]
    ).with_validity(validity)
    return sidereon.PropagationContext().with_body_fixed_frame_provider(provider)


_PERMISSIVE = sidereon.ValidityMode.PERMISSIVE
_STRICT = sidereon.ValidityMode.STRICT
_ESTIMATOR = sidereon.OrbitFitEstimator


def _propagation(message):
    return {
        "kind": "propagation",
        "source": {"kind": "invalid_input", "message": message},
    }


def _least_squares(field, reason):
    return {
        "kind": "least_squares",
        "source": {"kind": "invalid_input", "field": field, "reason": reason},
    }


@pytest.mark.parametrize(
    ("fit", "validity", "source"),
    [
        (
            lambda: {"min_ledger_samples": 0},
            _PERMISSIVE,
            {
                "kind": "invalid_option",
                "field": "min_ledger_samples",
                "reason": "not positive",
            },
        ),
        (
            lambda: {"propagation_context": _frames_context(_STRICT)},
            _PERMISSIVE,
            {
                "kind": "ut1_validity_mismatch",
                "fit": _PERMISSIVE,
                "provider": "propagation",
                "provider_mode": _STRICT,
            },
        ),
        (
            lambda: {"propagation_context": _frames_context(_PERMISSIVE)},
            _STRICT,
            {
                "kind": "ut1_validity_mismatch",
                "fit": _STRICT,
                "provider": "propagation",
                "provider_mode": _PERMISSIVE,
            },
        ),
        (
            lambda: {
                "space_weather_table": sidereon.load_space_weather(
                    Path(CORE_FIXTURES) / "space_weather" / "SW-All-20260702-trim.csv"
                )
            },
            _PERMISSIVE,
            _propagation("space weather source without drag"),
        ),
        (
            lambda: {
                "force_model": sidereon.ForceModelKind.composite(
                    sidereon.ForceModelComponents(solid_earth_tide=True)
                )
            },
            _PERMISSIVE,
            _propagation(
                "solid Earth tide geopotential forces require a body-fixed frame "
                "provider"
            ),
        ),
        (
            lambda: {
                "force_model": sidereon.ForceModelKind.two_body(float("nan")),
                "estimator": _ESTIMATOR.TRUST_REGION,
            },
            _PERMISSIVE,
            _propagation("mu must be finite"),
        ),
        (
            lambda: {"rel_tol": 0.0},
            _PERMISSIVE,
            _propagation("rel_tol not positive"),
        ),
        (
            lambda: {"max_steps": 0},
            _PERMISSIVE,
            {"kind": "propagation", "source": {"kind": "max_steps_exceeded"}},
        ),
        (
            lambda: {"gtol": float("nan")},
            _PERMISSIVE,
            _least_squares("gtol", "not finite"),
        ),
        (
            lambda: {"max_nfev": 0},
            _PERMISSIVE,
            _least_squares("max_nfev", "not positive"),
        ),
        (
            lambda: {"max_nfev": 1, "estimator": _ESTIMATOR.NORMALIZED_QR},
            _PERMISSIVE,
            {"kind": "did_not_converge", "iterations": 0},
        ),
    ],
    ids=[
        "ledger_samples",
        "strict_frames",
        "permissive_frames",
        "weather_without_drag",
        "tide_without_frames",
        "central_mass",
        "relative_tolerance",
        "no_steps",
        "gradient_tolerance",
        "no_evaluations",
        "one_evaluation",
    ],
)
def test_gap_fit_options_no_samples_can_be_fitted_with_raise(fit, validity, source):
    products = _g03_sp3_products()
    gap_fit = sidereon.GapFitOptions(
        fit=sidereon.OrbitFitOptions(**fit()), validity=validity
    )
    # The three days have the gap of G03; the first day alone has none.
    for series in (products, products[:1]):
        with pytest.raises(sidereon.SatelliteEventError) as refused:
            sidereon.sp3_orbit_events(
                series, sidereon.Sp3OrbitEventOptions(gap_fit=gap_fit)
            )
        assert refused.value.detail == {"kind": "gap_fit_options", "source": source}
        assert str(refused.value).startswith("orbit fit across gaps refused: ")


_MODELS_WITH_FRAMES = {
    "earth_phase_b": lambda: sidereon.ForceModelKind.earth_phase_b(4, 4),
    "tide": lambda: sidereon.ForceModelKind.composite(
        sidereon.ForceModelComponents(
            two_body_mu_km3_s2=398600.4418, zonal_max_degree=6, solid_earth_tide=True
        )
    ),
    "harmonics": lambda: sidereon.ForceModelKind.composite(
        sidereon.ForceModelComponents(
            two_body_mu_km3_s2=398600.4418,
            spherical_harmonic_max_degree=4,
            spherical_harmonic_max_order=4,
        )
    ),
}


def _provider_over_the_series():
    """A provider as the constructor builds it, with the UT1 table of the library."""
    return sidereon.PolarMotionSeriesEarthOrientationProvider(
        [
            sidereon.PolarMotionSample.from_radians(epoch_s, 1.0e-6, 2.0e-6)
            for epoch_s in (757_000_000.0, 758_500_000.0)
        ]
    )


def _fit_options(model, provider=None):
    context = sidereon.PropagationContext()
    if provider is not None:
        context = context.with_polar_motion_provider(provider)
    return sidereon.OrbitFitOptions(
        force_model=_MODELS_WITH_FRAMES[model](), propagation_context=context
    )


@pytest.mark.parametrize("model", _MODELS_WITH_FRAMES)
def test_default_gap_fit_needs_the_callers_frames(model):
    # No provider is supplied for the caller, so there is no UT1 mode to differ.
    gap_fit = sidereon.GapFitOptions(fit=_fit_options(model))
    assert gap_fit.validity == _PERMISSIVE
    with pytest.raises(sidereon.SatelliteEventError) as refused:
        sidereon.sp3_orbit_events(
            _g03_sp3_products(), sidereon.Sp3OrbitEventOptions(gap_fit=gap_fit)
        )
    source = refused.value.detail["source"]
    assert source["kind"] == "propagation"
    assert "body-fixed frame provider" in source["source"]["message"]


def _g03_timeline(products, model, provider, **validity):
    gap_fit = sidereon.GapFitOptions(fit=_fit_options(model, provider), **validity)
    return sidereon.sp3_orbit_events(
        products,
        sidereon.Sp3OrbitEventOptions(
            satellites=sidereon.SatelliteSelection.satellites(["G03"]), gap_fit=gap_fit
        ),
    ).timeline("G03")


@pytest.mark.parametrize("model", _MODELS_WITH_FRAMES)
def test_default_gap_fit_follows_the_mode_of_the_callers_frames(model):
    # The options are checked with or without a gap; one day has none to fit.
    products = _g03_sp3_products()[:1]
    provider = _provider_over_the_series()

    with pytest.raises(sidereon.SatelliteEventError) as refused:
        _g03_timeline(products, model, provider)
    assert refused.value.detail["source"] == {
        "kind": "ut1_validity_mismatch",
        "fit": _PERMISSIVE,
        "provider": "propagation",
        "provider_mode": _STRICT,
    }

    _g03_timeline(products, model, provider.with_validity(_PERMISSIVE))
    _g03_timeline(products, model, provider, validity=_STRICT)


def test_default_gap_fit_with_permissive_frames_tests_the_gap():
    timeline = _g03_timeline(
        _g03_sp3_products(),
        "earth_phase_b",
        _provider_over_the_series().with_validity(_PERMISSIVE),
    )
    assert timeline.untested
    assert all(
        span.reason == sidereon.UntestedReason.RUN_END for span in timeline.untested
    )
    assert [event.kind for event in timeline.events] == [
        sidereon.SatelliteEventKind.MANEUVER
    ]


@pytest.mark.parametrize("mode", [_STRICT, _PERMISSIVE], ids=["strict", "permissive"])
def test_ecef_fit_built_in_orientation_follows_the_mode(mode):
    # `orientation_provider` is omitted: the built-in one takes the mode, and
    # the caller's provider in the propagation context has it too.
    context = sidereon.PropagationContext().with_polar_motion_provider(
        _provider_over_the_series().with_validity(mode)
    )
    report, degraded = sidereon.fit_sp3_ecef_precise_orbit_with_validity(
        _g03_sp3_products()[0],
        "G03",
        sidereon.OrbitFitOptions(propagation_context=context),
        mode=mode,
    )
    assert degraded is None
    assert [fit.satellite for fit in report.fits] == ["G03"]
