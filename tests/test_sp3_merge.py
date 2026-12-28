import os

import numpy as np
import pytest
import sidereon
from _helpers import CORE_FIXTURES


def _sp3_path(name):
    return os.path.join(CORE_FIXTURES, "sp3", name)


def _load_sp3(name):
    return sidereon.load_sp3(_sp3_path(name))


def _mini_sp3(label, records):
    sats = "".join(sat for sat, _, _ in records)
    sats += "  0" * (17 - len(records))
    lines = [
        f"#cP2020  6 25  0  0  0.00000000       1 ORBIT {label} FIT  TST",
        "## 2111 432000.00000000   900.00000000 59025 0.0000000000000",
        f"+   {len(records):2}   {sats}",
        "++         0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0",
        "%c G  cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        "%i    0    0    0    0      0      0      0      0         0",
        "%i    0    0    0    0      0      0      0      0         0",
        "/* TEST SP3-c FIXTURE",
        "*  2020  6 25  0  0  0.00000000",
    ]
    for sat, position_km, clock_us in records:
        x, y, z = position_km
        lines.append(f"P{sat}{x:14.6f}{y:14.6f}{z:14.6f}{clock_us:14.6f}")
    lines.append("EOF")
    return sidereon.load_sp3(("\n".join(lines) + "\n").encode("ascii"))


def _part_of_the_day(epochs=None, satellites=None):
    """The made-up day up to a number of epochs, with the records of some satellites."""
    lines, count = [], 0
    with open(_sp3_path("made_up_day_20201770000_01D_05M.sp3"), encoding="ascii") as fh:
        for line in fh:
            count += line.startswith("*")
            if epochs is not None and count > epochs and line[0] in "*PV":
                continue
            if (
                satellites is not None
                and line[0] == "P"
                and line[1:4] not in satellites
            ):
                continue
            lines.append(line)
    return sidereon.load_sp3("".join(lines).encode("ascii"))


def test_merge_sp3_spans_union_coverage_and_interpolates():
    full = _part_of_the_day(epochs=120)
    trim = _part_of_the_day(satellites=("C08", "C14"))
    options = sidereon.Sp3MergeOptions(
        position_tolerance_m=1.0e-6,
        clock_min_common=1,
        systems=["C"],
    )

    product, report = sidereon.merge_sp3([full, trim], options)

    full_axis = full.epochs_j2000_seconds
    trim_axis = trim.epochs_j2000_seconds
    product_axis = product.epochs_j2000_seconds
    assert product_axis[0] == min(full_axis[0], trim_axis[0])
    assert product_axis[-1] == max(full_axis[-1], trim_axis[-1])
    assert {"C08", "C14"}.issubset(product.satellites)
    assert all(sat.startswith("C") for sat in product.satellites)
    assert report.quarantined_count == 0
    assert report.position_outlier_count == 0
    assert report.single_source_count > 0

    query = np.asarray([(product_axis[-3] + product_axis[-2]) / 2.0], dtype=np.float64)
    expected = trim.interpolate("C14", query)
    actual = product.interpolate("C14", query)
    np.testing.assert_array_equal(actual.position_m, expected.position_m)
    assert np.isfinite(expected.clock_s[0])
    for index in (product.epoch_count - 3, product.epoch_count - 2):
        assert product.state("C14", index).clock_s is None
    assert np.isnan(actual.clock_s[0])


def test_merge_sp3_degenerate_single_source_reports_single_source_cells():
    sp3 = _load_sp3("degenerate_coincident_5sat.sp3")
    options = sidereon.Sp3MergeOptions(min_agree=1, clock_min_common=1)

    merged, report = sidereon.merge_sp3([sp3], options)

    assert merged.epoch_count == sp3.epoch_count
    assert merged.satellites == sp3.satellites
    assert report.single_source_count == sp3.epoch_count * len(sp3.satellites)
    assert report.quarantined_count == 0
    first_flag = report.single_source[0]
    assert first_flag.satellite in sp3.satellites
    assert first_flag.sources == [0]
    assert np.isfinite(first_flag.epoch_j2000_seconds)

    axis = sp3.epochs_j2000_seconds
    query = np.asarray([(axis[0] + axis[1]) / 2.0], dtype=np.float64)
    expected = sp3.interpolate("G01", query)
    actual = merged.interpolate("G01", query)
    np.testing.assert_allclose(
        actual.position_m, expected.position_m, rtol=0.0, atol=1.0e-9
    )
    np.testing.assert_allclose(actual.clock_s, expected.clock_s, rtol=0.0, atol=1.0e-15)


def test_merge_sp3_rejects_empty_sources_and_mismatched_frames():
    with pytest.raises(ValueError, match="at least one"):
        sidereon.merge_sp3([])

    one = _mini_sp3("IGS14", [("G01", [15000.0, -20000.0, 5000.0], 100.0)])
    other = _mini_sp3("ITRF2", [("G01", [15000.0, -20000.0, 5000.0], 100.0)])
    with pytest.raises(ValueError, match="mismatched coordinate systems"):
        sidereon.merge_sp3([one, other])


def test_merge_sp3_asserted_frame_equivalence_reports_no_math():
    a = _mini_sp3("IGS14", [("G01", [15000.0, -20000.0, 5000.0], 100.0)])
    b = _mini_sp3("ITRF2", [("G02", [16000.0, -21000.0, 6000.0], 200.0)])
    options = sidereon.Sp3MergeOptions(
        asserted_frame_label_sets=[["IGS14", "ITRF2"]],
    )

    merged, report = sidereon.merge_sp3([a, b], options)

    assert {"G01", "G02"} == set(merged.satellites)
    assert report.frame_reconciliation_count == 1
    reconciliation = report.frame_reconciliations[0]
    assert reconciliation.method == "asserted_equivalence"
    assert reconciliation.source_index == 1
    assert reconciliation.source_label == "ITRF2"
    assert reconciliation.target_label == "IGS14"
    assert reconciliation.asserted_label_set == ["IGS14", "ITRF2"]
    assert reconciliation.parameters is None
    assert reconciliation.rates is None
    assert reconciliation.records_affected == 1


def test_merge_sp3_helmert_frame_reconciliation_reports_table_values():
    a = _mini_sp3("IGS14", [("G01", [14000.0, -19000.0, 4000.0], 100.0)])
    b = _mini_sp3("IGS20", [("G02", [15000.0, -20000.0, 5000.0], 200.0)])
    options = sidereon.Sp3MergeOptions(min_agree=1, helmert=True)

    merged, report = sidereon.merge_sp3([a, b], options)

    got = merged.state("G02", 0).position_m
    expected_columns = np.array(
        [14999.999992 * 1000.0, -19999.999993 * 1000.0, 5000.0 * 1000.0],
        dtype=np.float64,
    )
    analytic = np.array(
        [14_999_999.992_3, -19_999_999.993_048_087, 5_000_000.000_396_175],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(got, expected_columns)
    np.testing.assert_allclose(got, analytic, rtol=0.0, atol=0.0005)
    reconciliation = report.frame_reconciliations[0]
    assert reconciliation.method == "helmert"
    assert reconciliation.source_frame == "ITRF2020"
    assert reconciliation.target_frame == "ITRF2014"
    assert reconciliation.catalog_source_frame == "ITRF2020"
    assert reconciliation.catalog_target_frame == "ITRF2014"
    assert reconciliation.catalog_inverse is False
    assert reconciliation.parameters == ([-1.4, -0.9, 1.4], -0.42, [0.0, 0.0, 0.0])
    assert reconciliation.rates == ([0.0, -0.1, 0.2], 0.0, [0.0, 0.0, 0.0])
    assert "ITRF2020 to past ITRFs" in reconciliation.provenance
    assert reconciliation.records_affected == 1


def test_merge_sp3_helmert_inverse_reports_catalog_direction():
    a = _mini_sp3("IGS20", [("G01", [14000.0, -19000.0, 4000.0], 100.0)])
    b = _mini_sp3("IGS14", [("G02", [15000.0, -20000.0, 5000.0], 200.0)])
    options = sidereon.Sp3MergeOptions(min_agree=1, helmert=True)

    _merged, report = sidereon.merge_sp3([a, b], options)

    reconciliation = report.frame_reconciliations[0]
    assert reconciliation.method == "helmert"
    assert reconciliation.source_frame == "ITRF2014"
    assert reconciliation.target_frame == "ITRF2020"
    assert reconciliation.catalog_source_frame == "ITRF2020"
    assert reconciliation.catalog_target_frame == "ITRF2014"
    assert reconciliation.catalog_inverse is True
    assert reconciliation.parameters == ([-1.4, -0.9, 1.4], -0.42, [0.0, 0.0, 0.0])


def test_merge_sp3_helmert_identity_reconciliation_is_bit_equal():
    a = _mini_sp3("IGS20", [("G01", [14000.0, -19000.0, 4000.0], 100.0)])
    b = _mini_sp3("IGc20", [("G02", [15000.125, -20000.5, 5000.25], 200.0)])
    original = b.state("G02", 0).position_m.copy()
    options = sidereon.Sp3MergeOptions(min_agree=1, helmert=True)

    merged, report = sidereon.merge_sp3([a, b], options)

    np.testing.assert_array_equal(merged.state("G02", 0).position_m, original)
    reconciliation = report.frame_reconciliations[0]
    assert reconciliation.identity is True
    assert reconciliation.parameters is None


def test_sp3_merge_options_accept_string_selectors_and_validate_systems():
    guard = sidereon.Sp3OutlierRejectOptions(0.5, 5.0e-9)
    options = sidereon.Sp3MergeOptions(
        combine="precedence",
        precedence_scope="satellite_arc",
        outlier_reject=guard,
        systems=["GPS", "C"],
    )
    assert options.combine == sidereon.Sp3MergeCombine.PRECEDENCE
    assert options.precedence_scope == sidereon.Sp3MergePrecedenceScope.SATELLITE_ARC
    assert options.outlier_reject.position_tolerance_m == 0.5
    assert options.systems == ["G", "C"]
    assert options.asserted_frame_label_sets == []
    assert options.helmert is False

    with pytest.raises(ValueError, match="unknown GNSS system"):
        sidereon.Sp3MergeOptions(systems=["X"])

    with pytest.raises(ValueError, match="at least two labels"):
        sidereon.Sp3MergeOptions(asserted_frame_label_sets=[["IGS14"]])


def test_precedence_outlier_guard_rejects_corrupt_preferred_cell():
    preferred = _mini_sp3("IGS14", [("G01", [16000.0, -20000.0, 5000.0], 1000.0)])
    agreeing_a = _mini_sp3("IGS14", [("G01", [15000.0, -20000.0, 5000.0], 100.0)])
    agreeing_b = _mini_sp3("IGS14", [("G01", [15000.0001, -20000.0, 5000.0], 100.0)])
    options = sidereon.Sp3MergeOptions(
        combine="precedence",
        outlier_reject=sidereon.Sp3OutlierRejectOptions(0.5, 5.0e-9),
    )

    merged, report = sidereon.merge_sp3([preferred, agreeing_a, agreeing_b], options)

    np.testing.assert_allclose(
        merged.state("G01", 0).position_m,
        agreeing_a.state("G01", 0).position_m,
        rtol=0.0,
        atol=0.0,
    )
    assert report.position_outliers[0].sources == [0]
    assert report.clock_outlier_count == 0


def test_sp3_prediction_summary_is_exposed():
    sp3 = _load_sp3("degenerate_coincident_5sat.sp3")
    summary = sp3.prediction_summary()

    assert len(summary.epochs) == sp3.epoch_count
    assert all(epoch.observed for epoch in summary.epochs)
    assert summary.observed_through_j2000_seconds == sp3.epochs_j2000_seconds[-1]


def test_merge_sp3_retains_a_clock_beside_a_missing_orbit():
    a = _mini_sp3("IGS14", [("G01", [15000.0, -20000.0, 5000.0], 100.0)])
    b = _mini_sp3(
        "IGS14",
        [
            ("G01", [15000.0002, -20000.0, 5000.0], 100.0),
            ("G02", [0.0, 0.0, 0.0], 250.0),
        ],
    )
    assert b.clock_record("G02", 0).clock_us == 250.0

    merged, report = sidereon.merge_sp3(
        [a, b], sidereon.Sp3MergeOptions(clock_min_common=1)
    )

    assert merged.state("G01", 0).clock_s == pytest.approx(100.0e-6, abs=1.0e-12)
    with pytest.raises(KeyError):
        merged.state("G02", 0)
    record = merged.clock_record("G02", 0)
    assert record.clock_us == 250.0
    assert record.clock_s == pytest.approx(250.0e-6, abs=1.0e-12)
    assert record.velocity_m_s is None
    assert record.clock_rate_s_s is None
    assert merged.clock_records_at(0) == {"G02": record}

    assert [
        flag.sources for flag in report.single_source if flag.satellite == "G02"
    ] == [[1]]
    metric = next(m for m in report.agreement if m.satellite == "G02")
    assert metric.position_members == 0
    assert metric.position_rms_m is None
    assert metric.position_max_m is None
    assert metric.clock_members == 1
    assert metric.clock_rms_s == 0.0
    assert metric.clock_max_s == 0.0


def test_merge_sp3_reports_no_position_spread_where_no_orbit_was_combined():
    source = _mini_sp3(
        "IGS14",
        [
            ("G01", [15000.0, -20000.0, 5000.0], 100.0),
            ("G02", [0.0, 0.0, 0.0], 250.0),
        ],
    )

    merged, report = sidereon.merge_sp3(
        [source], sidereon.Sp3MergeOptions(clock_min_common=1)
    )

    orbit = next(m for m in report.agreement if m.satellite == "G01")
    assert orbit.position_members == 1
    assert orbit.position_rms_m == 0.0
    assert orbit.position_max_m == 0.0
    clock_only = next(m for m in report.agreement if m.satellite == "G02")
    assert clock_only.position_rms_m is None
    assert clock_only.position_max_m is None

    # No multi-source orbit anywhere: no pooled spread, and the largest cell
    # spread is the single-source orbit's zero.
    assert report.position_agreement_rms_m is None
    assert report.position_agreement_max_m == 0.0

    (epoch,) = report.agreement_epochs
    assert epoch.satellites == 0
    assert epoch.position_rms_m is None
    assert epoch.position_max_m is None
    assert epoch.clock_rms_s is None
    assert epoch.clock_max_s is None
    assert report.per_epoch_agreement == [
        (epoch.epoch_j2000_seconds, 0, None, None, None, None)
    ]

    again = sidereon.load_sp3(merged.to_sp3_string().encode("ascii"))
    assert again.clock_record("G02", 0) == merged.clock_record("G02", 0)
    with pytest.raises(KeyError):
        again.state("G02", 0)


def test_opt_in_rounding_writer_preserves_grid_in_mean_merge_and_reports_zero_delta():
    a = _mini_sp3("IGS14", [("G01", [15000.0, -20000.0, 5000.0], 100.0)])
    b = _mini_sp3("IGS14", [("G01", [15000.000001, -20000.0, 5000.0], 100.0)])
    options = sidereon.Sp3MergeOptions(min_agree=1, clock_min_common=1)
    merged, _merge_report = sidereon.merge_sp3([a, b], options)

    strict_text = merged.to_sp3_string()
    text, report = merged.to_sp3_string_with_rounding()
    reread = sidereon.load_sp3(text.encode("ascii"))

    assert text == strict_text
    # The source columns are 15000.000000 and 15000.000001 km. Parsing scales
    # them to 15000000.0 and 15000000.001 m; their f64 mean converts back to
    # just above the 15000.0000005 km midpoint, so the canonical F14.6 column
    # is 15000.000001 km and parses back as 15000000.001 m.
    expected_x_m = 15000.000001 * 1000.0
    assert reread.state("G01", 0).position_m[0] == expected_x_m
    assert report.position_x_m == 0.0
    assert report.position_y_m == 0.0


def test_the_outlier_tolerances_are_stated_together():
    limits = sidereon.Sp3OutlierRejectOptions
    default = limits()
    assert (default.position_tolerance_m, default.clock_tolerance_s) == (0.5, 5.0e-9)
    for stated in ({"position_tolerance_m": 0.5}, {"clock_tolerance_s": 5.0e-9}):
        with pytest.raises(ValueError, match="tolerance"):
            limits(**stated)
