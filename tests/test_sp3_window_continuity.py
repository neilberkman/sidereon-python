from pathlib import Path

import pytest
import sidereon
from _helpers import CORE_FIXTURES, core_goldens, hex_to_f64

_FIXTURE = "COD0MGXFIN_20201770000_01D_05M_ORB.SP3"


def _daily_product():
    return sidereon.load_sp3(Path(CORE_FIXTURES) / "sp3" / _FIXTURE)


def _product_with_seam_jump(first_shifted_epoch: int = 145):
    """Translate G01 from one node onward, leaving one speed-bound defect."""
    lines = _daily_product().to_sp3_string().splitlines()
    epoch_index = -1
    shifted = 0
    for index, line in enumerate(lines):
        if line.startswith("* "):
            epoch_index += 1
        elif epoch_index >= first_shifted_epoch and line.startswith("PG01"):
            x_km = float(line[4:18]) + 3_000.0
            lines[index] = f"{line[:4]}{x_km:14.6f}{line[18:]}"
            shifted += 1
    assert shifted > 0
    product = sidereon.load_sp3(("\n".join(lines) + "\n").encode("ascii"))
    seam = float(product.epochs_j2000_seconds[first_shifted_epoch - 1])
    return product, seam


def _speed_only_verdict(product, start: float, stop: float) -> dict:
    return product.continuity_verdict(
        start,
        stop,
        orbit_class="meo_gnss",
        orbit_residual_tolerance=None,
    )


def test_stencil_extent_and_window_verdict_map_the_three_core_cases():
    product, seam = _product_with_seam_jump()
    axis = product.epochs_j2000_seconds

    before_s, after_s = product.stencil_extent()
    extent = core_goldens()["measurements"]["extent"]
    assert (before_s, after_s) == tuple(map(hex_to_f64, extent))

    inside_one_day = _speed_only_verdict(product, float(axis[24]), float(axis[72]))
    assert inside_one_day == {
        "decision": "accept",
        "accepted": True,
        "influencing_defects": [],
        "influencing_splices": [],
        "all_defects": inside_one_day["all_defects"],
        "all_splices": [],
        "influencing_untested": [],
        "untested_influencing": [],
        "report": product.check_continuity(
            orbit_class="meo_gnss", orbit_residual_tolerance=None
        ),
    }
    assert len(inside_one_day["all_defects"]) == 1
    defect = inside_one_day["all_defects"][0]
    assert defect["kind"] == "speed_bound"
    assert defect["satellite"] == "G01"
    assert defect["from_j2000_s"] == seam
    assert defect["to_j2000_s"] == seam + 300.0

    straddling = _speed_only_verdict(product, seam - 600.0, seam + 600.0)
    assert straddling["decision"] == "refuse"
    assert straddling["accepted"] is False
    assert straddling["influencing_defects"] == straddling["all_defects"]
    assert straddling["influencing_splices"] == []
    assert straddling["all_splices"] == []

    reaches_seam = _speed_only_verdict(product, seam - 7_200.0, seam - after_s)
    assert reaches_seam["decision"] == "refuse"
    assert len(reaches_seam["influencing_defects"]) == 1

    misses_seam = _speed_only_verdict(product, seam - 7_200.0, seam - after_s - 0.001)
    assert misses_seam["decision"] == "accept"
    assert misses_seam["influencing_defects"] == []
    assert len(misses_seam["all_defects"]) == 1


def test_window_validation_and_unrequested_merge_continuity_are_preserved():
    product = _daily_product()
    start = float(product.epochs_j2000_seconds[0])

    with pytest.raises(ValueError, match="endpoints must be finite"):
        product.continuity_verdict(float("nan"), start)
    with pytest.raises(ValueError, match="start must not follow its end"):
        product.continuity_verdict(start + 1.0, start)

    merged, report = sidereon.merge_sp3(
        [product], sidereon.Sp3MergeOptions(min_agree=1, clock_min_common=1)
    )
    assert report.continuity_verdict(merged, start, start + 300.0) is None


def test_the_residual_tolerance_follows_the_orbit():
    default = sidereon.Sp3OrbitResidualTolerance()
    assert (default.base_m, default.bound_factor, default.maximum_m) == (0.2, 1.0, 1.0)
    assert default.built_in_limits and default.systems == {} == default.satellites
    options = sidereon.Sp3ContinuityOptions()
    assert options.residual_tolerance_m is None
    assert options.orbit_residual_tolerance == default
    flat = sidereon.Sp3ContinuityOptions(residual_tolerance_m=1.0)
    assert flat.residual_tolerance_m == 1.0
    off = sidereon.Sp3ContinuityOptions(orbit_residual_tolerance=None)
    assert off.orbit_residual_tolerance is None
    gps = sidereon.Sp3OrbitLimits.built_in("G01")
    assert 2.6e7 < gps.min_semi_major_axis_m < 2.66e7
    assert sidereon.Sp3OrbitLimits.built_in("S20") is None
    for arguments in ((0.0, 0.01), (2.6e7, 1.0)):
        with pytest.raises(ValueError):
            sidereon.Sp3ContinuityOptions(
                orbit_residual_tolerance=sidereon.Sp3OrbitResidualTolerance(
                    systems={"G": sidereon.Sp3OrbitLimits(*arguments)}
                )
            )


@pytest.mark.parametrize(
    ("field", "names", "stated"),
    [("systems", ("G", "GPS"), "system G"), ("satellites", ("G01", "G1"), "G01")],
)
def test_orbit_limits_stated_twice_are_refused(field, names, stated):
    first = sidereon.Sp3OrbitLimits(2.6e7, 0.03)
    for second in (first, sidereon.Sp3OrbitLimits(2.5e7, 0.02)):
        for name in names:
            sidereon.Sp3OrbitResidualTolerance(**{field: {name: second}})
        with pytest.raises(ValueError, match=f"{stated} are stated twice"):
            sidereon.Sp3OrbitResidualTolerance(
                **{field: dict(zip(names, (first, second)))}
            )


def _shared(verdict):
    """The lists and dicts that stand at more than one place of a verdict."""
    seen, shared = set(), []

    def visit(value, path):
        if not isinstance(value, (dict, list)):
            return
        if id(value) in seen:
            shared.append(path)
        seen.add(id(value))
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            visit(item, f"{path}/{key}")

    visit(verdict, "")
    return shared


def test_samples_that_were_not_judged_are_named_and_not_attested():
    product = _daily_product()
    judged = product.check_continuity()
    assert judged["defects"] == []
    assert judged["residuals_checked"] > 0
    assert judged["residuals_skipped"] == len(judged["untested"])
    assert judged["attested"] is (judged["untested"] == [])

    unlimited = sidereon.Sp3OrbitResidualTolerance(built_in_limits=False)
    report = product.check_continuity(orbit_residual_tolerance=unlimited)
    assert report["attested"] is False
    assert report["residuals_checked"] == 0
    reasons = {sample["reason"] for sample in report["untested"]}
    assert "no_orbit_limits" in reasons

    own = sidereon.Sp3OrbitResidualTolerance(
        systems={
            "G": sidereon.Sp3OrbitLimits(2.6e7, 0.03),
        },
        satellites={"E01": sidereon.Sp3OrbitLimits(2.9e7, 0.01)},
        built_in_limits=False,
    )
    assert own.systems["G"] == sidereon.Sp3OrbitLimits(2.6e7, 0.03)
    assert list(own.satellites) == ["E01"]
    report = product.check_continuity(orbit_residual_tolerance=own)
    unlimited = {
        sample["satellite"]
        for sample in report["untested"]
        if sample["reason"] == "no_orbit_limits"
    }
    assert unlimited
    assert not any(name[0] == "G" or name == "E01" for name in unlimited)

    off = product.check_continuity(orbit_residual_tolerance=None)
    assert off["residuals_checked"] == 0 and off["untested"] == []


def test_a_merge_names_the_samples_it_did_not_judge():
    product = _daily_product()
    unlimited = sidereon.Sp3OrbitResidualTolerance(built_in_limits=False)
    options = sidereon.Sp3MergeOptions(
        min_agree=1,
        verify_continuity=sidereon.Sp3ContinuityOptions(
            orbit_residual_tolerance=unlimited
        ),
    )
    _, report = sidereon.merge_sp3([product, product], options)
    continuity = report.continuity
    assert not continuity.attested
    assert len(continuity.untested) == continuity.residuals_skipped > 0
    sample = continuity.untested[len(continuity.untested) // 2]
    assert sample.reason in {"no_orbit_limits", "outside_nodes", "no_prediction"}
    influencing = continuity.untested_influencing(
        sample.epoch_j2000_s, sample.epoch_j2000_s
    )
    assert sample in influencing
    assert continuity.untested_influencing(0.0, 1.0) == []


def _every_third_epoch_displaced(product):
    """The 300 s product as a 900 s one, every position moved by 0.2 m along X."""
    out, epoch = [], -1
    for line in product.to_sp3_string().splitlines():
        if line.startswith("* "):
            epoch += 1
        if epoch % 3 > 0 and epoch >= 0 and not line.startswith("EOF"):
            continue
        if line.startswith("## "):
            line = line.replace("  300.00000000", "  900.00000000", 1)
        if line.startswith("P"):
            line = f"{line[:4]}{float(line[4:18]) + 0.0002:14.6f}{line[18:]}"
        out.append(line)
    return sidereon.load_sp3(("\n".join(out) + "\n").encode("ascii"))


def test_a_verdict_holds_the_report_of_its_check():
    fine = _daily_product()
    coarse = _every_third_epoch_displaced(fine)
    found = []
    for tolerance in (
        sidereon.Sp3OrbitResidualTolerance(),
        sidereon.Sp3OrbitResidualTolerance(base_m=0.5),
    ):
        options = sidereon.Sp3MergeOptions(
            min_agree=1,
            combine=sidereon.Sp3MergeCombine.PRECEDENCE,
            systems=["G"],
            verify_continuity=sidereon.Sp3ContinuityOptions(
                orbit_residual_tolerance=tolerance
            ),
        )
        product, merge = sidereon.merge_sp3([coarse, fine], options)
        axis = product.epochs_j2000_seconds
        window = float(axis[0]), float(axis[-1])

        alone = product.check_continuity(orbit_residual_tolerance=tolerance)
        verdict = product.continuity_verdict(
            *window, orbit_residual_tolerance=tolerance
        )
        assert verdict["report"] == alone
        assert verdict["all_defects"] == alone["defects"]
        assert verdict["influencing_untested"] == verdict["untested_influencing"]
        assert _shared(verdict) == []

        checked = merge.continuity_verdict(product, *window)
        assert checked == merge.continuity.verdict(*window)
        assert checked["influencing_untested"] == checked["untested_influencing"]
        assert _shared(checked) == []
        report = checked["report"]
        assert {key: report[key] for key in alone} == alone
        assert report["splices"] == checked["all_splices"]
        assert len(report["violations"]) == len(merge.continuity.violations)
        assert len(report["splices"]) == len(merge.continuity.splices)
        found.append(len(alone["defects"]))
    assert found[0] > 0
    assert found[1] == 0
