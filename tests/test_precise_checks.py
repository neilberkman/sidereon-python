"""Checks of precise products: a reference series, loose samples and stored records."""

import pathlib

import numpy as np
import pytest
import sidereon as s
from test_solve_limits import nav, sp3


def sample_times(product, satellite, count=6):
    samples = [
        x for x in product.precise_ephemeris_samples() if x.satellite == satellite
    ]
    return [x.epoch_j2000_seconds for x in samples[20 : 20 + count]]


def references(product, satellite, offset=(0.0, 0.0, 0.0), clock_offset_s=0.0):
    table = s.PreciseEphemerisInterpolant.from_sp3(product)
    out = []
    for time in sample_times(product, satellite):
        state = table.position_at_j2000_seconds(satellite, time + 100.0)
        position = np.asarray(state.position_m) + offset
        out.append(
            s.ReferenceState(time + 100.0, position, state.clock_s + clock_offset_s)
        )
    return out


def test_a_source_agrees_with_its_own_states():
    product = sp3()
    result = s.compare_position_series(product, "G01", references(product, "G01"))
    assert len(result.per_epoch) == 6
    assert result.max_position_norm_m == result.rms_position_norm_m == 0.0
    assert result.max_abs_clock_diff_s == 0.0


def test_the_differences_are_source_minus_reference():
    product = sp3()
    shifted = references(product, "G01", offset=(-3.0, -4.0, 0.0), clock_offset_s=1e-6)
    result = s.compare_position_series(product, "G01", shifted)
    first = result.per_epoch[0]
    np.testing.assert_allclose(first.position_diff_m, [3.0, 4.0, 0.0], atol=1e-7)
    assert first.position_norm_m == pytest.approx(5.0, abs=1e-7)
    assert first.clock_diff_s == pytest.approx(-1e-6, abs=1e-18)
    assert first.reference_position_m == shifted[0].position_ecef_m
    assert result.max_position_norm_m == pytest.approx(5.0, abs=1e-7)
    assert result.rms_position_norm_m == pytest.approx(5.0, abs=1e-7)
    assert result.max_abs_clock_diff_s == pytest.approx(1e-6, abs=1e-18)


def test_every_source_is_compared():
    product = sp3()
    reference = references(product, "G01")
    expected = s.compare_position_series(product, "G01", reference)
    for source in (
        s.PreciseEphemerisInterpolant.from_sp3(product),
        s.PreciseEphemerisSamples.from_samples(product.precise_ephemeris_samples()),
    ):
        result = s.compare_position_series(source, "G01", reference)
        assert result.max_position_norm_m == expected.max_position_norm_m
    broadcast = s.compare_position_series(nav(), "G05", references(product, "G05"))
    assert 0.0 < broadcast.max_position_norm_m < 10.0


def test_a_reference_without_a_clock_has_no_clock_difference():
    product = sp3()
    known = references(product, "G01")[0]
    alone = s.ReferenceState(known.query_j2000_s, known.position_ecef_m)
    result = s.compare_position_series(product, "G01", [alone])
    assert result.max_abs_clock_diff_s is None
    assert result.per_epoch[0].interpolated_clock_s == known.clock_s
    assert result.per_epoch[0].reference_clock_s is None


def test_a_comparison_without_values_is_refused():
    product = sp3()
    with pytest.raises(ValueError, match="reference must not be empty"):
        s.compare_position_series(product, "G01", [])
    with pytest.raises(ValueError, match="position_ecef_m"):
        s.ReferenceState(0.0, [0.0, float("nan"), 0.0])
    with pytest.raises(s.SolveError):
        s.compare_position_series(product, "G01", [s.ReferenceState(0.0, [0.0] * 3)])
    with pytest.raises(TypeError, match="source must be"):
        s.compare_position_series("x", "G01", references(product, "G01"))


def test_an_epoch_past_the_records_is_compared_where_the_source_extrapolates():
    product = sp3()
    last = references(product, "G01")[0]
    late = s.ReferenceState(
        float(product.epochs_j2000_seconds[-1]) + 60.0, last.position_ecef_m
    )
    with pytest.raises(s.SolveError):
        s.compare_position_series(product, "G01", [late])
    result = s.compare_position_series(product.with_extrapolate(True), "G01", [late])
    assert len(result.per_epoch) == 1


def test_loose_samples_are_checked_as_those_of_a_product():
    product = sp3()
    samples = product.precise_ephemeris_samples()
    assert s.check_sample_continuity(samples) == product.check_continuity()
    stated = {"max_speed_m_s": 1.0, "residual_tolerance_m": None}
    stated["orbit_residual_tolerance"] = None
    report = s.check_sample_continuity(samples, **stated)
    assert report == product.check_continuity(**stated)
    assert report["defects"]


def test_a_check_without_samples_is_refused():
    with pytest.raises(ValueError, match="samples must not be empty"):
        s.check_sample_continuity([])
    gps = s.PreciseEphemerisSample("G01", 0.0, [2.6e7, 0.0, 0.0])
    utc = s.PreciseEphemerisSample(
        "G01", 900.0, [2.6e7, 0.0, 0.0], time_scale=s.TimeScale.UTC
    )
    with pytest.raises(ValueError, match="one time scale"):
        s.check_sample_continuity([gps, utc])


def test_an_artifact_gives_the_epochs_and_records_of_its_product(
    tmp_path: pathlib.Path,
):
    product = sp3()
    data = product.precise_interpolant_artifact_bytes()
    copied = s.PreciseInterpolantArtifact.from_bytes(data)
    assert copied.is_memory_mapped is False
    path = tmp_path / "product.spi"
    path.write_bytes(data)
    mapped = s.PreciseInterpolantArtifact.from_path_attested(path, copied.checksum64)
    assert mapped.is_memory_mapped is True

    epochs = mapped.product_epochs()
    assert epochs == product.epoch_instants
    satellite = product.satellites[0]
    records = mapped.product_records(satellite)
    samples = [
        x for x in product.precise_ephemeris_samples() if x.satellite == satellite
    ]
    assert [epochs[r.epoch_index] for r in records if r.position_ecef_m] == [
        x.epoch for x in samples
    ]
    assert [r.position_ecef_m for r in records if r.position_ecef_m] == [
        x.position_ecef_m.tolist() for x in samples
    ]
    assert records == copied.product_records(satellite)
    with pytest.raises(ValueError, match="no records"):
        mapped.product_records("G99" if "G99" in product.satellites else "S20")


def test_receiver_clock_offsets_make_a_phase_series():
    observations = s.parse_rinex_obs(OBS_WITH_CLOCK)
    phases = s.receiver_clock_phase_deviations(observations)
    assert phases == [1.5e-6, None, -2.5e-6]
    assert s.AllanSeries.phase_seconds_with_gaps(phases).missing_sample_count == 1


def _line(content, label):
    return f"{content:<60}{label}\n"


OBS_WITH_CLOCK = (
    _line("     3.04           OBSERVATION DATA    G", "RINEX VERSION / TYPE")
    + _line("test", "MARKER NAME")
    + _line("G    1 C1C", "SYS / # / OBS TYPES")
    + _line("  2022     6     8    10     0    0.0000000     GPS", "TIME OF FIRST OBS")
    + _line("", "END OF HEADER")
    + f"{'> 2022 06 08 10 00  0.0000000  0  1':<41}{0.0000015:15.12f}\n"
    + "G02  20000000.000\n"
    + "> 2022 06 08 10 00 30.0000000  0  1\n"
    + "G02  20000001.000\n"
    + f"{'> 2022 06 08 10 01  0.0000000  0  1':<41}{-0.0000025:15.12f}\n"
    + "G02  20000002.000\n"
)
