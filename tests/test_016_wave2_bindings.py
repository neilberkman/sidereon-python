import calendar
import datetime as dt
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import sidereon
from _helpers import core_goldens, hex_to_f64


def _engine_dep_is_registry_versioned(manifest: str, name: str) -> bool:
    """Whether `name` is a registry dependency with a stated version.

    Accepts both `name = "X.Y.Z"` and `name = { version = "X.Y.Z", ... }`; the
    table form is required to enable a dependency feature. Rejects any path or
    git dependency, which is the invariant these tests exist to protect: the
    published wheel must build from the registry, not from a local checkout.
    """
    line = re.search(rf"^{re.escape(name)} = (.+)$", manifest, re.M)
    if line is None:
        return False
    value = line.group(1)
    if "path" in value or "git" in value:
        return False
    return (
        re.search(r'version = "=?\d+\.\d+\.\d+"', value) is not None
        or re.fullmatch(r'"=?\d+\.\d+\.\d+"', value.strip()) is not None
    )


def _assert_engine_manifest_sources_are_approved(manifest: str, repo: Path) -> None:
    candidate = re.search(
        r"^sidereon(?:-core)?\s*=\s*\{[^}\n]*\bgit\s*=",
        manifest,
        re.M,
    )
    if candidate is None:
        assert _engine_dep_is_registry_versioned(manifest, "sidereon")
        assert _engine_dep_is_registry_versioned(manifest, "sidereon-core")
        return

    import runpy

    import tomllib

    dependencies = tomllib.loads(manifest)["dependencies"]
    release_guard = runpy.run_path(str(repo / "scripts" / "check-release.py"))
    package_version = tomllib.loads((repo / "pyproject.toml").read_text())["project"][
        "version"
    ]
    revision = release_guard["candidate_fixture_revision"](
        dependencies, package_version
    )
    assert re.fullmatch(r"[0-9a-f]{40}", revision)


FIXTURES = Path(__file__).with_name("fixtures")
REPO = Path(__file__).resolve().parents[1]


def test_016_geodesic_inverse_matches_vendored_geodtest_row():
    row = [
        float(token)
        for token in (FIXTURES / "geodesic" / "geodtest_row.dat").read_text().split()
    ]

    distance_m, azi1_deg, azi2_deg = sidereon.geodesic_inverse(
        row[0], row[1], row[3], row[4]
    )
    assert distance_m == pytest.approx(row[6], abs=2.0e-9)
    assert azi1_deg == pytest.approx(row[2], abs=1.0e-12)
    assert azi2_deg == pytest.approx(row[5], abs=1.0e-12)

    lat2_deg, lon2_deg, direct_azi2_deg = sidereon.geodesic_direct(
        row[0], row[1], row[2], row[6]
    )
    assert lat2_deg == pytest.approx(row[3], abs=3.0e-14)
    assert lon2_deg == pytest.approx(row[4], abs=3.0e-14)
    assert direct_azi2_deg == pytest.approx(row[5], abs=1.0e-12)


def test_016_frame_catalog_transform_matches_core_bits():
    position = np.asarray([4_000_000.0, 1_000_000.0, 4_800_000.0], dtype=np.float64)
    velocity = np.asarray([0.012, -0.005, 0.002], dtype=np.float64)

    state = sidereon.frame_catalog_transform(
        position,
        sidereon.TerrestrialFrame.ITRF2020,
        "ITRF2014",
        2026.25,
        velocity_m_per_year=velocity,
    )

    assert state.position_m.tobytes() == bytes.fromhex(
        "16139bff7f844e416987bffe7f842e417ec51a00804f5241"
    )
    assert state.velocity_m_per_year is not None
    assert state.velocity_m_per_year.tobytes() == bytes.fromhex(
        "fa7e6abc7493883f88855ad3bce374bf2f6ea301bc05623f"
    )

    entry = sidereon.frame_catalog_entry("ITRF2020", "ITRF2014")
    assert entry is not None
    assert entry.reference_epoch_year == 2015.0
    params = entry.parameters_at(2026.25)
    assert (
        params.translation_mm.tobytes()
        == np.asarray([-1.4, -2.025, 3.65], dtype=np.float64).tobytes()
    )


def test_016_egm2008_crop_undulations_match_core_bits():
    window = sidereon.Egm2008RasterWindow(
        sidereon.Egm2008GridSpacing.TWO_POINT_FIVE_MINUTE,
        37.0,
        -123.0,
        25,
        25,
    )
    grid = sidereon.GeoidGrid.from_egm2008_raster_window(
        (FIXTURES / "geoid" / "egm2008_25_norcal_crop.bin").read_bytes(),
        window,
    )
    points = np.asarray(
        [
            [37.7749, -122.4194],
            [37.5, -122.75],
            [37.875, -122.125],
            [38.0, -122.0],
            [37.0, -123.0],
        ],
        dtype=np.float64,
    )

    got = grid.undulations_deg(points)
    expected = core_goldens()["geometry"]["geoid"]
    np.testing.assert_array_equal(
        got.view(np.uint64), np.array([int(bits, 16) for bits in expected], np.uint64)
    )
    assert grid.undulation_deg(*points[0]).hex() == hex_to_f64(expected[0]).hex()


def test_016_tdm_annex_round_trips_canonical_kvn():
    text = (FIXTURES / "tdm" / "annex_e_01.kvn").read_text()
    message = sidereon.parse_tdm_kvn(text)

    assert len(message.segments) == 1
    records = message.segments[0].data.records
    assert len(records) == 31
    assert records[0].keyword == "TRANSMIT_FREQ_2"
    assert records[0].value_text == "32023442781.733"
    assert records[0].unit.label == "Hz"

    encoded = message.to_kvn_string()
    reparsed = sidereon.parse_tdm_kvn(encoded)
    assert reparsed.to_kvn_string() == encoded


def test_016_ecef_sp3_precise_orbit_fit_variants_smoke():
    sp3 = sidereon.load_sp3(
        (FIXTURES / "sp3" / "IGS0OPSFIN_20261200945_02H30M_15M_ORB.SP3").read_bytes()
    )
    options = sidereon.OrbitFitOptions(
        force_model=sidereon.ForceModelKind.two_body(),
        min_ledger_samples=3,
        max_steps=200_000,
    )

    report = sidereon.fit_sp3_ecef_precise_orbit(sp3, "G01", options)
    fit = report.fits[0]
    stats = report.ledger.per_sat[0][1]
    assert report.fit_count == 1
    assert fit.satellite == "G01"
    orbit_fit = core_goldens()["precise_orbit_fit"]
    assert fit.fit_rms_3d_m.hex() == hex_to_f64(orbit_fit["fit_rms_3d_m"]).hex()
    assert stats.rms_3d_m.hex() == hex_to_f64(orbit_fit["ledger_rms_3d_m"]).hex()
    assert fit.covariance.kind == "estimated"
    assert stats.n == 11
    assert stats.low_sample_count is False

    selected = sidereon.fit_sp3_ecef_precise_orbits(sp3, ["G01", "G02"], options)
    assert selected.fit_count == 2
    assert [entry[0] for entry in selected.ledger.per_sat] == ["G01", "G02"]

    all_fits = sidereon.fit_all_sp3_ecef_precise_orbits(sp3, options)
    assert all_fits.fit_count == 31
    assert len(all_fits.ledger.per_sat) == 31
    assert all_fits.ledger.per_sat[0][0] == "G01"


def test_016_spherical_harmonic_force_selection_matches_explicit_composite():
    position = np.asarray([7078.0, -30.0, 820.0], dtype=np.float64)
    velocity = np.asarray([0.2, 7.35, 1.05], dtype=np.float64)
    times = np.asarray([0.0, 120.0, 240.0], dtype=np.float64)
    kwargs = dict(
        integrator=sidereon.Integrator.RK4,
        initial_step_s=30.0,
    )

    phase_b = sidereon.propagate_state(
        0.0,
        position,
        velocity,
        times,
        force_model=sidereon.ForceModelKind.earth_phase_b(2, 0),
        **kwargs,
    )
    components = sidereon.ForceModelComponents(
        two_body_mu_km3_s2=398600.4418,
        spherical_harmonic_max_degree=2,
        spherical_harmonic_max_order=0,
        third_body=True,
        relativity=True,
    )
    explicit = sidereon.propagate_state(
        0.0,
        position,
        velocity,
        times,
        force_model=sidereon.ForceModelKind.composite(components),
        **kwargs,
    )

    assert components.spherical_harmonic_max_degree == 2
    assert components.spherical_harmonic_max_order == 0
    assert phase_b.states.tobytes() == explicit.states.tobytes()


def test_016_sgp4_decay_latch_preserves_first_decay_epoch():
    line1 = "1 28872U 05037B   05333.02012661  .25992681  00000-0  24476-3 0  1534"
    line2 = "2 28872  96.4736 157.9986 0303955 244.0492 110.6523 16.46015938 10708"
    tle = sidereon.Tle(line1, line2)
    offset_us = int((Decimal("333.02012661") - Decimal(1)) * Decimal(86_400_000_000))
    epoch = dt.datetime(2005, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(
        microseconds=offset_us
    )

    def unix_us(value):
        return calendar.timegm(value.utctimetuple()) * 1_000_000 + value.microsecond

    good = np.asarray([unix_us(epoch + dt.timedelta(minutes=120))], dtype=np.int64)
    decay = np.asarray([unix_us(epoch + dt.timedelta(minutes=1440))], dtype=np.int64)
    later = np.asarray([unix_us(epoch + dt.timedelta(minutes=1450))], dtype=np.int64)

    latched_good = tle.propagate_with_decay_latch(good, sidereon.DecayLatch())
    raw_good = tle.propagate(good)
    assert latched_good.position_km.tobytes() == raw_good.position_km.tobytes()
    assert latched_good.velocity_km_s.tobytes() == raw_good.velocity_km_s.tobytes()
    assert np.isfinite(tle.propagate(later).position_km).all()

    assert latched_good.errors == [None]

    # One result per epoch: a failure keeps the states before and after it.
    latch = sidereon.DecayLatch()
    both = tle.propagate_with_decay_latch(np.concatenate([good, decay, good]), latch)
    assert (both.epoch_count, len(both)) == (3, 3)
    assert latch.first_failing_minutes_since_epoch == 1440.0
    assert both.errors[0] is None and both.errors[2] is None
    assert "first failed" in both.errors[1]
    for states, raw in (
        (both.position_km, raw_good.position_km),
        (both.velocity_km_s, raw_good.velocity_km_s),
    ):
        assert states[0].tobytes() == states[2].tobytes() == raw[0].tobytes()
        assert np.isnan(states[1]).all()
    # A later call takes the latch over.
    after = tle.propagate_with_decay_latch(later, latch)
    assert "MinutesSinceEpoch(1440.0)" in after.errors[0]
    latch.clear()
    assert latch.first_failing_minutes_since_epoch is None


def test_016_troposphere_low_elevation_error_and_oblate_eclipse_bits():
    with pytest.raises(ValueError, match="below mapping validity"):
        sidereon.tropo_mapping_factors(np.deg2rad(1.0), 0.5, 100.0, 0)

    satellite = np.asarray([[-7000.0, 0.0, 6370.0]], dtype=np.float64)
    sun = np.asarray([[149597870.7, 0.0, 0.0]], dtype=np.float64)
    default = sidereon.shadow_fraction(satellite, sun)
    spherical = sidereon.shadow_fraction_with_model(
        satellite, sun, sidereon.EarthShadowModel.SPHERICAL
    )
    oblate = sidereon.shadow_fraction_with_model(
        satellite, sun, sidereon.EarthShadowModel.WGS84_OBLATE
    )

    assert spherical.tobytes() == default.tobytes()
    assert spherical.tobytes() == bytes.fromhex("1ffbe7082fa3e03f")
    assert oblate.tobytes() == bytes.fromhex("982b27487675c83f")


def test_016_wtest_noncentrality_uses_core_delta_and_approved_dependencies():
    constants = sidereon.wtest_noncentrality(0.001, 0.80)
    # Core araim_oracles.json, alpha=0.001, missed-detection beta=0.2.
    # Core now evaluates inverse-normal tails without forming 1-p; allow the
    # oracle's decimal rounding and platform libm differences.
    assert constants.delta0 == pytest.approx(4.132147965064808, abs=2e-14)
    assert constants.lambda0 == pytest.approx(17.074646805189236, abs=2e-13)
    assert "lambda0.sqrt" not in (REPO / "src" / "reliability.rs").read_text()

    manifest = (REPO / "Cargo.toml").read_text()
    _assert_engine_manifest_sources_are_approved(manifest, REPO)
