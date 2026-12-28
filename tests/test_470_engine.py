"""Exact results and error payloads for the engine's new public capabilities."""

import datetime as dt
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import sidereon
import sidereon.data
import sidereon.ntrip
from _helpers import CORE_FIXTURES, hex_to_f64

FIXTURES = Path(CORE_FIXTURES)


def load(relative_path):
    return json.loads((FIXTURES / relative_path).read_text())


def bits(value):
    return struct.pack(">d", value)


def assert_bits(actual, expected):
    assert bits(actual) == bits(hex_to_f64(expected))


def floats(values):
    return tuple(map(hex_to_f64, values))


def assert_array_bits(actual, expected):
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float64).view(np.uint64),
        np.asarray([int(value, 16) for value in expected], dtype=np.uint64),
    )


def test_geographiclib_polygon_and_general_ellipsoid_bits():
    name = "geodesic/geographiclib_polygon.bits"
    polygon = sidereon.GeodesicPolygon(sidereon.GeodesicEllipsoid.grs80())
    vertices = [(0.0, 0.0), (0.0, 90.0), (90.0, 0.0)]
    for lat, lon in vertices:
        polygon.add_point(lat, lon)
    actual = polygon.compute()

    incremental = sidereon.GeodesicPolygon.wgs84()
    incremental.add_point(40.64, -73.78)
    for azimuth, distance in (
        (50.0, 6_000_000.0),
        (120.0, 5_000_000.0),
        (210.0, -500_000.0),
        (-100.0, 4_500_000.0),
    ):
        incremental.add_edge(azimuth, distance)
    tentative = {
        "testpoint-poly": incremental.test_point(25.0, -40.0),
        "testedge-pos": incremental.test_edge(75.0, 2_500_000.0),
    }
    assert incremental.count == 5

    for line in (FIXTURES / name).read_text().splitlines():
        if line.startswith("POLY grs80 octant-ccw 0 1 "):
            _, _, _, _, _, count, perimeter, area = line.split()
            assert actual.vertices == int(count)
            assert_bits(actual.perimeter_m, perimeter)
            assert_bits(actual.area_m2, area)
        if line.startswith("INC "):
            _, operation, reverse, signed, count, perimeter, area, *_ = line.split()
            if operation in tentative and reverse == "0" and signed == "1":
                trial = tentative[operation]
                assert trial.vertices == int(count)
                assert_bits(trial.perimeter_m, perimeter)
                assert_bits(trial.area_m2, area)
        if line.startswith("LINE wgs84 octant-line "):
            result = sidereon.geodesic_polyline_length(vertices)
            assert result.area_m2 is None
            assert_bits(result.perimeter_m, line.split()[-1])
        if line.startswith("EI grs80 "):
            values = line.split()[3:]
            inverse = sidereon.GeodesicEllipsoid.grs80().inverse(*floats(values[:4]))
            assert_array_bits(
                [
                    inverse.s12_m,
                    inverse.azi1_deg,
                    inverse.azi2_deg,
                    inverse.a12_deg,
                    inverse.m12_m,
                    inverse.scale12,
                    inverse.scale21,
                ],
                values[4:],
            )


def test_regional_geoid_readers_methods_and_frame_checks():
    document = load("geoid/regional_geoid_oracles.json")
    gtx_name = "geoid18_prvi_window.gtx"
    gtx = sidereon.GeoidGrid.from_proj_gtx((FIXTURES / "geoid" / gtx_name).read_bytes())
    for case in document["proj_vgridshift"][gtx_name]:
        lat, lon = floats((case["lat_bits"], case["lon_bits"]))
        assert_bits(gtx.undulation_checked_deg(lat, lon), case["undulation_bits"])

    bin_name = "geoid18_prvi_window_le.bin"
    reference = sidereon.GeoidReference.geoid18_prvi()
    grid = sidereon.GeoidGrid.from_ngs_bin(
        (FIXTURES / "geoid" / bin_name).read_bytes(), reference=reference
    )
    biquadratic = (
        "c043d9dcdb7b8489",
        "c043a370194902fc",
        "c043b7f05ffff77a",
        "c04397b7dffff8f5",
        "c04397c8942c8189",
        "c043871190a9ffa7",
        "c04360485440e67b",
        "c04366653fcd7fce",
        "c0435bd080000000",
    )
    for case, expected in zip(document["ngs_bin"][bin_name], biquadratic, strict=True):
        lat, lon = floats((case["lat_bits"], case["lon_bits"]))
        assert_bits(grid.undulation_biquadratic_deg(lat, lon), expected)
        assert_bits(grid.undulation_ngs_intg_deg(lat, lon), case["intg_v34_bits"])
        field = grid.undulation_checked_deg(
            lat, lon, sidereon.GeoidInterpolation.BILINEAR
        )
        assert bits(
            grid.orthometric_height_checked_deg(
                0.0, lat, lon, reference.reference_frame
            )
        ) == bits(-field)
    with pytest.raises(sidereon.GeoidLookupError) as error:
        grid.check_frame_compatibility(sidereon.GeoidReferenceFrame("WGS 84"))
    assert error.value.detail["kind"] == "reference_frame_mismatch"
    isg = sidereon.GeoidGrid.from_isg(
        (FIXTURES / "geoid/qgeoidcol2023_deg_window.isg").read_bytes()
    )
    assert isg.reference.model_year == "2023"


def test_terrain_horizon_fixture_and_geoid_gaps():
    root = FIXTURES / "dted/tiles"
    document = load("dted/terrain_horizon_gdal_rtklib.json")
    dted = sidereon.DtedTerrain(root)
    mmap = sidereon.MmapTerrain.from_bytes(
        sidereon.dted_tile_list_to_mmap_store(
            [
                sidereon.DtedTileListEntry.from_indices(
                    36, lon, root / f"n36_w{-lon:03d}_1arc_v3.dt2"
                )
                for lon in (-107, -106)
            ]
        )
    )
    stations = {
        "geodetic": lambda args: sidereon.HorizonStation.geodetic(
            sidereon.Wgs84Geodetic(*args)
        ),
        "itrf": lambda args: sidereon.HorizonStation.itrf(
            sidereon.ItrfPositionM(*args)
        ),
    }
    reference = document["proj_synthetic_gtx"]
    grids = {
        "zero": sidereon.GeoidGrid(-90.0, -180.0, 180.0, 360.0, 2, 2, [0.0] * 4),
        "proj_synthetic_gtx": sidereon.GeoidGrid(**reference),
    }
    for case in document["cases"][:2]:
        station = stations[case["station_kind"]](floats(case["station_args_bits"]))
        options = sidereon.HorizonMaskOptions(
            earth_model=sidereon.HorizonEarthModel.wgs84_geoid_grid(
                grids[case["geoid"]]
            ),
            **{
                key: case[key]
                for key in (
                    "azimuth_step_deg",
                    "min_range_m",
                    "max_range_m",
                    "range_step_m",
                    "antenna_height_m",
                )
            },
        )
        for terrain in (dted, mmap):
            mask = sidereon.horizon_mask(terrain, station, options)
            assert_array_bits(
                mask.observer_ecef_m.as_array(), case["observer_ecef_m_bits"]
            )
            for found, expected in zip(mask.sectors, case["sectors"], strict=True):
                point = found.status.limiting_point
                assert point is not None
                assert found.azimuth_deg == expected["azimuth_deg"]
                for name in ("elevation_rad", "range_m", "horizontal_range_m"):
                    assert_bits(getattr(point, name), expected[f"{name}_bits"])
    spec = sidereon.GeoidGridSpec(-90.0, -180.0, 180.0, 360.0, 2, 2)
    gap = sidereon.GeoidGrid.from_samples(spec, [-999.0] * 4, nodata_sentinel=-999.0)
    assert gap.undulation_or_gap_deg(36.5, -106.5) is None
    earth = sidereon.HorizonEarthModel.wgs84_geoid_grid(gap)
    station = sidereon.HorizonStation.terrain_surface_deg(36.5, -106.5)
    for terrain in (dted, mmap):
        with pytest.raises(sidereon.HorizonMaskError) as error:
            sidereon.horizon_mask(
                terrain, station, sidereon.HorizonMaskOptions(earth_model=earth)
            )
        assert error.value.detail["kind"] == "station_geoid_no_data"
        args = dict(azimuth_step_deg=90.0, max_range_m=300.0, earth_model=earth)
        observer = stations["geodetic"](
            (math.radians(36.5), math.radians(-106.5), 1430.0)
        )
        with pytest.raises(sidereon.HorizonMaskError) as error:
            sidereon.horizon_mask(
                terrain, observer, sidereon.HorizonMaskOptions(**args)
            )
        assert error.value.detail["kind"] == "geoid_no_data"
        partial = sidereon.horizon_mask(
            terrain,
            observer,
            sidereon.HorizonMaskOptions(
                **args,
                coverage=sidereon.HorizonCoveragePolicy.ALLOW_PARTIAL,
            ),
        )
        assert partial.sectors[0].status.unknown_reason.kind == "geoid_no_data"
        assert partial.verdict_deg(0.0, 90.0) == sidereon.HorizonVerdict.UNKNOWN


def test_plate_motion_matches_proj_bits():
    model = sidereon.PlateMotionModel
    models = {
        "ITRF2014-PMM": model.ITRF2014_PMM,
        "ITRF2020-PMM": model.ITRF2020_PMM,
        "ITRF2020-PMM-rotation-only": model.ITRF2020_PMM_ROTATION_ONLY,
    }
    for case in load("frame_catalog/plate_motion_proj.json")["cases"]:
        plate = sidereon.TectonicPlate.from_name(case["plate"])
        found = sidereon.propagate_position_on_plate(
            np.array(floats(case["input_bits"])),
            plate,
            models[case["model"]],
            case["from_epoch_year"],
            case["to_epoch_year"],
        )
        assert_array_bits(found, case["output_bits"])


def test_extended_nmea_log_and_writers():
    fixture = FIXTURES / "nmea/gpsd_325_excerpt.nmea"
    log = sidereon.parse_nmea_messages(fixture.read_bytes())
    payloads = {"GNS": "gns", "HDT": "hdt", "THS": "ths", "ROT": "rot"}
    found = set()
    for message in log.messages:
        if message.kind not in payloads:
            continue
        found.add(message.kind)
        name = payloads[message.kind]
        payload = getattr(message, name)
        encoded = getattr(sidereon, f"write_{name}")(payload, talker=message.talker)
        assert getattr(sidereon.parse_nmea_message(encoded), name) == payload
    assert found == payloads.keys()
    proprietary = sidereon.parse_nmea_message("$PUBX,00*33").proprietary
    assert proprietary.checksum.is_present
    assert proprietary.checksum.checksum_byte == 0x33
    assert sidereon.write_proprietary(proprietary) == "$PUBX,00*33\r\n"
    for name, payload in (
        ("vtg", sidereon.NmeaVtg(course_true_deg=54.7, speed_kn=5.5, speed_kmh=10.2)),
        (
            "gst",
            sidereon.NmeaGst(
                time=(17, 28, 14, 0, 1), rms_range_residual_m=1.1, altitude_sigma_m=3.5
            ),
        ),
    ):
        encoded = getattr(sidereon, f"write_{name}")(payload)
        assert getattr(sidereon.parse_nmea_message(encoded), name) == payload


def test_sem_and_yuma_evaluate_rtk_lib_bits():
    document = load("gnss_almanac/rtklib_alm2pos_oracle.json")
    almanacs = {}
    for case in document["cases"]:
        name = case["fixture"]
        if not (FIXTURES / "gnss_almanac" / name).is_file():
            continue
        if name not in almanacs:
            reader = (
                sidereon.GnssAlmanac.parse_sem
                if name.endswith(".al3")
                else sidereon.GnssAlmanac.parse_yuma
            )
            almanacs[name] = reader(
                (FIXTURES / "gnss_almanac" / name).read_bytes(), case["alm_week"]
            )
        # The almanac's time of applicability supplies the correct GNSS origin.
        prn = case["prn"] - 192 if case["system"] == "J" else case["prn"]
        sat = f"{case['system']}{prn:02}"
        record = almanacs[name].record(sat)
        assert record.week == case["alm_week"]
        toa = record.toa_instant()
        delta = (
            (case["query_week"] - record.week) * 604800
            + case["query_tow_s"]
            - record.toa_s
        )
        epoch = sidereon.ClockInstant.from_nanos(
            toa.scale, toa.nanos + int(delta * 1e9)
        )
        state = record.satellite_state_at(epoch)
        assert_array_bits(state.position_ecef_m, case["rs_m_bits"])
        assert_bits(state.clock_bias_s, case["dts_s_bits"])
    sem = almanacs["navcen_2026_w402.al3"]
    assert (
        sidereon.GnssAlmanac.parse_sem(sem.to_sem("CURRENT.ALM"), 2450)
        .record("G01")
        .week
        == 2450
    )
    yuma = almanacs["navcen_2026_w402.alm"]
    assert (
        sidereon.GnssAlmanac.parse_yuma(yuma.to_yuma(), 2450).record("G01").week == 2450
    )


def test_igs_erp_matches_rtklib_geterp_bits():
    document = load("igs_erp/rtklib_erp_oracle.json")
    for case in document["files"]:
        table = sidereon.IgsErpFile.parse_bytes(
            (FIXTURES / "igs_erp" / case["fixture"]).read_bytes()
        )
        for query in case["queries"]:
            expected = query["erpv_bits"]
            tow = hex_to_f64(query["gpst_tow_s_bits"])
            whole_tow = math.floor(tow)
            j2000_seconds = query["gpst_week"] * 604800 - 630763200 + whole_tow
            epoch = sidereon.ClockInstant.from_nanos(
                sidereon.TimeScale.GPST,
                j2000_seconds * 1_000_000_000
                + int((tow - whole_tow) * 1_000_000_000 + 0.5),
            )
            state = table.evaluate(
                epoch,
                options=sidereon.ErpEvalOptions.rtklib_compatible(),
            )
            assert_array_bits(
                [state.xp_rad, state.yp_rad, state.ut1_minus_utc_s, state.lod_s_d],
                expected,
            )

    for case in load("igs_erp/iers_rg_zont2_oracle.json")["cases"]:
        epoch = hex_to_f64(case["t_jc_bits"])
        assert_array_bits(
            sidereon.lunisolar_fundamental_arguments(epoch), case["fundarg_rad_bits"]
        )
        for evaluate, key in (
            (sidereon.zonal_tide_ut1r_correction, "ut1r_41_bits"),
            (sidereon.zonal_tide_ut1s_correction, "ut1s_62_bits"),
        ):
            correction = evaluate(epoch)
            assert_array_bits(
                [correction.dut1_s, correction.dlod_s_d, correction.domega_rad_s],
                case[key],
            )


def test_eop_preserves_optional_rows_and_feeds_time_and_orientation():
    root = FIXTURES / "eop"
    options = sidereon.FinalsConversionOptions(include_predictions=False)
    table = sidereon.parse_finals2000a(
        (root / "finals2000A_all_excerpt.txt").read_bytes()
    )
    oracle = load("eop/astropy_eop_oracle.json")["finals2000A_all"]
    rows = table.rows
    for row, expected in zip(rows[:-2], oracle["rows"], strict=True):
        for name in (
            "mjd",
            "pm_x_a_arcsec",
            "pm_x_a_sigma_arcsec",
            "ut1_utc_a_s",
            "lod_a_ms",
        ):
            if expected[f"{name}_bits"] is None:
                assert getattr(row, name) is None
            else:
                assert_bits(getattr(row, name), expected[f"{name}_bits"])
    for row in rows[-2:]:
        assert row.pm_flag_a is None
        assert row.pm_x_a_arcsec is None
        assert row.ut1_flag_a is None
        assert row.ut1_utc_a_s is None
        assert row.lod_a_ms is None
    leaps = sidereon.parse_leap_seconds_list(
        (root / "iers_leap-seconds.list").read_bytes()
    )
    assert leaps.tai_minus_utc_at_mjd(57754.0) == 37.0
    assert (
        sidereon.parse_iers_leap_second_dat(
            (root / "Leap_Second.dat").read_bytes()
        ).tai_minus_utc_at_mjd(57754.0)
        == 37.0
    )
    assert (
        sidereon.parse_tai_utc_dat((root / "tai-utc.dat").read_bytes())
        .entries[0]
        .drift_rate_s_per_day
        is not None
    )
    assert (
        sidereon.parse_finals_iau1980(
            (root / "finals_iau1980_excerpt.txt").read_bytes()
        ).convention
        == sidereon.CelestialPoleConvention.IAU1980
    )
    assert (
        sidereon.parse_eop_20_c04((root / "eopc04_20_excerpt.txt").read_bytes())
        .rows[0]
        .mjd_utc
        == 37665
    )
    assert (
        sidereon.parse_eop_14_c04(
            (root / "eopc04_14_iau2000_excerpt.txt").read_bytes()
        ).series
        == sidereon.C04Series.EOP_14_C04
    )
    loaded_tables = table.to_time_tables(leaps)
    for case in load("eop/skyfield_finals2000a_excerpt.json")["cases"]:
        scales = loaded_tables.from_scale(sidereon.TimeScale.UTC, *case["utc"])
        assert_bits(scales.tt_jd_split.jd, case["tt_bits"])
        assert_bits(scales.ut1_jd_split.jd, case["ut1_bits"])
        assert_bits(scales.ut1_fraction, case["ut1_fraction_bits"])
        # The split carries a fraction below zero into the day before.
        assert scales.ut1_jd_split.fraction == scales.ut1_fraction % 1.0
        assert scales.ut1_jd_split.whole == scales.jd_whole + scales.ut1_fraction // 1.0
    assert (
        table.to_time_tables(leaps, options=options)
        .from_scale(sidereon.TimeScale.UTC, 2016, 12, 30)
        .tt_jd_split
        == sidereon.Instant.from_utc(2016, 12, 30).tt_jd_split
    )
    before, after = table.bracket_iers2010_samples(57753, options=options)
    default = sidereon.Iau2006Rotation.from_utc([2457753.5, 0.5], before, after)
    loaded = sidereon.Iau2006Rotation.from_utc_with_leap_seconds(
        [2457753.5, 0.5], before, after, leaps
    )
    np.testing.assert_array_equal(
        default.cirs_to_itrs_matrix().view(np.uint64),
        loaded.cirs_to_itrs_matrix().view(np.uint64),
    )
    assert (
        sidereon.data.earth_orientation_filename(
            sidereon.data.EarthOrientationProduct.FINALS2000A_ALL
        )
        == "finals2000A.all"
    )
    assert (
        sidereon.data.earth_orientation_cache_relpath("iana_leap_seconds_list")
        == "eop/iana/leap-seconds.list"
    )


def test_catalog_screen_reproduces_skyfield_fixture_bits():
    document = load("skyfield_catalog_tca.json")
    data = (FIXTURES / document["catalog"]).read_text()
    catalog = [
        sidereon.TcaCatalogEntry.from_tle(named.name, named.tle)
        for named in sidereon.parse_tle_file(
            data, opsmode=sidereon.OpsMode.IMPROVED
        ).satellites
    ]
    args = (
        catalog,
        floats(document["start"]),
        floats(document["end"]),
        document["threshold_km"],
    )
    for screen in (
        sidereon.screen_tca_catalog_serial,
        sidereon.screen_tca_catalog_parallel,
    ):
        report = screen(*args)
        assert not report.errors
        assert report.stats.pairs_total == len(catalog) * (len(catalog) - 1) // 2
        for hit, expected in zip(report.hits, document["hits"], strict=True):
            assert hit.primary_index == expected["primary_index"]
            assert hit.secondary_index == expected["secondary_index"]
            assert hit.primary_name == expected["primary_name"]
            assert hit.secondary_name == expected["secondary_name"]
            candidate = hit.candidate
            assert_array_bits(
                [candidate.tca_time_jd_whole, candidate.tca_time_jd_fraction],
                expected["jd"],
            )
            assert_bits(candidate.tca_seconds_since_window_start, expected["seconds"])
            assert_bits(candidate.miss_distance_km, expected["km"])
            assert_array_bits(candidate.relative_position_km, expected["position"])
            assert_array_bits(candidate.relative_velocity_km_s, expected["velocity"])


def test_beidou_prange_bit_patterns():
    signal = sidereon.BeidouSppSignal
    for case in load("rtk/beidou_codes.json")["codes"]:
        group = sidereon.BroadcastGroupDelays.beidou(*floats(case["tgd"]))
        first, second = floats(case["p"])
        assert_bits(first - group.beidou_code_delay_m(signal.B1I), case["b1"])
        assert_bits(
            group.beidou_ionosphere_free_code_m(signal.B1I, signal.B2I, first, second),
            case["if"],
        )


def test_sbas_variance_model_defaults_and_override():
    scenario = load("rtk/rtklib_sbas_corrections.json")["scenarios"][0]
    geo = sidereon.sbas_prn_to_satellite_id(scenario["geo_prn"])
    store = sidereon.SbasCorrectionStore()
    for message in scenario["messages"]:
        block = sidereon.decode_sbas_block(
            bytes.fromhex(message["body"]), sidereon.SbasWireForm.BODY226
        )
        store.ingest(block, geo, message["week"], float(message["tow"]))
    grid = store.iono_grid(geo)
    assert grid.variance_model == sidereon.SbasIonoVarianceModel.DO229
    rtklib = grid.with_variance_model(sidereon.SbasIonoVarianceModel.RTKLIB_AGE_SCALED)
    tested = 0
    for case in scenario["iono"]:
        receiver = scenario["receivers"][case["rx"]]
        lat, lon, height = floats((receiver["lat"], receiver["lon"], receiver["h"]))
        latitude, longitude = map(math.degrees, (lat, lon))
        radians = tuple(map(math.radians, (latitude, longitude)))
        reference = case.get("reference", case)
        if reference["stat"] != 1 or radians != (lat, lon):
            continue
        elevation, azimuth = floats((case["el"], case["az"]))
        epoch = scenario["iono_times"][case["t"]]
        time = epoch["week"] * 604800 + hex_to_f64(epoch["tow"]) - 630763200
        args = (latitude, longitude, height, elevation, azimuth, 1575420000.0)
        assert_bits(rtklib.slant_variance_m2(*args, time), reference["var"])
        expected = grid.slant_variance_do229_m2(*args)
        result = grid.slant_variance_m2(*args, time)
        assert (result is None) == (expected is None)
        if expected is not None:
            assert bits(result) == bits(expected)
        tested += 1
    assert tested > 0
    assert grid.slant_delay_m(*args) > 0.0
    assert grid.slant_delay_m(*args[:-1], 1e-160) is None


def test_lambda_limit_and_hydrostatic_option():
    x = np.array([3.02, -1.98, 5.01])
    cov = np.eye(3)
    reference = sidereon.lambda_ils_search(x, cov)
    configured = sidereon.lambda_ils_search_with_options(x, cov)
    assert configured.fixed == reference.fixed
    assert bits(configured.ratio) == bits(reference.ratio)
    with pytest.raises(sidereon.LambdaSearchLimitError) as error:
        sidereon.lambda_ils_search_with_options(
            x, cov, options=sidereon.LambdaSearchOptions(1)
        )
    assert error.value.detail["limit"] == 1
    assert sidereon.RelposOptions().hydrostatic_troposphere
    assert not sidereon.RelposOptions(
        hydrostatic_troposphere=False
    ).hydrostatic_troposphere


def test_linear_solvers_match_netlib_fixtures():
    root = FIXTURES.parents[2] / "trust-region-least-squares/tests/fixtures"
    for name in ("bvls", "nnls"):
        oracle = json.loads((root / f"{name}.json").read_text())
        for case in oracle["cases"]:
            a = np.array(floats(case["a"])).reshape(case["m"], case["n"])
            b = np.array(floats(case["b"]))
            if name == "bvls":
                lower, upper = (np.array(floats(case[key])) for key in ("lb", "ub"))
                result = sidereon.lsq_linear_bvls(
                    a, b, lower, upper, max_iter=case["max_iter"]
                )
                if case["name"] == "scaled":
                    # SciPy leaves the small second parameter at zero.
                    np.testing.assert_array_equal(result.x, [4.5 / 7e110, 1.0])
                    assert result.cost == 3.0 / 28.0
                    continue
                assert result.success == (case["status"] != 0)
                # SciPy's results have rounding errors.
                for key in ("x", "fun"):
                    expected = np.array(floats(case[key]))
                    limit = 1e-12 * np.maximum(np.abs(expected), 1.0)
                    assert np.all(np.abs(getattr(result, key) - expected) <= limit)
                if case["name"] == "bounded_7_3":
                    warm = sidereon.lsq_linear_bvls(
                        a,
                        b,
                        lower,
                        upper,
                        start=sidereon.LeastSquaresStart.active_mask(
                            result.active_mask
                        ),
                    )
                    assert warm.success
                    np.testing.assert_array_equal(warm.x, result.x)
            else:
                if case.get("iteration_limit"):
                    with pytest.raises(sidereon.SolveError) as error:
                        sidereon.nnls(a, b, max_iter=case["limit"])
                    assert error.value.detail["limit"] == case["limit"]
                    continue
                result = sidereon.nnls(a, b, max_iter=case["limit"])
                norm = floats(case["norm"])[0]
                assert abs(result.residual_norm - norm) <= 1e-12 * max(norm, 1.0)
                expected = np.array(floats(case["x"]))
                limit = 1e-12 * np.maximum(np.abs(expected), 1.0)
                if not np.all(np.abs(result.x - expected) <= limit):
                    # Dependent columns have more solutions, and SciPy's is not
                    # that of least norm.
                    assert case["m"] < case["n"] or case["name"] == "rank_deficient"
                    assert result.x @ result.x < expected @ expected


def test_quadratic_solver_relaxes_constraints_that_contradict_by_rounding():
    def solve(rhs, options=None):
        rows = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        return sidereon.solve_dense_qp(
            np.array([[2.0, 0.5], [0.5, 1.0]]),
            np.array([-1.0, 3.0]),
            equalities=(rows, np.array(rhs)),
            options=options,
        )

    # 0.1 + 0.2 differs from 0.3.
    fit = solve([0.1, 0.2, 0.3])
    assert fit.status == "relaxed"
    np.testing.assert_allclose(fit.x, [0.1, 0.2], rtol=0.0, atol=1e-13)
    assert solve([0.25, 0.5, 0.75]).status == "optimal"
    for rhs, options in (
        ([0.1, 0.2, 0.3], sidereon.QpOptions(tolerance=0.0)),
        ([0.25, 0.5, 0.75 + 1e-9], None),
    ):
        with pytest.raises(sidereon.SolveError):
            solve(rhs, options)


def test_quadratic_solver_relaxes_all_constraints_and_no_bound():
    rows = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    problem = {
        "h": np.eye(3),
        "c": np.array([0.0, 0.0, -100.0]),
        "equalities": (rows, np.array([0.1, 0.2, 0.3])),
    }
    # An inequality without a part in the contradiction, and the same limit as a bound.
    fit = sidereon.solve_dense_qp(
        **problem, inequalities=(np.array([[0.0, 0.0, -1.0]]), np.array([-5.0]))
    )
    assert fit.status == "relaxed"
    tolerance = sidereon.QpOptions().tolerance
    # d = tolerance * (abs(b) + max(abs(a))), as every variable may be zero.
    assert fit.x[2] == 5.0 + tolerance * 6.0
    fit = sidereon.solve_dense_qp(**problem, upper=np.array([np.inf, np.inf, 5.0]))
    assert fit.status == "relaxed"
    assert fit.x[2] == 5.0


def test_quadratic_solver_reports_its_step_limit():
    with pytest.raises(sidereon.SolveError) as error:
        sidereon.solve_dense_qp(
            np.eye(2),
            np.array([1.0, 1.0]),
            lower=np.zeros(2),
            options=sidereon.QpOptions(max_steps=1),
        )
    assert error.value.detail == {"kind": "step_limit", "limit": 1}


def test_bounded_solver_reports_its_iteration_limit():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(12, 6)), rng.normal(size=12)
    bounds = np.full(6, -0.1), np.full(6, 0.1)
    full = sidereon.lsq_linear_bvls(a, b, *bounds)
    short = sidereon.lsq_linear_bvls(a, b, *bounds, max_iter=1)
    assert full.success and not short.success
    assert short.cost > full.cost
    start = sidereon.LeastSquaresStart.active_mask(full.active_mask)
    warm = sidereon.lsq_linear_bvls(a, b, *bounds, max_iter=1, start=start)
    assert warm.success
    np.testing.assert_array_equal(warm.x, full.x)


def test_extended_fits_refuse_costs_beyond_binary64():
    problem = {
        "kind": "linear",
        "x0": np.array([0.0]),
        "a": np.ones((2, 1)),
        "b": np.array([1e200, -1e200]),
    }
    for options in ({}, {"diff_step": sidereon.DiffStep.scalar(1e-8)}):
        with pytest.raises(sidereon.SolveError, match="cost at the initial parameters"):
            sidereon.least_squares(**problem, **options)


@pytest.mark.parametrize(
    ("problem", "number"),
    [
        (
            {"x0": [1.0, 1.0], "a": np.ones((2, 2)), "b": [6.0, 8.0]}
            | {"x_scale": np.array([1e-160, 1e-160])},
            "sum of the squares of the parameters",
        ),
        (
            {"x0": [1.0], "a": np.ones((1, 1)), "b": [3.0], "x_scale": [1e155]},
            "a number inside a step",
        ),
    ],
)
def test_fits_name_the_number_beyond_binary64(problem, number):
    problem = {**problem, "x0": np.array(problem["x0"]), "b": np.array(problem["b"])}
    with pytest.raises(sidereon.SolveError, match=number):
        sidereon.least_squares(
            kind="linear", subproblem=sidereon.TrustRegionSubproblem.SCIPY, **problem
        )
    # The default step has no such number here.
    assert sidereon.least_squares(kind="linear", **problem).success


def test_quadratic_and_extended_nonlinear_solvers():
    optimum = sidereon.solve_dense_qp(
        np.eye(2),
        np.array([-2.0, -1.0]),
        inequalities=(np.array([[-1.0, 0.0]]), np.array([-1.0])),
        lower=np.zeros(2),
    )
    assert optimum.status == "optimal"
    assert_array_bits(optimum.x, ["3ff0000000000000", "3ff0000000000000"])
    assert_array_bits(optimum.inequality_multipliers, ["3ff0000000000000"])
    a = np.ones((3, 2))
    b = np.array([3.0, 3.0, 3.0])
    options = dict(
        subproblem=sidereon.TrustRegionSubproblem.MINPACK_LMPAR,
        diff_step=sidereon.DiffStep.per_parameter([1e-7, 1e-6]),
        diff_step_scaling=sidereon.FiniteDiffScaling.FROM_X_SCALE,
        x_scale=[2.0, 0.5],
    )
    result = sidereon.least_squares("linear", [1.0, 1.0], a=a, b=b, **options)
    batch = sidereon.least_squares_drop_one("linear", [1.0, 1.0], a=a, b=b, **options)
    np.testing.assert_array_equal(
        batch.base.x.view(np.uint64), result.x.view(np.uint64)
    )
    for index, item in enumerate(batch.drops):
        independent = sidereon.least_squares(
            "linear",
            [1.0, 1.0],
            a=np.delete(a, index, axis=0),
            b=np.delete(b, index),
            **options,
        )
        np.testing.assert_array_equal(
            item.x.view(np.uint64), independent.x.view(np.uint64)
        )


def test_standard_atmosphere_and_published_eckstein_hechler():
    sea_level = sidereon.Met.standard(0.0, 0.3)
    underground = sidereon.Met.standard(-40.0, 0.3)
    assert (
        sea_level.pressure_hpa,
        sea_level.temperature_k,
        sea_level.relative_humidity,
    ) == (1013.25, 288.16, 0.3)
    assert bits(underground.pressure_hpa) == bits(sea_level.pressure_hpa)
    mean = sidereon.CircularElements(7200.0, 0.001, -0.002, 0.9, 0.2, 0.3)
    gravity = sidereon.ZonalHarmonics.earth()
    terms = sidereon.EcksteinHechlerTerms.PUBLISHED
    model = sidereon.EcksteinHechlerPropagator.from_mean_elements(
        0.0, mean, gravity, terms=terms
    )
    assert model.terms == terms
    published = sidereon.eckstein_hechler_osculating_elements_with_terms(
        mean, gravity, terms
    )
    assert bits(model.osculating_elements(0.0).mean_latitude_argument_rad) == bits(
        published.mean_latitude_argument_rad
    )
    assert bits(
        sidereon.eckstein_hechler_osculating_elements(
            mean, gravity
        ).mean_latitude_argument_rad
    ) == bits(published.mean_latitude_argument_rad)
    orekit = sidereon.eckstein_hechler_osculating_elements_with_terms(
        mean, gravity, sidereon.EcksteinHechlerTerms.OREKIT
    )
    assert bits(orekit.mean_latitude_argument_rad) != bits(
        published.mean_latitude_argument_rad
    )


def test_almanac_split_dates_retain_scale_and_precision():
    start = sidereon.JulianDate(2458849.0, 0.5)
    end = sidereon.JulianDate(2459215.0, 0.5)
    for scale in (sidereon.AlmanacTimeScale.TT, sidereon.AlmanacTimeScale.TDB):
        assert 0.0 <= sidereon.moon_phase_deg_jd(start, scale=scale) < 360.0
        assert len(sidereon.seasons_jd(start, end, scale=scale)) == 4
        for f, attr in (
            (sidereon.seasons_jd, "time"),
            (sidereon.moon_phases_jd, "time"),
            (sidereon.lunar_solar_eclipses_jd, "time_maximum"),
        ):
            events = f(start, end, scale=scale)
            assert events
            assert all(
                event.scale == scale and 0 <= getattr(event, attr).fraction < 1
                for event in events
            )


def test_split_julian_dates_carry_across_daily_tt_boundary():
    root = FIXTURES / "eop"
    table = sidereon.parse_finals2000a(
        (root / "finals2000A_all_excerpt.txt").read_bytes()
    )
    leaps = sidereon.parse_leap_seconds_list(
        (root / "iers_leap-seconds.list").read_bytes()
    )
    loaded_tables = table.to_time_tables(leaps)
    spk = sidereon.load_spk(FIXTURES / "almanac/almanac_de421.spk")

    carried_count = 0
    for offset in range(38):
        second_of_hour = 58 * 60 + 48 + offset
        minute, second = divmod(second_of_hour, 60)
        inst = sidereon.Instant.from_utc(2020, 6, 24, 11, minute, float(second))
        for jd, raw_frac, expected_jd in (
            (inst.tt_jd_split, inst.tt_fraction, inst.tt_jd),
            (inst.ut1_jd_split, inst.ut1_fraction, inst.ut1_jd),
            (inst.tdb_jd_split, inst.tdb_fraction, inst.tdb_jd),
        ):
            assert -1.0 <= jd.fraction <= 1.0
            assert sidereon.JulianDate(jd.whole, jd.fraction) == jd
            assert bits(jd.jd) == bits(expected_jd)
            if raw_frac > 1.0:
                assert jd.whole == inst.jd_whole + 1.0
                assert bits(jd.fraction) == bits(raw_frac - 1.0)
        if inst.tt_fraction > 1.0:
            carried_count += 1
    assert carried_count == 32

    inst_boundary = sidereon.Instant.from_utc(2025, 3, 10, 11, 59, 0.0)
    inst_end = sidereon.Instant.from_utc(2025, 3, 31, 11, 59, 0.0)
    assert inst_boundary.tt_fraction > 1.0
    assert inst_boundary.tdb_fraction > 1.0
    assert inst_end.tt_fraction > 1.0
    assert inst_end.tdb_fraction > 1.0
    for scale, start_jd, end_jd in (
        (
            sidereon.AlmanacTimeScale.TT,
            inst_boundary.tt_jd_split,
            inst_end.tt_jd_split,
        ),
        (
            sidereon.AlmanacTimeScale.TDB,
            inst_boundary.tdb_jd_split,
            inst_end.tdb_jd_split,
        ),
    ):
        reconstructed = sidereon.JulianDate(start_jd.whole, start_jd.fraction)
        assert bits(sidereon.moon_phase_deg_jd(start_jd, scale=scale)) == bits(
            sidereon.moon_phase_deg_jd(reconstructed, scale=scale)
        )
        assert bits(sidereon.moon_phase_deg_jd(start_jd, scale=scale, spk=spk)) == bits(
            sidereon.moon_phase_deg_jd(reconstructed, scale=scale, spk=spk)
        )
        assert len(sidereon.seasons_jd(start_jd, end_jd, scale=scale, spk=spk)) == 1
        assert sidereon.moon_phases_jd(start_jd, end_jd, scale=scale, spk=spk)
        assert sidereon.lunar_solar_eclipses_jd(start_jd, end_jd, scale=scale, spk=spk)

    resolved_boundary = loaded_tables.from_scale(
        sidereon.TimeScale.UTC, 2016, 12, 30, 11, 59, 0.0
    )
    inst_2016 = sidereon.Instant.from_utc(2016, 12, 30, 11, 59, 0.0)
    via_instant = inst_2016.time_scales_with_tables(loaded_tables)
    for jd_a, jd_b in (
        (resolved_boundary.tt_jd_split, via_instant.tt_jd_split),
        (resolved_boundary.ut1_jd_split, via_instant.ut1_jd_split),
        (resolved_boundary.tdb_jd_split, via_instant.tdb_jd_split),
    ):
        assert -1.0 <= jd_a.fraction <= 1.0
        assert sidereon.JulianDate(jd_a.whole, jd_a.fraction) == jd_a
        assert jd_a == jd_b
    assert (
        0.0
        <= sidereon.moon_phase_deg_jd(
            resolved_boundary.tt_jd_split, scale=sidereon.AlmanacTimeScale.TT
        )
        < 360.0
    )
    assert (
        0.0
        <= sidereon.moon_phase_deg_jd(
            resolved_boundary.tdb_jd_split, scale=sidereon.AlmanacTimeScale.TDB
        )
        < 360.0
    )

    de421_boundary = sidereon.Instant.from_utc(2025, 3, 14, 11, 59, 0.0)
    assert de421_boundary.tt_fraction > 1.0
    for scale, jd in (
        (sidereon.AlmanacTimeScale.TT, de421_boundary.tt_jd_split),
        (sidereon.AlmanacTimeScale.TDB, de421_boundary.tdb_jd_split),
    ):
        angle = sidereon.moon_phase_deg_jd(jd, scale=scale, spk=spk)
        assert 0.0 <= angle < 360.0


def test_earth_orientation_catalog_errors_match_data_catalog_shape():
    expected_detail = {
        "value": "bad",
        "family": "DataCatalogError",
        "kind": "unknown_product_type",
        "message": 'unknown product type "bad"',
    }
    with pytest.raises(sidereon.data.UnsupportedProduct) as sw_err:
        sidereon.data.space_weather_filename("bad")
    assert sw_err.value.detail == expected_detail

    assert sidereon.data.earth_orientation_archive_url(
        sidereon.data.EarthOrientationProduct.USNO_TAI_UTC_DAT
    ).startswith("https://maia.usno.navy.mil/")
    for fn in (
        sidereon.data.earth_orientation_filename,
        sidereon.data.earth_orientation_archive_url,
        sidereon.data.earth_orientation_cache_relpath,
    ):
        with pytest.raises(sidereon.data.UnsupportedProduct) as err:
            fn("bad")
        assert isinstance(err.value, sidereon.data.DataError)
        assert err.value.detail == expected_detail


def test_solve_dense_qp_dimension_errors_attach_detail():
    cases = (
        ("h", (np.eye(3), np.zeros(2)), {}),
        ("h", (np.zeros((4, 1)), np.zeros(2)), {}),
        (
            "eq",
            (np.eye(2), np.zeros(2)),
            {"equalities": (np.eye(3), np.zeros(3))},
        ),
        (
            "eq",
            (np.eye(2), np.zeros(2)),
            {"equalities": (np.zeros((1, 4)), np.zeros(2))},
        ),
        (
            "ineq",
            (np.eye(2), np.zeros(2)),
            {"inequalities": (np.eye(3), np.zeros(3))},
        ),
        (
            "lb",
            (np.eye(2), np.zeros(2)),
            {"lower": np.zeros(3)},
        ),
    )
    for argument, args, kwargs in cases:
        with pytest.raises(ValueError) as err:
            sidereon.solve_dense_qp(*args, **kwargs)
        assert err.value.detail["kind"] == "invalid_argument"
        assert err.value.detail["argument"] == argument
        assert err.value.detail["reason"]

    with pytest.raises(sidereon.SolveError) as non_convex:
        sidereon.solve_dense_qp(np.diag([1.0, -1.0]), np.zeros(2))
    assert non_convex.value.detail["kind"] == "non_convex"

    with pytest.raises(sidereon.SolveError) as infeasible:
        sidereon.solve_dense_qp(
            np.eye(2),
            np.zeros(2),
            equalities=(np.array([[1.0, 0.0]]), np.array([2.0])),
            upper=np.array([1.0, 1.0]),
        )
    assert infeasible.value.detail["kind"] == "infeasible"

    qp_opts = sidereon.QpOptions(tolerance=1e-11, max_steps=128)
    assert qp_opts.tolerance == 1e-11
    assert qp_opts.max_steps == 128


def test_ionex_batch_requests_preserve_receiver_height_bits():
    oracle = load("ionex/rtklib_iontec_oracle.json")
    product = next(p for p in oracle["products"] if p["file"] == "CODG2920_maps1-3.14I")
    ionex = sidereon.load_ionex((FIXTURES / "ionex" / product["file"]).read_bytes())
    freq_l1 = hex_to_f64(oracle["frequencies_hz"][0])
    deg_to_rad = math.pi / 180.0

    scalar_reqs = []
    scalar_zero_reqs = []
    scalar_expected = []
    instant_reqs = []
    instant_expected = []
    low_el_indices = []
    for case in product["cases"]:
        if case["iontec"] != 1:
            continue
        lat, lon, height, az, el = floats(case["in"])
        if height != 4808.0:
            continue
        dlat, dlon, daz, del_ = map(math.degrees, (lat, lon, az, el))
        if (
            dlat * deg_to_rad,
            dlon * deg_to_rad,
            daz * deg_to_rad,
            del_ * deg_to_rad,
        ) != (lat, lon, az, el):
            continue
        utc_s, gpst_s, nanos = case["t"]
        instant = sidereon.ClockInstant.from_nanos(
            sidereon.TimeScale.GPST, gpst_s * 1_000_000_000 + nanos
        )
        instant_reqs.append(
            sidereon.IonexInstantSlantRequest(
                dlat, dlon, daz, del_, instant, freq_l1, height_m=height
            )
        )
        instant_expected.append(case["delay"])
        if nanos == 0:
            if del_ < 30.0:
                low_el_indices.append(len(scalar_reqs))
            scalar_reqs.append(
                sidereon.IonexSlantRequest(
                    dlat, dlon, daz, del_, utc_s, freq_l1, height_m=height
                )
            )
            scalar_zero_reqs.append(
                sidereon.IonexSlantRequest(dlat, dlon, daz, del_, utc_s, freq_l1)
            )
            scalar_expected.append(case["delay"])

    assert len(scalar_reqs) >= 10
    assert len(instant_reqs) > len(scalar_reqs)
    assert low_el_indices

    scalar_results = ionex.slant_delays_batch_results(scalar_reqs)
    zero_results = ionex.slant_delays_batch_results(scalar_zero_reqs)
    for idx, (res, exp) in enumerate(zip(scalar_results, scalar_expected, strict=True)):
        assert res.is_ok
        assert_bits(res.delay_m, exp)
        if idx in low_el_indices:
            assert bits(res.delay_m) != bits(zero_results[idx].delay_m)

    instant_results = ionex.slant_delays_at_instants_batch_results(instant_reqs)
    for res, exp in zip(instant_results, instant_expected, strict=True):
        assert res.is_ok
        assert_bits(res.delay_m, exp)

    # Default height=0.0 matches explicit 0.0 and 424 m shifts low-elevation delay.
    code_ionex = sidereon.load_ionex(
        (FIXTURES / "ionex/COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX").read_bytes()
    )
    epoch_s = 757_342_800
    clock = sidereon.ClockInstant.from_nanos(
        sidereon.TimeScale.UTC, epoch_s * 1_000_000_000
    )
    default_req = sidereon.IonexSlantRequest(0.0, 8.0, 90.0, 6.5, epoch_s, freq_l1)
    assert default_req.height_m == 0.0
    zero_req = sidereon.IonexSlantRequest(
        0.0, 8.0, 90.0, 6.5, epoch_s, freq_l1, height_m=0.0
    )
    high_req = sidereon.IonexSlantRequest(
        0.0, 8.0, 90.0, 6.5, epoch_s, freq_l1, height_m=424.0
    )
    r_def, r_zero, r_high = code_ionex.slant_delays_batch_results(
        [default_req, zero_req, high_req]
    )
    assert bits(r_def.delay_m) == bits(r_zero.delay_m)
    assert abs(r_high.delay_m - r_zero.delay_m) > 0.005
    ri_zero, ri_high = code_ionex.slant_delays_at_instants_batch_results(
        [
            sidereon.IonexInstantSlantRequest(0.0, 8.0, 90.0, 6.5, clock, freq_l1),
            sidereon.IonexInstantSlantRequest(
                0.0, 8.0, 90.0, 6.5, clock, freq_l1, height_m=424.0
            ),
        ]
    )
    assert bits(ri_zero.delay_m) == bits(r_zero.delay_m)
    assert bits(ri_high.delay_m) == bits(r_high.delay_m)


def test_troposphere_uses_gps_time_throughout_a_utc_day():
    media = load("rtklib_media.json")
    # 2000-01-28 00:00:00 GPST is 2000-01-27 23:59:47 UTC (GPST - UTC = 13 s).
    gpst_doy28_utc_us = sidereon.Instant.from_utc(2000, 1, 27, 23, 59, 47.0).unix_micros
    checked = 0
    for case in media["niell"]:
        if "jd_whole_bits" not in case:
            continue
        el = hex_to_f64(case["el_rad_bits"])
        jd_whole = hex_to_f64(case["jd_whole_bits"])
        jd_frac = hex_to_f64(case["jd_fraction_bits"])
        if el < math.radians(3.0) or jd_whole != 2451571.5 or jd_frac != 0.0:
            continue
        lat = hex_to_f64(case["lat_rad_bits"])
        height = hex_to_f64(case["height_m_bits"])
        if not (-100.0 <= height <= 10_000.0):
            with pytest.raises(ValueError):
                sidereon.tropo_mapping_factors(el, lat, height, gpst_doy28_utc_us)
            continue
        dry, wet = sidereon.tropo_mapping_factors(el, lat, height, gpst_doy28_utc_us)
        assert_bits(dry, case["rtklib_dry_bits"])
        assert_bits(wet, case["rtklib_wet_bits"])
        checked += 1
    assert checked >= 10

    # Sweep every second of 2020-06-24 UTC, including 11:58:51..11:59:22 UTC.
    day_start_us = sidereon.Instant.from_utc(2020, 6, 24, 0, 0, 0.0).unix_micros
    met = sidereon.Met.standard(424.0, 0.5)
    el = math.radians(3.0)
    prev_dry = None
    for sec in range(86_400):
        utc_us = day_start_us + sec * 1_000_000
        dry, wet = sidereon.tropo_mapping_factors(el, 0.75, 424.0, utc_us)
        slant = sidereon.tropo_slant_delay(
            el,
            0.75,
            0.0,
            424.0,
            met.pressure_hpa,
            met.temperature_k,
            met.relative_humidity,
            utc_us,
        )
        assert math.isfinite(dry) and math.isfinite(wet) and math.isfinite(slant)
        if prev_dry is not None:
            assert abs(dry - prev_dry) < 1e-6
        prev_dry = dry
    # At 2020-06-24 23:59:42 UTC (GPST midnight into day 177), GPST leads UTC by 18 s.
    d_before, _ = sidereon.tropo_mapping_factors(
        el, 0.75, 424.0, day_start_us + (86_400 - 19) * 1_000_000
    )
    d_after, _ = sidereon.tropo_mapping_factors(
        el, 0.75, 424.0, day_start_us + (86_400 - 18) * 1_000_000
    )
    assert bits(d_before) != bits(d_after)


def test_almanac_split_dates_match_de421_bits():
    spk = sidereon.load_spk(FIXTURES / "almanac/almanac_de421.spk")
    ref = load("skyfield_events.json")["almanac"]

    # Seasons over 2025 in TT match the DE421 Skyfield reference.
    s_start = sidereon.Instant.from_utc(2025, 1, 1, 0, 0, 0.0).tt_jd_split
    s_end = sidereon.Instant.from_utc(2026, 1, 1, 0, 0, 0.0).tt_jd_split
    season_kinds = (
        sidereon.SeasonKind.MARCH_EQUINOX,
        sidereon.SeasonKind.JUNE_SOLSTICE,
        sidereon.SeasonKind.SEPTEMBER_EQUINOX,
        sidereon.SeasonKind.DECEMBER_SOLSTICE,
    )
    seasons_tt = sidereon.seasons_jd(
        s_start,
        s_end,
        scale=sidereon.AlmanacTimeScale.TT,
        step_seconds=21_600.0,
        time_tolerance_seconds=0.001,
        spk=spk,
    )
    assert len(seasons_tt) == len(ref["seasons"])
    for event, (expected_us, expected_kind) in zip(
        seasons_tt, ref["seasons"], strict=True
    ):
        assert season_kinds.index(event.kind) == expected_kind
        ref_tt = sidereon.Instant.from_unix_micros(expected_us).tt_jd_split
        dt_days = (event.time.whole - ref_tt.whole) + (
            event.time.fraction - ref_tt.fraction
        )
        assert abs(dt_days) * 86_400.0 < 1e-5

    # Moon phases over Jan 2025 in TT match the DE421 Skyfield reference.
    p_start = sidereon.Instant.from_utc(2025, 1, 1, 0, 0, 0.0).tt_jd_split
    p_end = sidereon.Instant.from_utc(2025, 2, 1, 0, 0, 0.0).tt_jd_split
    phase_kinds = (
        sidereon.MoonPhaseKind.NEW,
        sidereon.MoonPhaseKind.FIRST_QUARTER,
        sidereon.MoonPhaseKind.FULL,
        sidereon.MoonPhaseKind.LAST_QUARTER,
    )
    phases_tt = sidereon.moon_phases_jd(
        p_start,
        p_end,
        scale=sidereon.AlmanacTimeScale.TT,
        step_seconds=21_600.0,
        time_tolerance_seconds=0.001,
        spk=spk,
    )
    assert len(phases_tt) == len(ref["phases"])
    for event, (expected_us, expected_kind) in zip(
        phases_tt, ref["phases"], strict=True
    ):
        assert phase_kinds.index(event.kind) == expected_kind
        ref_tt = sidereon.Instant.from_unix_micros(expected_us).tt_jd_split
        dt_days = (event.time.whole - ref_tt.whole) + (
            event.time.fraction - ref_tt.fraction
        )
        assert abs(dt_days) * 86_400.0 < 1e-5

    # Lunar eclipses over 2024-12-02..2026-09-29 match DE421 Skyfield bits.
    ec_case = ref["lunar_eclipses"][0]
    ec_start = sidereon.Instant.from_unix_micros(ec_case["window"][0]).tt_jd_split
    ec_end = sidereon.Instant.from_unix_micros(ec_case["window"][1]).tt_jd_split
    eclipses_tt = sidereon.lunar_solar_eclipses_jd(
        ec_start,
        ec_end,
        scale=sidereon.AlmanacTimeScale.TT,
        step_seconds=ec_case["step_seconds"],
        time_tolerance_seconds=ec_case["tolerance_seconds"],
        spk=spk,
    )
    lunar_kinds = (
        sidereon.EclipseKind.LUNAR_PENUMBRAL,
        sidereon.EclipseKind.LUNAR_PARTIAL,
        sidereon.EclipseKind.LUNAR_TOTAL,
    )
    lunar_events = [e for e in eclipses_tt if e.kind in lunar_kinds]
    assert len(lunar_events) == len(ec_case["eclipses"])
    for event, (_, jd_hex, kind_code, mag_hex, _pmag_hex, moon_lat_hex) in zip(
        lunar_events, ec_case["eclipses"], strict=True
    ):
        assert lunar_kinds.index(event.kind) == kind_code
        assert_bits(event.time_maximum.jd, jd_hex)
        assert_bits(event.magnitude, mag_hex)
        assert_bits(event.moon_latitude_deg, moon_lat_hex)
        assert event.gamma == 0.0

    # March 2025 split window in both TT and TDB with DE421 SPK.
    win_start = sidereon.JulianDate(2_460_740.5, 0.125)
    win_end = sidereon.JulianDate(2_460_765.5, 0.625)
    tt_angle = sidereon.moon_phase_deg_jd(
        win_start, scale=sidereon.AlmanacTimeScale.TT, spk=spk
    )
    tdb_angle = sidereon.moon_phase_deg_jd(
        win_start, scale=sidereon.AlmanacTimeScale.TDB, spk=spk
    )
    assert 0.0 <= tt_angle < 360.0 and 0.0 <= tdb_angle < 360.0
    assert bits(tt_angle) != bits(tdb_angle)
    for fn, attr in (
        (sidereon.seasons_jd, "time"),
        (sidereon.moon_phases_jd, "time"),
        (sidereon.lunar_solar_eclipses_jd, "time_maximum"),
    ):
        tt_ev = fn(
            win_start,
            win_end,
            scale=sidereon.AlmanacTimeScale.TT,
            step_seconds=21_600.0,
            time_tolerance_seconds=0.001,
            spk=spk,
        )
        tdb_ev = fn(
            win_start,
            win_end,
            scale=sidereon.AlmanacTimeScale.TDB,
            step_seconds=21_600.0,
            time_tolerance_seconds=0.001,
            spk=spk,
        )
        assert tt_ev and len(tt_ev) == len(tdb_ev)
        for a, b in zip(tt_ev, tdb_ev, strict=True):
            assert a.kind == b.kind
            ta = getattr(a, attr)
            tb = getattr(b, attr)
            diff_days = (ta.whole - tb.whole) + (ta.fraction - tb.fraction)
            assert abs(diff_days) * 86_400.0 < 0.005


def test_broadcast_selection_policy_and_rinex_nav_frames():
    def _gps_block(epoch_s, af0, iode, toe, svh, ttr):
        return [
            f"G15 {epoch_s} {af0} 7.048583938740e-12 0.000000000000e+00",
            f"     {iode}-3.968750000000e+01 4.304822170265e-09 6.342094507864e-01",
            "    -2.177432179451e-06 1.000394229777e-02"
            " 1.937150955200e-06 5.153707128525e+03",
            f"     {toe}-1.508742570877e-07 2.572838528869e+00 1.359730958939e-07",
            "     9.806518601091e-01 3.539687500000e+02"
            " 7.941703015008e-01-8.384634967987e-09",
            "    -5.714523747137e-11 1.000000000000e+00"
            " 2.320000000000e+03 0.000000000000e+00",
            f"     2.000000000000e+00 {svh} 5.122274160385e-09 {iode}",
            f"     {ttr} 4.000000000000e+00",
        ]

    base_lines = _gps_block(
        "2024 06 24 07 59 44",
        "1.500000000000e-05",
        "4.000000000000e+00",
        "1.151840000000e+05",
        "0.000000000000e+00",
        "1.146660000000e+05",
    )
    unhealthy_lines = _gps_block(
        "2024 06 24 08 00 00",
        "2.500000000000e-05",
        "1.120000000000e+02",
        "1.152000000000e+05",
        "1.000000000000e+00",
        "1.080180000000e+05",
    )
    v3_header = (
        "     3.05           NAVIGATION DATA     M"
        "                   RINEX VERSION / TYPE\n"
        "                                                            END OF HEADER\n"
    )
    nav_text = v3_header + "\n".join(base_lines + unhealthy_lines) + "\n"
    eph = sidereon.parse_rinex_nav(nav_text)
    assert eph.selection_policy == sidereon.BroadcastSelectionPolicy.LATEST_USABLE
    eph.set_selection_policy(sidereon.BroadcastSelectionPolicy.RTKLIB_NEAREST_REFERENCE)
    t_query = 2320 * 604_800 - 630_763_200 + 116_400.0
    assert eph.try_position_optional_clock_selected_at_j2000_s("G15", t_query) is None

    eph.set_selection_policy(sidereon.BroadcastSelectionPolicy.LATEST_USABLE)
    assert eph.selection_policy == sidereon.BroadcastSelectionPolicy.LATEST_USABLE
    state = eph.try_position_optional_clock_selected_at_j2000_s("G15", t_query)
    assert state is not None and state.clock_s is not None

    # Real RINEX 3 mixed file with SBAS unknown-time sentinels (.9999E+09).
    brdm_text = (FIXTURES / "nav/BRDM00DLR_S_20201760000_01D_MN.rnx").read_text()
    brdm_frames = sidereon.parse_rinex_nav_frames(brdm_text)
    assert brdm_frames.sbas_records
    unknown_sbas = [
        rec
        for rec in brdm_frames.sbas_records
        if rec.known_message_frame_time_s is None
    ]
    assert unknown_sbas
    sample_sbas = unknown_sbas[0]
    assert sample_sbas.message_frame_time_s == 9.999e8
    assert sample_sbas.position_m.shape == (3,)
    assert sample_sbas.velocity_m_s.shape == (3,)
    assert sample_sbas.acceleration_m_s2.shape == (3,)
    assert math.isfinite(sample_sbas.t0_j2000_s)
    brdm_eph = sidereon.parse_rinex_nav(brdm_text)
    assert len(brdm_eph.sbas_records) > 0

    # GLONASS record with unknown .9999E+09 message frame time vs known frame time.
    glo_text = (
        v3_header + "R01 2020 06 24 23 15 00 6.355904042721e-05"
        " 0.000000000000e+00 9.999000000000e+08\n"
        + "     1.090894238281e+04 1.407806396484e+00"
        "-1.862645149231e-09 0.000000000000e+00\n"
        + "    -2.885726074219e+03 2.795855522156e+00"
        "-0.000000000000e+00 1.000000000000e+00\n"
        + "     2.288353955078e+04-3.169984817505e-01"
        "-2.793967723846e-09 0.000000000000e+00\n"
        + "R02 2020 06 24 23 15 00 6.355904042721e-05"
        " 0.000000000000e+00 3.420000000000e+05\n"
        + "     1.090894238281e+04 1.407806396484e+00"
        "-1.862645149231e-09 0.000000000000e+00\n"
        + "    -2.885726074219e+03 2.795855522156e+00"
        "-0.000000000000e+00 1.000000000000e+00\n"
        + "     2.288353955078e+04-3.169984817505e-01"
        "-2.793967723846e-09 0.000000000000e+00\n"
    )
    glo_eph = sidereon.parse_rinex_nav(glo_text)
    glo_by_sat = {rec.satellite: rec for rec in glo_eph.glonass_records}
    assert glo_by_sat["R01"].message_frame_time_s == 9.999e8
    assert glo_by_sat["R01"].known_message_frame_time_s is None
    assert glo_by_sat["R02"].known_message_frame_time_s == 342_000.0

    # Real RINEX 4 file and explicit > STO / > EOP frames.
    kms_frames = sidereon.parse_rinex_nav_frames(
        (FIXTURES / "nav/KMS300DNK_R_20221591000_01H_MN.rnx").read_text()
    )
    assert kms_frames.system_time_offsets

    sto_hdr = f"    2020 06 25 00 00 00 {'GPUT':<18} {'':<18} {'UTC(USNO)':<18}\n"
    sto_tail = " 9.313225746155e-10 2.664535259100e-15 0.000000000000e+00\n"
    eop_a = (
        "    2020 06 25 00 00 00 1.000000000000e-01"
        " 2.000000000000e-03 0.000000000000e+00\n"
    )
    eop_b = (
        "                        3.000000000000e-01"
        "-4.000000000000e-03 0.000000000000e+00\n"
    )
    eop_tail = "-2.000000000000e-01 5.000000000000e-04 0.000000000000e+00\n"
    v4_text = (
        "     4.00           NAVIGATION DATA     M"
        "                   RINEX VERSION / TYPE\n"
        "                                                            END OF HEADER\n"
        "> STO G01 LNAV\n"
        + sto_hdr
        + "     3.456000000000e+05"
        + sto_tail
        + "> STO G01 LNAV\n"
        + sto_hdr
        + "     .999900000000E+09 "
        + sto_tail
        + "> EOP G01 CNVX\n"
        + eop_a
        + eop_b
        + "     3.456000000000e+05"
        + eop_tail
        + "> EOP G01 CNVX\n"
        + eop_a
        + eop_b
        + "     .999900000000E+09 "
        + eop_tail
    )
    frames = sidereon.parse_rinex_nav_frames(v4_text)
    assert len(frames.system_time_offsets) == 2
    sto_known, sto_unknown = frames.system_time_offsets
    assert sto_known.satellite_id == "G01"
    assert sto_known.message_token == "LNAV"
    assert sto_known.offset_code == "GPUT"
    assert sto_known.sbas_id is None
    assert sto_known.utc_id == "UTC(USNO)"
    assert sto_known.transmission_time_sow == 345_600.0
    assert sto_known.known_transmission_time_sow == 345_600.0
    assert sto_known.a0_s == 9.313225746155e-10
    assert sto_known.a1_s_s == 2.664535259100e-15
    assert sto_known.a2_s_s2 == 0.0
    assert sto_unknown.transmission_time_sow == 9.999e8
    assert sto_unknown.known_transmission_time_sow is None

    assert len(frames.earth_orientation) == 2
    eop_known, eop_unknown = frames.earth_orientation
    assert eop_known.satellite_id == "G01"
    assert eop_known.message_token == "CNVX"
    assert eop_known.transmission_time_sow == 345_600.0
    assert eop_known.known_transmission_time_sow == 345_600.0
    assert eop_known.xp == [0.1, 0.002, 0.0]
    assert eop_known.yp == [0.3, -0.004, 0.0]
    assert eop_known.dut1 == [-0.2, 0.0005, 0.0]
    assert eop_unknown.transmission_time_sow == 9.999e8
    assert eop_unknown.known_transmission_time_sow is None

    with pytest.raises(sidereon.RinexNavParseError):
        sidereon.parse_rinex_nav_frames("not a rinex navigation file\n")


def test_beidou_spp_signals_and_placement_pseudoranges_bits():
    sig = sidereon.BeidouSppSignal
    fixture = load("rtk/dual_frequency_positions.json")
    nav_text = (FIXTURES / "nav/ESBC00DNK_R_20201770000_01D_MN.rnx").read_text()
    eph = sidereon.parse_rinex_nav(nav_text)
    eph.set_beidou_spp_signals(sig.B1I, sig.B2I)
    eph.set_selection_policy(sidereon.BroadcastSelectionPolicy.RTKLIB_NEAREST_REFERENCE)
    with pytest.raises(ValueError):
        eph.set_beidou_spp_signals(sig.B1I, sig.B1I)

    group = sidereon.BroadcastGroupDelays.beidou(1.0e-8, -2.0e-8)
    assert group.beidou_ionosphere_free_delay_m(sig.B1I, sig.B1I) is None
    delay_if = group.beidou_ionosphere_free_delay_m(sig.B1I, sig.B2I)
    assert delay_if is not None and math.isfinite(delay_if)

    obs = sidereon.parse_rinex_obs(
        (FIXTURES / "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx").read_text()
    )
    first_policy = sidereon.SignalPolicy(
        [
            (sidereon.GnssSystem.GPS, ["C1C"]),
            (sidereon.GnssSystem.GALILEO, ["C1C"]),
            (sidereon.GnssSystem.BEIDOU, ["C2I"]),
        ]
    )
    options = sidereon.RinexSppOptions(
        signal_policy=first_policy,
        corrections=sidereon.SppCorrections(ionosphere=False, troposphere=True),
    )
    epochs = sidereon.spp_inputs_from_rinex_obs(eph, obs, options)
    seed = floats(fixture["seed_m"])

    f_l1 = sidereon.carrier_frequency_hz(
        sidereon.GnssSystem.GPS, sidereon.CarrierBand.L1
    )
    f_l2 = sidereon.carrier_frequency_hz(
        sidereon.GnssSystem.GPS, sidereon.CarrierBand.L2
    )
    f_e5b = sidereon.carrier_frequency_hz(
        sidereon.GnssSystem.GALILEO, sidereon.CarrierBand.E5B
    )
    f_b1i = sig.B1I.frequency_hz
    f_b2i = sig.B2I.frequency_hz
    freqs = {"G": (f_l1, f_l2), "E": (f_l1, f_e5b), "C": (f_b1i, f_b2i)}

    beidou_checked = 0
    for case in fixture["cases"][:12]:
        epoch_in = epochs[case["epoch"]]
        t = epoch_in.t_rx_j2000_s
        whole = int(math.trunc(t))
        receive_epoch = sidereon.RtklibEpoch(whole, t - whole)
        placement = {}
        raw_obs = []
        corrected_obs = []
        used = []
        for row in case["observations"]:
            sat = row["sat"]
            p1, p2 = floats(row["raw"])
            f1, f2 = freqs[sat[0]]
            gamma = (f1 / f2) ** 2
            combined = (p2 - gamma * p1) / (1.0 - gamma)
            code = hex_to_f64(row["code"])
            if sat.startswith("C"):
                corrected = eph.beidou_ionosphere_free_code_at(
                    sat, receive_epoch, p1, p2
                )
                if corrected is not None:
                    assert_bits(corrected, row["code"])
                    beidou_checked += 1
                else:
                    assert not row["used"]
                    corrected = code
            else:
                corrected = combined
                assert_bits(corrected, row["code"])
            placement[sat] = p1
            raw_obs.append(sidereon.SppObservation(sat, combined))
            corrected_obs.append(sidereon.SppObservation(sat, corrected))
            if row["used"]:
                used.append(sat)

        def _cfg(obs_list, ep=epoch_in):
            return sidereon.SppConfig(
                obs_list,
                ep.t_rx_j2000_s,
                ep.t_rx_second_of_day_s,
                ep.day_of_year,
                [seed[0], seed[1], seed[2], 0.0],
                corrections=sidereon.SppCorrections(ionosphere=False, troposphere=True),
                with_geodetic=False,
                troposphere_model=sidereon.TroposphereModel.RTKLIB,
                pseudorange_code=sidereon.PseudorangeCode.IONOSPHERE_FREE,
            )

        corrected_opts = sidereon.SppPlacementOptions(
            placement, beidou_if_bias_corrected=True
        )
        assert corrected_opts.beidou_if_bias_corrected
        assert corrected_opts.pseudoranges_m == placement
        solved = sidereon.solve_with_placement_pseudoranges(
            eph, _cfg(corrected_obs), corrected_opts
        )
        assert_array_bits(solved.position, case["position_m"])
        assert solved.used_sats == used

        uncorrected_opts = sidereon.SppPlacementOptions(
            placement, beidou_if_bias_corrected=False
        )
        normal = sidereon.solve_with_placement_pseudoranges(
            eph, _cfg(raw_obs), uncorrected_opts
        )
        assert normal.used_sats == used
    assert beidou_checked > 0

    with pytest.raises(ValueError):
        sidereon.SppPlacementOptions({"BAD99": 2e7})


def test_plate_motion_catalog_velocities_and_epoch_transforms():
    model = sidereon.PlateMotionModel
    plate_cls = sidereon.TectonicPlate

    assert len(sidereon.ITRF2014_PMM_POLES) == 11
    assert len(sidereon.ITRF2020_PMM_POLES) == 13
    assert len(sidereon.plate_motion_poles(model.ITRF2014_PMM)) == 11
    assert len(sidereon.plate_motion_poles(model.ITRF2020_PMM)) == 13
    assert len(sidereon.plate_motion_poles(model.ITRF2020_PMM_ROTATION_ONLY)) == 13
    assert sidereon.plate_motion_origin_rate_bias(model.ITRF2014_PMM) is None
    assert (
        sidereon.plate_motion_origin_rate_bias(model.ITRF2020_PMM_ROTATION_ONLY) is None
    )
    bias = sidereon.plate_motion_origin_rate_bias(model.ITRF2020_PMM)
    assert bias is not None
    np.testing.assert_array_equal(
        bias.translation_mm_per_year.view(np.uint64),
        sidereon.ITRF2020_PMM_ORIGIN_RATE_BIAS.translation_mm_per_year.view(np.uint64),
    )
    assert bias.translation_sigma_mm_per_year.shape == (3,)
    assert bias.translation_m_per_year.shape == (3,)
    assert bias.provenance

    assert plate_cls.from_name("ANTA") == plate_cls.ANTARCTICA
    assert plate_cls.from_name("Australia") == plate_cls.AUSTRALIA
    assert plate_cls.from_name("NO_SUCH_PLATE") is None
    assert plate_cls.AUSTRALIA.code == "AUST"
    assert plate_cls.AUSTRALIA.name == "Australia"
    assert model.ITRF2014_PMM.reference_frame == sidereon.TerrestrialFrame.ITRF2014
    assert model.ITRF2020_PMM.reference_frame == sidereon.TerrestrialFrame.ITRF2020
    assert model.ITRF2020_PMM.provenance

    assert sidereon.plate_rotation_pole(plate_cls.CARIBBEAN, model.ITRF2014_PMM) is None
    pole = sidereon.plate_rotation_pole(plate_cls.AUSTRALIA, model.ITRF2020_PMM)
    assert pole is not None
    assert pole.plate == plate_cls.AUSTRALIA
    assert pole.model == model.ITRF2020_PMM
    assert pole.site_count > 0
    assert pole.angular_rate_deg_per_myr > 0.0
    assert pole.omega_mas_per_year.shape == (3,)
    assert pole.omega_rad_per_year.shape == (3,)
    assert pole.helmert_rates().rotation_mas_per_year.shape == (3,)

    # Same-frame transform_between_epochs matches PROJ fixture bits.
    cases = load("frame_catalog/plate_motion_proj.json")["cases"]
    model_map = {
        "ITRF2014-PMM": (model.ITRF2014_PMM, sidereon.TerrestrialFrame.ITRF2014),
        "ITRF2020-PMM": (model.ITRF2020_PMM, sidereon.TerrestrialFrame.ITRF2020),
        "ITRF2020-PMM-rotation-only": (
            model.ITRF2020_PMM_ROTATION_ONLY,
            sidereon.TerrestrialFrame.ITRF2020,
        ),
    }
    for case in cases[:6]:
        m, frame = model_map[case["model"]]
        plate = plate_cls.from_name(case["plate"])
        pos = np.array(floats(case["input_bits"]))
        dt = case["to_epoch_year"] - case["from_epoch_year"]
        vel = sidereon.plate_velocity(pos, plate, m)
        enu = sidereon.plate_velocity_enu(pos, plate, m)
        disp = sidereon.plate_displacement(
            pos, plate, m, case["from_epoch_year"], case["to_epoch_year"]
        )
        np.testing.assert_allclose(np.linalg.norm(enu), np.linalg.norm(vel), rtol=1e-14)
        np.testing.assert_allclose(disp, vel * dt, rtol=1e-13, atol=1e-15)
        state = sidereon.transform_between_epochs(
            pos,
            frame,
            case["from_epoch_year"],
            frame,
            case["to_epoch_year"],
            plate,
            m,
        )
        assert_array_bits(state.position_m, case["output_bits"])
        assert state.velocity_m_per_year is not None
        vel_target = sidereon.plate_velocity(state.position_m, plate, m)
        np.testing.assert_array_equal(
            state.velocity_m_per_year.view(np.uint64), vel_target.view(np.uint64)
        )

    cross = sidereon.transform_between_epochs(
        np.array([4_075_580.0, 931_854.0, 4_801_568.0]),
        sidereon.TerrestrialFrame.ITRF2014,
        2010.0,
        sidereon.TerrestrialFrame.ITRF2020,
        2025.0,
        plate_cls.EURASIA,
        model.ITRF2020_PMM,
    )
    assert cross.position_m.shape == (3,)
    assert np.all(np.isfinite(cross.position_m))

    with pytest.raises(ValueError):
        sidereon.plate_velocity(
            np.array([4_075_580.0, 931_854.0, 4_801_568.0]),
            plate_cls.CARIBBEAN,
            model.ITRF2014_PMM,
        )
    with pytest.raises(ValueError):
        sidereon.plate_displacement(
            np.array([float("nan"), 0.0, 0.0]),
            plate_cls.EURASIA,
            model.ITRF2020_PMM,
            2010.0,
            2020.0,
        )


def test_igs_erp_restoration_conversions_and_errors():
    jpl = sidereon.IgsErpFile.parse_bytes(
        (FIXTURES / "igs_erp/made_up_ut1r_10007.erp").read_bytes()
    )
    assert jpl.has_zonal_tides_removed
    assert jpl.header.ut1_convention == sidereon.ErpUt1Convention.UT1R_MINUS_UTC
    assert jpl.header.lod_convention == sidereon.ErpLodConvention.LODR
    assert jpl.records[0].correlations is not None

    # Default policy refuses regularized UT1R/LODR series with typed detail.
    for action in (
        lambda: jpl.evaluate_at_utc_mjd(51245.0),
        lambda: jpl.to_iers2010_eop_samples(),
        lambda: jpl.to_iers2010_provider(),
    ):
        with pytest.raises(sidereon.ErpError) as err:
            action()
        assert err.value.detail["kind"] == "zonal_tides_removed"
        assert err.value.detail["ut1"] == sidereon.ErpUt1Convention.UT1R_MINUS_UTC
        assert err.value.detail["lod"] == sidereon.ErpLodConvention.LODR

    restored = jpl.restore_zonal_tides()
    assert not restored.has_zonal_tides_removed
    assert restored.header.ut1_convention == sidereon.ErpUt1Convention.UT1_MINUS_UTC
    assert restored.header.lod_convention == sidereon.ErpLodConvention.LOD
    val_restored = restored.evaluate_at_utc_mjd(51245.5)
    val_policy = jpl.evaluate_at_utc_mjd(
        51245.5,
        options=sidereon.ErpEvalOptions(
            zonal_tide_policy=sidereon.ErpZonalTidePolicy.RESTORE_IERS2010
        ),
    )
    assert val_policy.zonal_tides_restored
    assert bits(val_restored.ut1_minus_utc_s) == bits(val_policy.ut1_minus_utc_s)
    assert bits(val_restored.lod_s_d) == bits(val_policy.lod_s_d)

    samples = jpl.to_iers2010_eop_samples(sidereon.ErpZonalTidePolicy.RESTORE_IERS2010)
    assert len(samples) == len(jpl.records) - 1
    assert samples[0].mjd_utc == 51245
    # The file has no celestial pole columns.
    assert samples[0].dx_arcsec is None and samples[0].dy_arcsec is None
    provider = jpl.to_iers2010_provider(sidereon.ErpZonalTidePolicy.RESTORE_IERS2010)
    with pytest.raises(sidereon.SolveError, match="dx_arcsec, dy_arcsec: missing"):
        provider.orientation_at_utc_mjd(51245, 43_200.0)
    zero = sidereon.MissingFieldPolicy.ZERO
    zeroed = jpl.to_iers2010_eop_samples(
        sidereon.ErpZonalTidePolicy.RESTORE_IERS2010, missing_celestial_pole=zero
    )
    assert (zeroed[0].dx_arcsec, zeroed[0].dy_arcsec) == (0.0, 0.0)
    provider = jpl.to_iers2010_provider(
        sidereon.ErpZonalTidePolicy.RESTORE_IERS2010, missing_celestial_pole=zero
    )
    orient = provider.orientation_at_utc_mjd(51245, 43_200.0)
    assert orient.gcrf_to_itrf_matrix().shape == (3, 3)

    pm_samples = jpl.to_polar_motion_samples()
    assert len(pm_samples) == len(jpl.records)
    pm_provider = sidereon.PolarMotionSeriesEarthOrientationProvider(pm_samples)
    assert (
        pm_provider.orientation_at_tdb_seconds(pm_samples[1].epoch_tdb_seconds)
        is not None
    )

    igs = sidereon.IgsErpFile.parse(
        (FIXTURES / "igs_erp/IGS0OPSFIN_20240350000_07D_01D_ERP.ERP").read_text()
    )
    assert not igs.has_zonal_tides_removed
    assert len(igs.to_iers2010_eop_samples()) == len(igs.records) - 1
    assert (
        igs.to_iers2010_provider(missing_celestial_pole=zero).orientation_at_utc_mjd(
            60345, 43_200.0
        )
        is not None
    )

    with pytest.raises(sidereon.ErpError) as empty_err:
        sidereon.IgsErpFile.parse("")
    assert empty_err.value.detail["kind"] == "empty_input"

    with pytest.raises(sidereon.ErpError) as utf8_err:
        sidereon.IgsErpFile.parse_bytes(b"\xff\xfe")
    assert utf8_err.value.detail["kind"] == "invalid_utf8"

    with pytest.raises(sidereon.ErpError) as oob_err:
        igs.evaluate_at_utc_mjd(
            50000.0,
            options=sidereon.ErpEvalOptions(
                out_of_range_policy=sidereon.ErpOutOfRangePolicy.STRICT
            ),
        )
    assert oob_err.value.detail["kind"] == "out_of_coverage"
    assert oob_err.value.detail["requested_mjd"] == 50000.0

    with pytest.raises(sidereon.ErpError) as bad_err:
        sidereon.IgsErpFile.parse(
            "version 2\n"
            "  MJD Xpole Ypole UT1-UTC LOD\n"
            '      10**-6" 10**-6" .1us .1us/d\n'
            "60344.50 bad 225125 31770 -29\n"
        )
    assert bad_err.value.detail["kind"] in ("malformed_line", "malformed_field")


def test_gnss_almanac_construction_health_rollover_and_errors():
    assert sidereon.resolve_week_rollover(0, 2047, 1024) == 2048
    assert sidereon.resolve_week_rollover(1023, 2048, 1024) == 2047
    assert sidereon.resolve_week_rollover(402, 2450, 1024) == 2450
    assert sidereon.resolve_week_rollover(2450, 2000, 1024) == 2450

    gps_ok = sidereon.GpsAlmanacHealth.decode(0x00)
    assert gps_ok.all_ok and not gps_ok.satellite_absent and gps_ok.raw == 0
    gps_absent = sidereon.GpsAlmanacHealth.decode(0x3F)
    assert not gps_absent.all_ok and gps_absent.satellite_absent

    qzss_ok = sidereon.QzssAlmanacHealth.decode(0x00)
    assert qzss_ok.l1ca_healthy and qzss_ok.l2c_healthy and qzss_ok.l5_healthy
    qzss_off = sidereon.QzssAlmanacHealth.decode(0x1F)
    assert not qzss_off.l1ca_healthy and not qzss_off.l5_healthy

    qzss_opts = sidereon.AlmanacParseOptions(
        default_system=sidereon.GnssSystem.QZSS, auto_detect_qzss_prns=True
    )
    qzss_alm = sidereon.GnssAlmanac.parse_yuma(
        (FIXTURES / "gnss_almanac/qzss_q2024155.alm").read_bytes(),
        2317,
        options=qzss_opts,
    )
    assert qzss_alm.records
    q_rec = qzss_alm.records[0]
    assert q_rec.qzss_health() is not None
    assert q_rec.gps_health() is None
    assert q_rec.health_status() in (
        sidereon.AlmanacHealth.HEALTHY,
        sidereon.AlmanacHealth.PARTIALLY_HEALTHY,
        sidereon.AlmanacHealth.UNHEALTHY,
    )

    combined_alm = sidereon.GnssAlmanac.parse_yuma(
        (FIXTURES / "gnss_almanac/qzss_qg2024155.alm").read_bytes(), 2317
    )
    g_rec = combined_alm.record("G02")
    assert g_rec is not None and g_rec.gps_health() is not None

    constructed_rec = sidereon.AlmanacRecord(
        "G01",
        2450,
        405_504.0,
        health=0,
        svn=63,
        ura=0,
        satellite_config=1,
        eccentricity=0.005,
        inclination_rad=0.96,
        omega_dot_rad_s=-8.0e-9,
        sqrt_a_m_sqrt=5153.6,
        omega0_rad=1.2,
        argument_of_perigee_rad=0.4,
        mean_anomaly_rad=0.8,
        af0_s=1.0e-5,
        af1_s_s=1.0e-11,
    )
    assert constructed_rec.is_all_signals_healthy()
    assert constructed_rec.health_status() == sidereon.AlmanacHealth.HEALTHY
    toa = constructed_rec.toa_instant()
    state = constructed_rec.satellite_state_at(toa)
    pos = constructed_rec.position_ecef_at(toa)
    np.testing.assert_array_equal(
        pos.view(np.uint64), state.position_ecef_m.view(np.uint64)
    )

    almanac = sidereon.GnssAlmanac(
        sidereon.AlmanacFormat.YUMA, [constructed_rec], title="SYNTHETIC.ALM"
    )
    assert almanac.format == sidereon.AlmanacFormat.YUMA
    assert almanac.title == "SYNTHETIC.ALM"
    yuma_text = almanac.to_yuma(
        options=sidereon.AlmanacWriteOptions(week_modulo_1024=False)
    )
    reparsed = sidereon.GnssAlmanac.parse_yuma(yuma_text, toa)
    assert reparsed.record("G01").week == 2450
    sem_text = almanac.to_sem("SYNTHETIC.ALM")
    assert sidereon.GnssAlmanac.parse_sem(sem_text, 2450).record("G01").week == 2450

    with pytest.raises(sidereon.AlmanacError) as empty_err:
        sidereon.GnssAlmanac.parse_yuma("", 2450)
    assert empty_err.value.detail["kind"] == "empty_input"

    with pytest.raises(sidereon.AlmanacError) as utf8_err:
        sidereon.GnssAlmanac.parse_sem(b"\xff\xfe", 2450)
    assert utf8_err.value.detail["kind"] == "invalid_utf8"

    with pytest.raises(sidereon.AlmanacError) as orbit_err:
        sidereon.AlmanacRecord("G01", 2450, float("nan"))
    assert orbit_err.value.detail["kind"] == "invalid_orbit"

    pre_gps = sidereon.ClockInstant.from_nanos(
        sidereon.TimeScale.GPST, -900_000_000 * 1_000_000_000
    )
    with pytest.raises(sidereon.AlmanacError) as ref_err:
        sidereon.GnssAlmanac.parse_yuma(yuma_text, pre_gps)
    assert ref_err.value.detail["kind"] == "invalid_reference_time"

    with pytest.raises(sidereon.AlmanacError) as sem_err:
        sidereon.GnssAlmanac(sidereon.AlmanacFormat.SEM, []).to_sem("EMPTY.ALM")
    assert sem_err.value.detail["kind"] == "invalid_sem_write"


def test_geodesic_polygon_with_holes_and_ellipsoid_errors():
    outer = [(0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (10.0, 0.0)]
    hole = [(2.0, 2.0), (2.0, 8.0), (8.0, 8.0), (8.0, 2.0)]
    outer_res = sidereon.geodesic_polygon_area_perimeter(outer)
    hole_res = sidereon.geodesic_polygon_area_perimeter(hole)
    holed = sidereon.geodesic_polygon_with_holes_area_perimeter(outer, [hole])
    assert holed.hole_count == 1
    assert bits(holed.exterior_area_m2) == bits(outer_res.area_m2)
    assert bits(holed.holes_area_m2) == bits(hole_res.area_m2)
    assert bits(holed.area_m2) == bits(outer_res.area_m2 - hole_res.area_m2)
    assert math.isclose(
        holed.perimeter_m, outer_res.perimeter_m + hole_res.perimeter_m, rel_tol=1e-15
    )

    grs80 = sidereon.GeodesicEllipsoid.grs80()
    holed_grs80 = grs80.polygon_with_holes_area_perimeter(
        outer,
        [hole],
        options=sidereon.GeodesicPolygonOptions(reverse=True, signed=False),
    )
    assert holed_grs80.hole_count == 1 and holed_grs80.area_m2 > 0.0

    sphere = sidereon.GeodesicEllipsoid.sphere(6_371_000.0)
    direct = sphere.direct(0.0, 0.0, 90.0, 100_000.0)
    assert math.isclose(direct.s12_m, 100_000.0, rel_tol=1e-12)

    with pytest.raises(sidereon.GeodesicError):
        sidereon.GeodesicEllipsoid(0.0, 0.0)


def test_eop_time_scales_interpolation_polar_motion_and_errors():
    root = FIXTURES / "eop"
    table = sidereon.parse_finals2000a(
        (root / "finals2000A_all_excerpt.txt").read_bytes()
    )
    leaps = sidereon.parse_leap_seconds_list(
        (root / "iers_leap-seconds.list").read_bytes()
    )
    opts = sidereon.FinalsConversionOptions(include_predictions=False)
    tables = table.to_time_tables(leaps, options=opts)

    inst = sidereon.Instant.from_utc(2016, 12, 30, 6, 0, 0.0)
    scales_inst = inst.time_scales_with_tables(tables)
    scales_direct = tables.from_scale(sidereon.TimeScale.UTC, 2016, 12, 30, 6, 0, 0.0)
    assert scales_inst.tt_jd_split == scales_direct.tt_jd_split
    assert scales_inst.ut1_jd_split == scales_direct.ut1_jd_split
    assert bits(scales_inst.gast_radians()) == bits(scales_direct.gast_radians())

    before, after = table.bracket_iers2010_samples(57753, options=opts)
    ut1_a, pm_a = sidereon.Iau2006Rotation.interpolate_eop_utc(
        [2457753.5, 0.5], before, after
    )
    ut1_b, pm_b = sidereon.Iau2006Rotation.interpolate_eop_utc_with_leap_seconds(
        [2457753.5, 0.5], before, after, leaps
    )
    assert bits(ut1_a) == bits(ut1_b)
    assert bits(pm_a.xp_rad) == bits(pm_b.xp_rad)
    assert bits(pm_a.yp_rad) == bits(pm_b.yp_rad)

    pm_provider = table.to_polar_motion_provider(leaps, options=opts)
    pm_samples = table.to_polar_motion_samples(leaps, options=opts)
    manual_provider = sidereon.PolarMotionSeriesEarthOrientationProvider(
        pm_samples
    ).with_time_tables(tables)
    tdb_s = pm_samples[1].epoch_tdb_seconds
    o_a = pm_provider.orientation_at_tdb_seconds(tdb_s)
    o_b = manual_provider.orientation_at_tdb_seconds(tdb_s)
    np.testing.assert_array_equal(
        o_a.gcrf_to_itrf_matrix().view(np.uint64),
        o_b.gcrf_to_itrf_matrix().view(np.uint64),
    )
    ctx = sidereon.PropagationContext().with_polar_motion_provider(pm_provider)
    assert ctx.ut1_departure() is None

    expired = sidereon.parse_leap_seconds_list(
        (root / "nist_leap-seconds_expired.list").read_bytes()
    )
    assert expired.expires_mjd is not None
    assert expired.is_expired_at_mjd(expired.expires_mjd + 10)
    assert expired.expiration_status_at_mjd(expired.expires_mjd + 10).days_expired == 10

    with pytest.raises(sidereon.EopFileError) as empty_err:
        sidereon.parse_finals2000a(b"")
    assert empty_err.value.detail["kind"] == "empty"

    with pytest.raises(sidereon.EopFileError) as utf8_err:
        sidereon.parse_eop_20_c04(b"\xff\xfe")
    assert utf8_err.value.detail["kind"] == "not_utf8"

    with pytest.raises(sidereon.EopFileError) as csum_err:
        sidereon.parse_leap_seconds_list(b"2272060800\t10\n")
    assert csum_err.value.detail["kind"] == "missing_checksum"

    raw_leaps = (root / "iers_leap-seconds.list").read_bytes()
    tampered = raw_leaps.replace(b"#h\t", b"#h\t00000000 ", 1)
    if tampered == raw_leaps:
        tampered = raw_leaps.replace(b"#h ", b"#h 00000000 ", 1)
    with pytest.raises(sidereon.EopFileError) as mismatch_err:
        sidereon.parse_leap_seconds_list(tampered)
    assert mismatch_err.value.detail["kind"] in ("checksum_mismatch", "malformed_line")


def test_eckstein_hechler_mean_and_osculating_published_terms():
    gravity = sidereon.ZonalHarmonics.earth()
    mean = sidereon.CircularElements(
        7078.137, 0.0008, 0.0018, math.radians(30.0), 0.5, 0.3
    )
    prop = sidereon.EcksteinHechlerPropagator.from_mean_elements(
        0.0, mean, gravity, terms=sidereon.EcksteinHechlerTerms.PUBLISHED
    )
    assert prop.terms == sidereon.EcksteinHechlerTerms.PUBLISHED

    state0 = prop.propagate(0.0)
    np.testing.assert_allclose(
        state0.position_km,
        [5.068_788_815_706_584e3, 4.809_657_260_505_683e3, 1.033_190_567_523_701e3],
        atol=5e-8,
        rtol=0.0,
    )
    state10 = prop.propagate(864_000.0)
    np.testing.assert_allclose(
        state10.position_km,
        [4.208_315_307_420_728e3, 4.486_463_209_531_304e3, 3.476_206_934_579_042e3],
        atol=5e-8,
        rtol=0.0,
    )

    osc0 = sidereon.eckstein_hechler_osculating_elements_with_terms(
        mean, gravity, sidereon.EcksteinHechlerTerms.PUBLISHED
    )
    osc_pos, osc_vel = osc0.to_cartesian(gravity.mu_km3_s2)
    osc_state = sidereon.CartesianState(0.0, osc_pos, osc_vel)
    conv_opts = sidereon.MeanConversionOptions(1.0e-13, 100)
    recovered = sidereon.eckstein_hechler_mean_elements_with_terms(
        osc_state, gravity, conv_opts, sidereon.EcksteinHechlerTerms.PUBLISHED
    )
    assert abs(recovered.elements.a_km - mean.a_km) < 1e-9
    d_lat = abs(
        recovered.elements.mean_latitude_argument_rad - mean.mean_latitude_argument_rad
    )
    assert d_lat < 1e-12

    orekit_explicit = sidereon.eckstein_hechler_mean_elements_with_terms(
        osc_state, gravity, conv_opts, sidereon.EcksteinHechlerTerms.OREKIT
    )
    default = sidereon.eckstein_hechler_mean_elements(osc_state, gravity, conv_opts)
    assert bits(recovered.elements.mean_latitude_argument_rad) == bits(
        default.elements.mean_latitude_argument_rad
    )
    assert bits(orekit_explicit.elements.mean_latitude_argument_rad) != bits(
        default.elements.mean_latitude_argument_rad
    )

    from_osc = sidereon.EcksteinHechlerPropagator(
        osc_state, gravity, conv_opts, terms=sidereon.EcksteinHechlerTerms.PUBLISHED
    )
    assert from_osc.terms == sidereon.EcksteinHechlerTerms.PUBLISHED
    np.testing.assert_allclose(
        from_osc.propagate(864_000.0).position_km, state10.position_km, atol=1e-7
    )


def test_tca_catalog_screening_options_and_satellite_errors():
    document = load("skyfield_catalog_tca.json")
    data = (FIXTURES / document["catalog"]).read_text()
    valid_entries = [
        sidereon.TcaCatalogEntry.from_tle(named.name, named.tle)
        for named in sidereon.parse_tle_file(
            data, opsmode=sidereon.OpsMode.IMPROVED
        ).satellites
    ]
    start_jd = floats(document["start"])
    end_jd = floats(document["end"])

    opts = sidereon.TcaCatalogScreeningOptions(
        coarse_step_seconds=60.0,
        time_tolerance_seconds=0.01,
        max_grid_memory_bytes=65_536,
    )
    assert opts.coarse_step_seconds == 60.0
    assert opts.time_tolerance_seconds == 0.01
    assert opts.max_grid_memory_bytes == 65_536
    serial = sidereon.screen_tca_catalog_serial(
        valid_entries, start_jd, end_jd, document["threshold_km"], options=opts
    )
    parallel = sidereon.screen_tca_catalog_parallel(
        valid_entries, start_jd, end_jd, document["threshold_km"], options=opts
    )
    assert serial.stats.time_tiles >= 1
    assert len(serial.hits) == len(parallel.hits)
    for a, b in zip(serial.hits, parallel.hits, strict=True):
        assert (a.primary_index, a.secondary_index) == (
            b.primary_index,
            b.secondary_index,
        )
        assert bits(a.candidate.miss_distance_km) == bits(b.candidate.miss_distance_km)

    # Append a fast-decaying satellite entry; valid hits still succeed.
    decaying_elements = sidereon.TleElements(
        "99999",
        "U",
        "24001A",
        20,
        1.0,
        0.0,
        0.0,
        None,
        0.5,
        None,
        0,
        1,
        51.6,
        0.0,
        0.001,
        0.0,
        0.0,
        16.4,
        1,
    ).to_element_set()
    bad_entry = sidereon.TcaCatalogEntry("DECAYED_SAT", decaying_elements)
    with_bad = sidereon.screen_tca_catalog_serial(
        [*valid_entries, bad_entry],
        start_jd,
        end_jd,
        document["threshold_km"],
    )
    assert len(with_bad.errors) == 1
    err = with_bad.errors[0]
    assert err.index == len(valid_entries)
    assert err.name == "DECAYED_SAT"
    assert err.kind == "sgp4"
    assert err.code is not None
    assert err.message
    assert len(with_bad.hits) == len(document["hits"])


def test_relpos_hydrostatic_troposphere_toggle_in_solve():
    data = load("rtk/relpos/wtzz_static.json")

    def _epoch_time(parts):
        return sidereon.RtklibEpoch(parts[0] - 946_728_000, hex_to_f64(parts[1]))

    def _obs(row, states, i):
        system, prn = sidereon.rtklib_satellite_system(row["sat"])
        receiver = (
            sidereon.RelposReceiver.ROVER
            if row["rcv"] == 1
            else sidereon.RelposReceiver.BASE
        )
        pad = [0] * (3 - len(row["code"]))
        return sidereon.RelposObservation(
            system,
            prn,
            receiver,
            _epoch_time(row["time"]),
            codes=row["code"] + pad,
            lli=row["lli"] + pad,
            frequency_hz=list(floats(row["freq"])) + pad,
            carrier_phase_cycles=list(floats(row["L"])) + pad,
            pseudorange_m=list(floats(row["P"])) + pad,
            satellite_position_m=list(floats(states["rs"][i][:3])),
            satellite_clock_s=hex_to_f64(states["dts"][i]),
            ephemeris_variance_m2=hex_to_f64(states["var"][i]),
            satellite_health=states["svh"][i],
        )

    def _make_epoch(record):
        spp = record["spp"]
        azel = list(floats(spp["azel"]))
        fix = sidereon.RelposRoverFix(
            bool(spp["result"]),
            _epoch_time(spp["time"]),
            list(floats(spp["rr"][:3])),
            status=sidereon.RelposStatus.from_rtklib_code(spp["status"]),
            satellites=spp["ns"],
            ratio=struct.unpack(">f", bytes.fromhex(spp["ratio"]))[0],
            azimuth_elevation_rad=list(zip(azel[::2], azel[1::2], strict=True)),
        )
        return sidereon.RelposEpoch(
            [_obs(r, record["satposs"], i) for i, r in enumerate(record["obs"])],
            fix,
        )

    def _make_opts(hydrostatic):
        return sidereon.RelposOptions(
            mode=sidereon.RelposMode.STATIC,
            dynamics=False,
            frequencies=1,
            systems=[sidereon.GnssSystem.GPS],
            beidou_ambiguities=False,
            glonass_ambiguity_mode=sidereon.RelposGlonassAmbiguityMode.OFF,
            ambiguity_mode=sidereon.RelposAmbiguityMode.FIX_AND_HOLD,
            base_ecef_m=[4075580.3566, 931854.0647, 4801568.3343],
            elevation_mask_rad=math.radians(10.0),
            solid_earth_tide=False,
            hydrostatic_troposphere=hydrostatic,
            antenna_offset_enu_m=[
                [list(floats(v)) for v in rows[:3]] for rows in data["antenna_offset"]
            ],
            antenna_delta_enu_m=[list(floats(v)) for v in data["antenna_delta"]],
        )

    epochs = [_make_epoch(rec) for rec in data["epochs"][:6]]
    with_trop = sidereon.RtklibRelpos(_make_opts(True))
    without_trop = sidereon.RtklibRelpos(_make_opts(False))
    differs = False
    for epoch, rec in zip(epochs, data["epochs"][:6], strict=True):
        assert with_trop.update(epoch) is bool(rec["result"])
        assert without_trop.update(epoch) is bool(rec["result"])
        assert_array_bits(with_trop.position_ecef_m, rec["rr"])
        assert np.all(np.isfinite(without_trop.position_ecef_m))
        if not np.array_equal(
            np.asarray(with_trop.position_ecef_m, dtype=np.float64).view(np.uint64),
            np.asarray(without_trop.position_ecef_m, dtype=np.float64).view(np.uint64),
        ):
            differs = True
    assert differs


def test_troposphere_jan1_matches_exact_gpst_instant_bits():
    el = math.radians(3.0)
    # Exact Instant::from_nanos(TimeScale::Gpst, ...) outputs on 2020-01-01.
    cases = (
        (
            sidereon.Instant.from_utc(2020, 1, 1, 2, 46, 23.0).unix_micros,
            -0.75,
            424.0,
            "402d350ab7160a19",
        ),
        (
            sidereon.Instant.from_utc(2020, 1, 1, 8, 20, 14.0).unix_micros,
            math.radians(-75.0),
            0.0,
            "402d5237840785e5",
        ),
        (
            sidereon.Instant.from_utc(2020, 1, 1, 6, 14, 8.0).unix_micros,
            math.radians(-65.0),
            0.0,
            "402d48ff9b6c5437",
        ),
    )
    for utc_us, lat_rad, height_m, expected_dry_hex in cases:
        dry, wet = sidereon.tropo_mapping_factors(el, lat_rad, height_m, utc_us)
        assert_bits(dry, expected_dry_hex)
        assert math.isfinite(wet)
        met = sidereon.Met.standard(height_m, 0.5)
        zhd, zwd = sidereon.tropo_zenith_delay(
            lat_rad,
            height_m,
            met.pressure_hpa,
            met.temperature_k,
            met.relative_humidity,
        )
        slant = sidereon.tropo_slant_delay(
            el,
            lat_rad,
            0.0,
            height_m,
            met.pressure_hpa,
            met.temperature_k,
            met.relative_humidity,
            utc_us,
        )
        assert bits(slant) == bits(zhd * dry + zwd * wet)

    # Leap-second boundary (2016-12-31 23:59:59.999999 UTC -> 2017-01-01 00:00:00 UTC)
    # and pre-1972 rubber-second fallback remain finite and well-defined.
    before_leap = sidereon.Instant.from_utc(2017, 1, 1, 0, 0, 0.0).unix_micros - 1
    after_leap = sidereon.Instant.from_utc(2017, 1, 1, 0, 0, 0.0).unix_micros
    dry_before, _ = sidereon.tropo_mapping_factors(el, -0.75, 424.0, before_leap)
    dry_after, _ = sidereon.tropo_mapping_factors(el, -0.75, 424.0, after_leap)
    assert math.isfinite(dry_before) and math.isfinite(dry_after)
    assert bits(dry_before) != bits(dry_after)

    pre_1972 = sidereon.Instant.from_utc(1965, 3, 10, 11, 59, 10.0).unix_micros
    pre_dry, pre_wet = sidereon.tropo_mapping_factors(el, -0.75, 424.0, pre_1972)
    assert math.isfinite(pre_dry) and math.isfinite(pre_wet)


def test_data_datetime_inputs_convert_non_utc_offsets_to_utc():
    pacific = dt.timezone(dt.timedelta(hours=-8))
    # 2026-08-03 20:00-08:00 == 2026-08-04 04:00 UTC (crosses UTC midnight).
    pacific_dt = dt.datetime(2026, 8, 3, 20, 0, 0, tzinfo=pacific)
    utc_dt = dt.datetime(2026, 8, 4, 4, 0, 0, tzinfo=dt.timezone.utc)
    naive_utc_dt = dt.datetime(2026, 8, 4, 4, 0, 0)
    utc_date = dt.date(2026, 8, 4)

    published = sidereon.data.PublishedProduct(
        date=dt.date(2026, 8, 4),
        issue="0000",
        filename="IGS0OPSULT_20262160000_02D_15M_ORB.SP3",
    )
    assert sidereon.data.published_issue_age(published, pacific_dt) == dt.timedelta(
        hours=4
    )
    assert sidereon.data.published_issue_age(
        published, pacific_dt
    ) == sidereon.data.published_issue_age(published, utc_dt)
    assert sidereon.data.published_issue_age(
        published, naive_utc_dt
    ) == sidereon.data.published_issue_age(published, utc_dt)

    assert sidereon.data.next_issue_due(
        "igs_ult", "sp3", pacific_dt
    ) == sidereon.data.next_issue_due("igs_ult", "sp3", utc_dt)

    ultra_pacific = sidereon.data.ops_ultra_sp3("igs_ult", pacific_dt)
    ultra_utc = sidereon.data.ops_ultra_sp3("igs_ult", utc_dt)
    assert ultra_pacific == ultra_utc
    assert ultra_pacific.date == utc_date
    assert ultra_pacific.issue == "0000"

    ultra_explicit = sidereon.data.ops_ultra_sp3("igs_ult", pacific_dt, issue="0600")
    assert ultra_explicit == sidereon.data.ops_ultra_sp3(
        "igs_ult", utc_date, issue="0600"
    )
    assert ultra_explicit.date == utc_date

    assert sidereon.data._gim_date_candidates(
        "cod_rap", pacific_dt, 2
    ) == sidereon.data._gim_date_candidates("cod_rap", utc_date, 2)
    assert sidereon.data._sp3_candidates(
        "igs", pacific_dt, None
    ) == sidereon.data._sp3_candidates("igs", utc_date, None)
    assert sidereon.data._sp3_candidates(
        "igs_ult", pacific_dt, None
    ) == sidereon.data._sp3_candidates("igs_ult", utc_dt, None)

    # Saturday 2026-08-01 20:00-08:00 == Sunday 2026-08-02 04:00 UTC (week rollover).
    sat_pacific = dt.datetime(2026, 8, 1, 20, 0, 0, tzinfo=pacific)
    sun_utc_date = dt.date(2026, 8, 2)
    assert sidereon.data.gps_week(sat_pacific) == sidereon.data.gps_week(sun_utc_date)
    assert (
        sidereon.data.gps_week(sat_pacific)
        == sidereon.data.gps_week(dt.date(2026, 8, 1)) + 1
    )
    assert sidereon.data.day_of_year(pacific_dt) == sidereon.data.day_of_year(utc_date)

    assert sidereon.data.default_sample_for_date(
        "igs", "sp3", pacific_dt
    ) == sidereon.data.default_sample_for_date("igs", "sp3", utc_date)
    assert sidereon.data.supported_samples(
        "igs", "sp3", pacific_dt
    ) == sidereon.data.supported_samples("igs", "sp3", utc_date)
    assert sidereon.data.sp3_content_start_convention(
        "igs_ult", pacific_dt, issue="0000"
    ) == sidereon.data.sp3_content_start_convention("igs_ult", utc_date, issue="0000")
    assert sidereon.data.Product("igs", "sp3", pacific_dt, "15M").date == utc_date
    assert sidereon.data.product("igs", "sp3", pacific_dt) == sidereon.data.product(
        "igs", "sp3", utc_date
    )
    assert sidereon.data.mgex_sp3("cod", pacific_dt) == sidereon.data.mgex_sp3(
        "cod", utc_date
    )
    assert sidereon.data.mgex_ionex("cod", pacific_dt) == sidereon.data.mgex_ionex(
        "cod", utc_date
    )
    assert sidereon.data.rapid_ionex(pacific_dt) == sidereon.data.rapid_ionex(utc_date)
    assert sidereon.data.predicted_ionex(
        "cod_prd1", pacific_dt
    ) == sidereon.data.predicted_ionex("cod_prd1", utc_date)
    assert sidereon.data.predicted_ionex_line_candidates(
        pacific_dt
    ) == sidereon.data.predicted_ionex_line_candidates(utc_date)
    assert sidereon.data.publication_listing_urls(
        "igs_ult", "sp3", pacific_dt
    ) == sidereon.data.publication_listing_urls("igs_ult", "sp3", utc_date)
    assert sidereon.data.canonical_filename(
        "igs", "sp3", pacific_dt
    ) == sidereon.data.canonical_filename("igs", "sp3", utc_date)
    assert sidereon.data.archive_url(
        "igs", "sp3", pacific_dt
    ) == sidereon.data.archive_url("igs", "sp3", utc_date)
    assert sidereon.ntrip._default_week_of(
        pacific_dt
    ) == sidereon.ntrip._default_week_of(utc_dt)
    assert sidereon.ntrip._default_week_of(
        naive_utc_dt
    ) == sidereon.ntrip._default_week_of(utc_dt)


def test_beidou_group_delays_reject_non_finite_and_meter_overflow():
    sig = sidereon.BeidouSppSignal
    for tgd1, tgd2, field in (
        (float("nan"), 0.0, "tgd1_s"),
        (float("inf"), 0.0, "tgd1_s"),
        (0.0, float("nan"), "tgd2_s"),
        (0.0, float("-inf"), "tgd2_s"),
    ):
        with pytest.raises(ValueError) as err:
            sidereon.BroadcastGroupDelays.beidou(tgd1, tgd2)
        assert err.value.detail["kind"] == "invalid_input"
        assert err.value.detail["field"] == field

    overflow = sidereon.BroadcastGroupDelays.beidou(1.0e305, 0.0)
    with pytest.raises(ValueError) as err:
        overflow.beidou_code_delay_m(sig.B1I)
    assert err.value.detail["kind"] == "invalid_input"
    assert err.value.detail["field"] == "delay_m"
    assert overflow.beidou_code_delay_m(sig.B2I) == 0.0
    assert overflow.beidou_code_delay_m(sig.B3I) == 0.0
    assert overflow.beidou_ionosphere_free_delay_m(sig.B1I, sig.B2I) is None

    extreme = sidereon.BroadcastGroupDelays.beidou(5.0e299, 5.0e299)
    expected_m = 5.0e299 * 299_792_458.0
    assert bits(extreme.beidou_code_delay_m(sig.B1I)) == bits(expected_m)
    assert bits(extreme.beidou_ionosphere_free_delay_m(sig.B1I, sig.B2I)) == bits(
        expected_m
    )


def test_zero_column_linear_and_qp_reject_row_mismatch():
    empty_3x0 = np.empty((3, 0), dtype=np.float64)
    wrong_b = np.zeros(2, dtype=np.float64)
    for solver in (sidereon.lsq_linear_bvls, sidereon.nnls):
        with pytest.raises(ValueError) as err:
            solver(empty_3x0, wrong_b)
        assert err.value.detail["kind"] == "invalid_argument"
        assert err.value.detail["argument"] == "b"

    valid_b = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    bvls_fit = sidereon.lsq_linear_bvls(empty_3x0, valid_b)
    nnls_fit = sidereon.nnls(empty_3x0, valid_b)
    assert len(bvls_fit.x) == 0
    assert len(nnls_fit.x) == 0

    h0 = np.empty((0, 0), dtype=np.float64)
    c0 = np.empty(0, dtype=np.float64)
    with pytest.raises(ValueError) as err:
        sidereon.solve_dense_qp(
            h0, c0, equalities=(np.empty((2, 0), dtype=np.float64), np.zeros(3))
        )
    assert err.value.detail["kind"] == "invalid_argument"
    assert err.value.detail["argument"] == "eq"

    with pytest.raises(ValueError) as err:
        sidereon.solve_dense_qp(
            h0, c0, inequalities=(np.empty((2, 0), dtype=np.float64), np.zeros(3))
        )
    assert err.value.detail["kind"] == "invalid_argument"
    assert err.value.detail["argument"] == "ineq"


def test_two_body_calls_take_the_documented_ranges():
    mu, turn = 398600.4418, 2 * math.pi
    for speed in (1.0 - 1e-10, 1.0 + 1e-10):
        # Next to the escape speed the axis is longer than any accepted length.
        r = np.array([1.0e7, 0.0, 0.0])
        v = np.array([0.0, math.sqrt(2.0 * mu / r[0]) * speed, 0.0])
        orbit = sidereon.rv2coe(r, v, mu)
        assert 1e15 < abs(orbit.a) < 1e25
        assert sidereon.propagate_kepler(orbit, mu, 1.0e6).a == orbit.a
        back = sidereon.eq2coe(sidereon.coe2eq(orbit))
        assert back.a == pytest.approx(orbit.a)
    for axis, accepted in ((1e-21, True), (1e25, True), (1e-22, False), (1e26, False)):
        elements = sidereon.EquinoctialElements(axis, 0.1, 0.1, 0.1, 0.1, 1.0)
        if accepted:
            assert sidereon.eq2coe(elements).a == axis
        else:
            with pytest.raises(ValueError):
                sidereon.eq2coe(elements)
    assert math.isfinite(sidereon.solve_kepler(1e60, 1.5).anomaly)
    with pytest.raises(ValueError):
        sidereon.solve_kepler(1e61, 1.5)
    with pytest.raises(ValueError):
        sidereon.true_to_mean(turn / 2, 1.5)


def test_only_zero_energy_has_an_infinite_axis():
    r = np.array([4.0, 0.0, 0.0])
    parabola = sidereon.rv2coe(r, np.array([0.0, 2.0, 0.0]), 8.0)
    assert parabola.a == math.inf
    ellipse = sidereon.rv2coe(r, np.array([0.0, np.nextafter(2.0, 0.0), 0.0]), 8.0)
    assert 1e15 < ellipse.a < math.inf
    nearly_rectilinear = sidereon.CartesianState(
        0.0, [7000.0, 0.0, 0.0], [0.0, 5e-5, 0.0]
    )
    assert sidereon.mean_motion_from_state(nearly_rectilinear) == pytest.approx(
        0.003049065972831087
    )


def test_split_date_searches_without_a_kernel_end_two_centuries_from_j2000():
    first, last = (sidereon.JulianDate(day, 0.0) for day in (2378495.0, 2524595.0))
    for day in (first, last):
        assert 0.0 <= sidereon.moon_phase_deg_jd(day) < 360.0
    before, after = (sidereon.JulianDate(day, 0.0) for day in (2378494.0, 2524596.0))
    for day in (before, after):
        with pytest.raises(ValueError):
            sidereon.moon_phase_deg_jd(day)
    for search in (
        sidereon.seasons_jd,
        sidereon.moon_phases_jd,
        sidereon.lunar_solar_eclipses_jd,
    ):
        with pytest.raises(ValueError):
            search(before, sidereon.JulianDate(2378520.0, 0.0))


def test_pass_searches_refuse_too_many_steps():
    satellite = sidereon.Tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
    )
    station, start = sidereon.GroundStation(55.0, 8.0, 0.0), 1_530_662_400_000_000
    for search in (satellite.find_passes, satellite.find_exact_passes):
        with pytest.raises(sidereon.SolveError, match="too many samples"):
            search(station, start, start + 2 * 86_400_000_000, step_seconds=1e-3)


ARAIM_SYSTEMS = {
    "G": sidereon.GnssSystem.GPS,
    "E": sidereon.GnssSystem.GALILEO,
    "R": sidereon.GnssSystem.GLONASS,
    "C": sidereon.GnssSystem.BEIDOU,
}


def araim_case(case):
    receiver = floats(case["receiver"].split())
    rows, satellites = [], []
    for line in case["satellites"]:
        name, *fields = line.split()
        x, y, z, elevation, *model = (
            None if field == "-" else hex_to_f64(field) for field in fields
        )
        rows.append(sidereon.AraimRow(name, [x, y, z], elevation))
        sigma_int, sigma_acc, ura, ure, bias, prior = model
        satellites.append(
            sidereon.SatelliteIsm(name, ura, ure, bias, prior, sigma_int, sigma_acc)
        )
    default = sidereon.SatelliteIsmModel(1.0, 0.5, 0.0, 0.0)
    constellations = [
        sidereon.ConstellationIsm(
            ARAIM_SYSTEMS[entry[0]], hex_to_f64(entry[2:]), default
        )
        for entry in case["p_const"].split()
    ]
    *budgets, p_emt = floats(case["allocation"].split())
    return (
        sidereon.AraimGeometry(
            rows,
            sidereon.Wgs84Geodetic(*receiver, 0.0),
            [ARAIM_SYSTEMS[letter] for letter in case["clocks"]],
        ),
        sidereon.Ism(constellations, satellites),
        sidereon.IntegrityAllocation(*budgets, case["max_fault_order"], p_emt),
    )


def test_araim_matches_values_from_many_digits():
    cases = load("araim_exact_bits.json")["cases"]
    letters = {
        sidereon.FaultModeStatus.MONITORED: "M",
        sidereon.FaultModeStatus.UNMONITORABLE: "U",
        sidereon.FaultModeStatus.REMOVED_IN_ALLOCATION: "R",
    }

    def digits(values):
        return "".join(bits(value).hex() for value in values)

    for case in cases:
        inputs = araim_case(case)
        for key, algorithm in (
            ("first_pass", sidereon.AraimAlgorithm.ADD_FIRST_PASS),
            ("conservative", sidereon.AraimAlgorithm.CONSERVATIVE),
            ("automatic", sidereon.AraimAlgorithm.MAAST_AUTOMATIC),
        ):
            expected = case[key]
            while isinstance(expected, str):
                expected = case[expected]
            detailed = sidereon.araim_detailed(*inputs, algorithm)
            result = detailed.result
            where = (case["name"], key)
            assert result.available is expected["available"], where
            values = (
                result.hpl_m,
                result.vpl_m,
                result.emt_m,
                result.sigma_acc_h_m,
                result.sigma_acc_v_m,
                result.p_unmonitored,
            )
            assert digits(values) == expected["values"], where
            statuses = "".join(letters[status] for status in detailed.mode_statuses)
            assert statuses == expected["statuses"], where
            for mode, line in zip(result.fault_modes, expected["modes"], strict=True):
                excluded, constellation, numbers = line.split()
                assert ",".join(mode.excluded) == excluded.replace("-", ""), where
                assert mode.excluded_constellation == ARAIM_SYSTEMS.get(constellation)
                assert (
                    digits(
                        [
                            mode.prior,
                            *mode.sigma_int_enu_m,
                            *mode.bias_enu_m,
                            *mode.threshold_enu_m,
                        ]
                    )
                    == numbers
                ), where


def test_araim_refuses_satellites_at_one_elevation():
    cases = load("araim_exact_bits.json")["cases"]
    case = next(case for case in cases if case["name"] == "equal_elevation")
    # Without R01 the other six satellites have the same elevation.
    detailed = sidereon.araim_detailed(
        *araim_case(case), sidereon.AraimAlgorithm.CONSERVATIVE
    )
    index = [mode.excluded for mode in detailed.result.fault_modes].index(["R01"])
    assert detailed.mode_statuses[index] == sidereon.FaultModeStatus.UNMONITORABLE
    assert not detailed.result.fault_modes[index].monitorable
    assert not detailed.result.available
    assert detailed.result.hpl_m == detailed.result.vpl_m == math.inf


def test_results_beyond_binary64_are_refused():
    sensors = [
        sidereon.Sensor(np.array(position))
        for position in ([0.0, 0.0], [1000.0, 0.0], [0.0, 800.0], [900.0, 900.0])
    ]
    times = np.array([5.167613720075248, 180.0, 1e155, 6.580201435230742])
    options = sidereon.SourceLocateOptions(
        timing_sigma_s=0.001, mode=sidereon.SourceSolveMode.tdoa(0)
    )
    with pytest.raises(sidereon.SourceLocalizationError, match="cost"):
        sidereon.locate_source(sensors, times, 1e-160, options)

    # 1e18 phase bins, five of them with a sample.
    series = np.array([0.5, -1.0, 2.0, 0.25, 1.0])
    assert sidereon.periodicity_strength_with_sample_interval(
        series, np.array([1e9]), 1e-9
    ) == [(1e9, 0.0)]
    with pytest.raises(ValueError, match="too many phase bins"):
        sidereon.sidereal_filter(
            series, 1e9, sidereon.SiderealFilterOptions(sample_interval_s=1e-9)
        )

    options = sidereon.SiderealFilterOptions(
        sample_interval_s=1.0,
        prior_periods=2,
        min_coverage=1,
        template_method=sidereon.SiderealTemplateMethod.mean(),
    )
    # The sum of two samples is beyond binary64, their mean is not.
    out = sidereon.sidereal_filter(np.full(3, 1.5e308), 1.0, options)
    assert out.filtered.tolist() == [1.5e308, 0.0, 0.0]
    with pytest.raises(ValueError, match="filtered samples must be finite"):
        sidereon.sidereal_filter(np.array([1.5e308, -1.5e308]), 1.0, options)

    # Results in range where a step on the way is not.
    largest = np.finfo(np.float64).max
    scores = sidereon.periodicity_strength(
        np.array([1.7e308, 0.0, 1e308, -1.7e308]), np.array([1.0])
    )
    assert scores == [(1.0, 0.0)]
    assert sidereon.mad_spread(np.array([5e307, *[1e308] * 4, 0.0]), 0.0) == 0.0
    with pytest.raises(sidereon.PrimitiveError, match="binary64"):
        sidereon.mad_spread(np.array([1.7e308, -1.7e308]), 0.0)
    assert sidereon.ewma_update(-largest, largest, 0.75) == largest / 2.0
    assert sidereon.ewma_update_power_of_two(largest, -largest, 2) == largest / 2.0
