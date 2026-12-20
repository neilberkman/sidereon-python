"""Exact results and error payloads for the engine's new public capabilities."""

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import sidereon
import sidereon.data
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
        assert_bits(scales.ut1_jd_split.fraction, case["ut1_fraction_bits"])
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
    assert grid.variance_model == sidereon.SbasIonoVarianceModel.RTKLIB_AGE_SCALED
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
        assert_bits(grid.slant_variance_m2(*args, time), reference["var"])
        strict = grid.with_variance_model(sidereon.SbasIonoVarianceModel.DO229)
        expected = grid.slant_variance_do229_m2(*args)
        result = strict.slant_variance_m2(*args, time)
        assert (result is None) == (expected is None)
        if expected is not None:
            assert bits(result) == bits(expected)
        tested += 1
    assert tested > 0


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
                assert_array_bits(result.fun, case["fun"])
                assert result.status == case["status"]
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
            else:
                if case.get("iteration_limit"):
                    with pytest.raises(sidereon.SolveError) as error:
                        sidereon.nnls(a, b, max_iter=case["limit"])
                    assert error.value.detail["limit"] == case["limit"]
                    continue
                result = sidereon.nnls(a, b, max_iter=case["limit"])
                assert_bits(result.residual_norm, case["norm"][0])
            assert_array_bits(result.x, case["x"])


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
    ) != bits(published.mean_latitude_argument_rad)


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
