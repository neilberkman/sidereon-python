use std::path::Path;

use serde_json::{json, Value};
use sidereon_core::astro::conjunction::PcMethod;
use sidereon_core::astro::frames::transforms::teme_to_gcrs_matrix;
use sidereon_core::astro::passes::{
    find_exact_passes, look_angle_arc_at_instants, look_angle_at_instant,
    pass_instant_to_utc_epoch, GroundStation, PassFinderOptions, UtcInstant,
};
use sidereon_core::astro::sgp4::{JulianDate, OpsMode, Satellite};
use sidereon_core::astro::tca::{
    tca_collision_probability, teme_to_gcrs_position_covariance, TcaCandidate, TcaPcOptions,
};
use sidereon_core::astro::time::{
    encode_ccsds_cds, encode_ccsds_cuc, CdsDayWidth, CdsEpoch, CdsSubmillisResolution, CucEpoch,
    Instant, InstantRepr, Iso8601DateTime, Iso8601Options, RtklibEpoch, TimeScale, TimeScales,
    CCSDS_AGENCY_1950_EPOCH_MJD,
};
use sidereon_core::astro::tle::parse as parse_tle;
use sidereon_core::atmosphere::ionosphere::{GalileoNequickCoeffs, IonoModel, KlobucharParams};
use sidereon_core::atmosphere::troposphere::{
    tropo_mapping_at_rtklib_epoch, tropo_slant_at_rtklib_epoch, MappingModel, Met,
};
use sidereon_core::atmosphere::{
    ionex_slant_delay_at_rtklib_epoch, ionex_slant_delay_with_policy_at_rtklib_epoch, Ionex,
    IonexCoveragePolicy, IonexHeader, IonexMappingFunction, IonexSlantPolicy, TecGridSamples,
};
use sidereon_core::constants::{DEG_TO_RAD, F_L1_HZ};
use sidereon_core::ephemeris::Sp3;
use sidereon_core::observables::{
    predict_batch, predict_batch_with_media, MediaPredictOptions, MediaPredictedObservables,
    ObservableIonosphereCorrection, ObservableMediaOptions, ObservableTroposphereCorrection,
    ObservablesError, PredictOptions, PredictRequest,
};
use sidereon_core::{GnssSatelliteId, Wgs84Geodetic};

fn hex(value: f64) -> Value {
    Value::String(format!("{:#018x}", value.to_bits()))
}

fn hex_mat3(m: &[[f64; 3]; 3]) -> Value {
    Value::Array(
        m.iter()
            .map(|row| Value::Array(row.iter().copied().map(hex).collect()))
            .collect(),
    )
}

fn instant_json(instant: Instant) -> Value {
    match instant.repr {
        InstantRepr::JulianDate(split) => json!({
            "scale": instant.scale.abbrev(),
            "repr": "JulianDate",
            "jd_whole": hex(split.jd_whole),
            "fraction": hex(split.fraction),
        }),
        InstantRepr::Nanos(nanos) => json!({
            "scale": instant.scale.abbrev(),
            "repr": "Nanos",
            "nanos": nanos.to_string(),
        }),
    }
}

fn passes_and_epoch_delays(core: &Path) -> Value {
    let l1 = "1 25544U 98067A   24354.52609954  .00020888  00000-0  37042-3 0  9993";
    let l2 = "2 25544  51.6393 213.2584 0006955  37.7614  87.9783 15.49970085000007";
    let elements = parse_tle(l1, l2)
        .unwrap()
        .elements
        .to_element_set()
        .unwrap();
    let sat = Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
    let station = GroundStation {
        latitude_deg: 51.5074,
        longitude_deg: -0.1278,
        altitude_m: 11.0,
    };
    let start = UtcInstant::from_utc(2024, 12, 19, 10, 0, 0, 0).unwrap();
    let end = UtcInstant::from_utc(2024, 12, 19, 14, 0, 0, 0).unwrap();
    let passes =
        find_exact_passes(&elements, station, start, end, PassFinderOptions::default()).unwrap();
    assert!(!passes.is_empty());

    let first = passes[0];
    let single_look = look_angle_at_instant(&elements, station, first.culmination).unwrap();
    let arc_instants = [first.aos, first.culmination, first.los];
    let arc_looks = look_angle_arc_at_instants(&sat, station, &arc_instants).unwrap();

    let culm_epoch = pass_instant_to_utc_epoch(first.culmination).unwrap();
    let (culm_whole, culm_frac) = culm_epoch.parts();
    let receiver = Wgs84Geodetic::new(
        station.latitude_deg * DEG_TO_RAD,
        station.longitude_deg * DEG_TO_RAD,
        station.altitude_m,
    )
    .unwrap();
    let el_rad = single_look.elevation_deg * DEG_TO_RAD;
    let niell =
        tropo_mapping_at_rtklib_epoch(MappingModel::Niell, el_rad, receiver, culm_epoch).unwrap();
    let vmf1 = tropo_mapping_at_rtklib_epoch(
        MappingModel::Vmf1 {
            ah: 0.00123,
            aw: 0.00055,
        },
        el_rad,
        receiver,
        culm_epoch,
    )
    .unwrap();
    let met = Met::standard(station.altitude_m, 0.7).unwrap();
    let tropo_slant = tropo_slant_at_rtklib_epoch(el_rad, receiver, met, culm_epoch).unwrap();

    let ionex_bytes = std::fs::read(core.join("ionex/COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX"))
        .expect("read IONEX fixture");
    let ionex = Ionex::parse(&ionex_bytes).unwrap();
    let ionex_epoch = RtklibEpoch::from_civil(2024, 1, 1, 1, 15, 30.123_456_789_012_345).unwrap();
    let ionex_rx = Wgs84Geodetic::new(0.0, 10.0 * DEG_TO_RAD, 424.0).unwrap();
    let ionex_delay = ionex_slant_delay_at_rtklib_epoch(
        &ionex,
        ionex_rx,
        70.0 * DEG_TO_RAD,
        90.0 * DEG_TO_RAD,
        ionex_epoch,
        F_L1_HZ,
    )
    .unwrap();
    let ionex_policy_epoch = RtklibEpoch::from_civil(2024, 1, 1, 3, 0, 0.25).unwrap();
    let hold_policy = IonexSlantPolicy::default().with_coverage(IonexCoveragePolicy::Hold);
    let ionex_eval = ionex_slant_delay_with_policy_at_rtklib_epoch(
        &ionex,
        ionex_rx,
        70.0 * DEG_TO_RAD,
        90.0 * DEG_TO_RAD,
        ionex_policy_epoch,
        F_L1_HZ,
        hold_policy,
    )
    .unwrap();

    json!({
        "tle": { "line1": l1, "line2": l2 },
        "station": {
            "latitude_deg": station.latitude_deg,
            "longitude_deg": station.longitude_deg,
            "altitude_m": station.altitude_m,
        },
        "start_unix_us": start.unix_microseconds(),
        "end_unix_us": end.unix_microseconds(),
        "passes": passes.iter().map(|p| json!({
            "aos": instant_json(p.aos),
            "los": instant_json(p.los),
            "culmination": instant_json(p.culmination),
            "max_elevation_deg": hex(p.max_elevation_deg),
        })).collect::<Vec<_>>(),
        "single_look": {
            "azimuth_deg": hex(single_look.azimuth_deg),
            "elevation_deg": hex(single_look.elevation_deg),
            "range_km": hex(single_look.range_km),
        },
        "arc_looks": arc_looks.iter().map(|l| json!({
            "azimuth_deg": hex(l.azimuth_deg),
            "elevation_deg": hex(l.elevation_deg),
            "range_km": hex(l.range_km),
        })).collect::<Vec<_>>(),
        "culm_epoch": {
            "whole_j2000_s": culm_whole,
            "fraction_s": hex(culm_frac),
        },
        "tropo_niell": { "dry": hex(niell.dry), "wet": hex(niell.wet) },
        "tropo_vmf1": { "dry": hex(vmf1.dry), "wet": hex(vmf1.wet) },
        "tropo_slant_m": hex(tropo_slant),
        "ionex_rtklib": {
            "epoch_whole_s": ionex_epoch.parts().0,
            "epoch_fraction_s": hex(ionex_epoch.parts().1),
            "delay_m": hex(ionex_delay),
            "hold_epoch_whole_s": ionex_policy_epoch.parts().0,
            "hold_epoch_fraction_s": hex(ionex_policy_epoch.parts().1),
            "hold_delay_m": hex(ionex_eval.delay_m),
        }
    })
}

fn covariance_and_tt_split() -> Value {
    let tca_time = JulianDate(2_459_033.0, 0.228_272_370_692_795_07);
    let ts = TimeScales::from_tt_split(tca_time.0, tca_time.1).unwrap();
    let r = teme_to_gcrs_matrix(&ts).unwrap();

    let cov_teme = [
        [1.0e-2, 2.0e-3, -1.0e-3],
        [2.0e-3, 4.0e-2, 5.0e-4],
        [-1.0e-3, 5.0e-4, 5.0e-3],
    ];
    let cov_gcrs = teme_to_gcrs_position_covariance(cov_teme, tca_time).unwrap();
    let candidate = TcaCandidate {
        tca_time,
        tca_seconds_since_window_start: 1234.5,
        miss_distance_km: 0.05,
        relative_position_km: [0.03, -0.04, 0.0],
        relative_velocity_km_s: [0.0, 0.0, 7.5],
    };
    let conj_alfano = tca_collision_probability(
        candidate,
        TcaPcOptions::with_covariances(0.02, PcMethod::Alfano2005, cov_gcrs, cov_gcrs),
    )
    .unwrap();
    let conj_foster = tca_collision_probability(
        candidate,
        TcaPcOptions::with_covariances(0.02, PcMethod::FosterEqualArea, cov_gcrs, cov_gcrs),
    )
    .unwrap();

    let cancel_ts = TimeScales::from_tt_split(1.0e9, -1.0e9 + 2_459_033.25).unwrap();

    json!({
        "tca_time": [hex(tca_time.0), hex(tca_time.1)],
        "ts": {
            "jd_whole": hex(ts.jd_whole),
            "tt_fraction": hex(ts.tt_fraction),
            "ut1_fraction": hex(ts.ut1_fraction),
            "tdb_fraction": hex(ts.tdb_fraction),
            "jd_tt": hex(ts.jd_tt),
            "jd_ut1": hex(ts.jd_ut1),
            "jd_tdb": hex(ts.jd_tdb),
            "jd_tcg": hex(ts.jd_tcg()),
            "tcg_fraction": hex(ts.tcg_fraction()),
            "jd_tcb": hex(ts.jd_tcb()),
            "tcb_fraction": hex(ts.tcb_fraction()),
        },
        "cancel_ts": {
            "jd_whole": hex(cancel_ts.jd_whole),
            "tt_fraction": hex(cancel_ts.tt_fraction),
            "jd_tt": hex(cancel_ts.jd_tt),
            "jd_ut1": hex(cancel_ts.jd_ut1),
            "jd_tdb": hex(cancel_ts.jd_tdb),
        },
        "teme_to_gcrs_matrix": hex_mat3(&r),
        "cov_gcrs_km2": hex_mat3(&cov_gcrs),
        "conj_alfano": {
            "pc": hex(conj_alfano.collision_probability.pc),
            "miss_km": hex(conj_alfano.collision_probability.miss_km),
            "relative_speed_km_s": hex(conj_alfano.collision_probability.relative_speed_km_s),
            "sigma_x_km": hex(conj_alfano.collision_probability.sigma_x_km),
            "sigma_z_km": hex(conj_alfano.collision_probability.sigma_z_km),
        },
        "conj_foster": {
            "pc": hex(conj_foster.collision_probability.pc),
            "sigma_x_km": hex(conj_foster.collision_probability.sigma_x_km),
            "sigma_z_km": hex(conj_foster.collision_probability.sigma_z_km),
        },
    })
}

fn time_formats() -> Value {
    let leap_dt = Iso8601DateTime::parse(
        "2017-01-01T01:59:60.5+02:00",
        TimeScale::Utc,
        Iso8601Options::default(),
    )
    .unwrap();
    let leap_inst = leap_dt.to_instant();
    let leap_cds = leap_inst
        .to_ccsds_cds(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            CdsSubmillisResolution::Microseconds,
        )
        .unwrap();
    let leap_cds_wire = encode_ccsds_cds(leap_cds, true).unwrap();

    let gpst = Instant::parse_iso8601(
        "2026-06-17T23:59:59.12345678901",
        TimeScale::Gpst,
        Iso8601Options::default(),
    )
    .unwrap();
    let gps_sec_f64 = gpst.gps_coord_seconds().unwrap();
    let gps_sec_split = gpst.gps_coord_seconds_split().unwrap();
    let gps_days = gpst.gps_coord_days().unwrap();
    let mjd = gpst.mjd_split().unwrap();
    let gpst_cuc = gpst
        .to_ccsds_cuc(
            CucEpoch::Agency {
                scale: TimeScale::Gpst,
                epoch_mjd: 44_244,
            },
            5,
            6,
        )
        .unwrap();
    let gpst_cuc_wire = encode_ccsds_cuc(gpst_cuc, true).unwrap();

    let tai = Instant::parse_iso8601(
        "2017-01-01T00:00:36.5",
        TimeScale::Tai,
        Iso8601Options::default(),
    )
    .unwrap();
    let tai_cuc = tai.to_ccsds_cuc(CucEpoch::Standard1958Tai, 4, 2).unwrap();
    let tai_cuc_wire = encode_ccsds_cuc(tai_cuc, true).unwrap();

    let agency_cds = leap_inst
        .to_ccsds_cds(
            CdsEpoch::Agency {
                mjd: CCSDS_AGENCY_1950_EPOCH_MJD,
            },
            CdsDayWidth::Bits24,
            CdsSubmillisResolution::Picoseconds,
        )
        .unwrap();
    let agency_cds_wire = encode_ccsds_cds(agency_cds, true).unwrap();

    json!({
        "leap_instant": instant_json(leap_inst),
        "leap_iso_fixed3": leap_inst.to_iso8601(3).unwrap(),
        "leap_iso_full": leap_inst.to_iso8601_full_precision().unwrap(),
        "leap_cds_wire": leap_cds_wire,
        "agency_cds_wire": agency_cds_wire,
        "gpst_instant": instant_json(gpst),
        "gpst_iso_full": gpst.to_iso8601_full_precision().unwrap(),
        "gpst_coord_seconds": hex(gps_sec_f64),
        "gpst_coord_seconds_split": {
            "whole_s": gps_sec_split.whole_s,
            "frac_s": hex(gps_sec_split.frac_s),
            "to_seconds": hex(gps_sec_split.to_seconds()),
        },
        "gpst_coord_days": {
            "days": gps_days.days,
            "fraction": hex(gps_days.fraction),
            "to_days": hex(gps_days.to_days()),
        },
        "gpst_mjd_split": {
            "mjd_whole": hex(mjd.mjd_whole),
            "fraction": hex(mjd.fraction),
            "to_mjd": hex(mjd.to_mjd()),
        },
        "gpst_cuc": {
            "coarse_seconds": gpst_cuc.coarse_seconds,
            "fine_fraction": gpst_cuc.fine_fraction.to_string(),
            "wire": gpst_cuc_wire,
        },
        "tai_cuc": {
            "coarse_seconds": tai_cuc.coarse_seconds,
            "fine_fraction": tai_cuc.fine_fraction.to_string(),
            "wire": tai_cuc_wire,
        },
    })
}

fn batch_observables(core: &Path) -> Value {
    let sp3_bytes = std::fs::read(core.join("sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"))
        .expect("read SP3 fixture");
    let sp3 = Sp3::parse(&sp3_bytes).unwrap();
    let t0 = sp3.epochs_j2000_seconds()[48];
    let t1 = sp3.epochs_j2000_seconds()[49];
    let rx_a = [2_849_876.0, 2_196_151.0, 5_249_058.0];
    let rx_b = [2_849_906.0, 2_196_111.0, 5_249_078.0];
    let requests: Vec<PredictRequest> = vec![
        ("G08".parse::<GnssSatelliteId>().unwrap(), rx_a, t0),
        ("G10".parse::<GnssSatelliteId>().unwrap(), rx_a, t0),
        ("G16".parse::<GnssSatelliteId>().unwrap(), rx_b, t1),
    ];

    let mut pred_opts = PredictOptions::default();
    pred_opts.carrier_hz = F_L1_HZ;
    pred_opts.light_time = true;
    pred_opts.sagnac = true;

    let batch = predict_batch(&sp3, &requests, pred_opts);

    let alpha = [1.1176e-8, 2.2352e-8, -5.9605e-8, -1.1921e-7];
    let beta = [1.1674e5, -1.1469e5, -1.3107e5, 1.9661e5];
    let met = Met::new(1010.0, 290.0, 0.6).unwrap();

    let mut media_klob = MediaPredictOptions::default();
    media_klob.prediction = pred_opts;
    media_klob.media = ObservableMediaOptions::default();
    media_klob.media.troposphere = Some(ObservableTroposphereCorrection {
        met,
        mapping: MappingModel::Niell,
    });
    media_klob.media.ionosphere = Some(ObservableIonosphereCorrection::Broadcast(
        IonoModel::Klobuchar(KlobucharParams { alpha, beta }),
    ));
    let batch_klob = predict_batch_with_media(&sp3, &requests, media_klob);

    let mut media_neq = MediaPredictOptions::default();
    media_neq.prediction = pred_opts;
    media_neq.media = ObservableMediaOptions::default();
    media_neq.media.troposphere = Some(ObservableTroposphereCorrection {
        met,
        mapping: MappingModel::Vmf1 {
            ah: 0.00123,
            aw: 0.00055,
        },
    });
    media_neq.media.ionosphere = Some(ObservableIonosphereCorrection::Broadcast(
        IonoModel::GalileoNequickG(GalileoNequickCoeffs {
            ai0: 63.7,
            ai1: 0.0,
            ai2: 0.0,
        }),
    ));
    let batch_neq = predict_batch_with_media(&sp3, &requests, media_neq);

    let map0 = Instant::from_utc_civil(2020, 6, 24, 0, 0, 0.0).unwrap();
    let map1 = Instant::from_utc_civil(2020, 6, 25, 0, 0, 0.0).unwrap();
    let samples = TecGridSamples {
        map_epochs: vec![map0, map1],
        lat_nodes_deg: vec![80.0, -80.0],
        lon_nodes_deg: vec![-180.0, 180.0],
        dlat_deg: -160.0,
        dlon_deg: 360.0,
        shell_height_km: 450.0,
        base_radius_km: 6371.0,
        exponent: -1,
        tec_maps: vec![
            vec![vec![Some(10.0), Some(10.0)], vec![Some(10.0), Some(10.0)]],
            vec![vec![Some(14.0), Some(14.0)], vec![Some(14.0), Some(14.0)]],
        ],
        rms_maps: Vec::new(),
        height_maps: Vec::new(),
        header: IonexHeader::new(IonexMappingFunction::CosZ),
    };
    let ionex = Ionex::from_samples(samples).unwrap();
    let mut media_ionex = MediaPredictOptions::default();
    media_ionex.prediction = pred_opts;
    media_ionex.media = ObservableMediaOptions::default();
    media_ionex.media.troposphere = Some(ObservableTroposphereCorrection {
        met,
        mapping: MappingModel::Niell,
    });
    media_ionex.media.ionosphere = Some(ObservableIonosphereCorrection::Ionex(&ionex));
    let batch_ionex = predict_batch_with_media(&sp3, &requests, media_ionex);

    let encode_media =
        |rows: &[Result<MediaPredictedObservables, ObservablesError>]| -> Vec<Value> {
            rows.iter()
                .map(|r| {
                    let m = r.as_ref().unwrap();
                    json!({
                        "range_m": hex(m.range_m),
                        "geometric_range_m": hex(m.prediction.geometric_range_m),
                        "troposphere_m": hex(m.media.troposphere_m),
                        "ionosphere_m": hex(m.media.ionosphere_m),
                        "total_m": hex(m.media.total_m),
                    })
                })
                .collect()
        };

    json!({
        "t0": hex(t0),
        "t1": hex(t1),
        "batch": batch.iter().map(|r| {
            let p = r.as_ref().unwrap();
            json!({
                "geometric_range_m": hex(p.geometric_range_m),
                "range_rate_m_s": hex(p.range_rate_m_s),
                "doppler_hz": hex(p.doppler_hz),
                "elevation_deg": hex(p.elevation_deg),
                "azimuth_deg": hex(p.azimuth_deg),
                "transmit_time_j2000_s": hex(p.transmit_time_j2000_s),
            })
        }).collect::<Vec<_>>(),
        "batch_klob": encode_media(&batch_klob),
        "batch_neq": encode_media(&batch_neq),
        "batch_ionex": encode_media(&batch_ionex),
    })
}

pub(crate) fn section(core: &Path, _fixtures: &Path) -> Value {
    json!({
        "passes_and_epoch_delays": passes_and_epoch_delays(core),
        "covariance_and_tt_split": covariance_and_tt_split(),
        "time_formats": time_formats(),
        "batch_observables": batch_observables(core),
    })
}
