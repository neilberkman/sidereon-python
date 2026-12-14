//! GNSS media, interpolation and range predictions.
use crate::{from_hex, hex, hexes, load_sp3, VEL_SP3};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sidereon_core::astro::time::{ExactEpoch, Instant, TimeScale};
use sidereon_core::ephemeris::{
    PreciseEphemerisInterpolant, PreciseEphemerisSample, PreciseEphemerisSamples,
    Sp3InterpolationOptions, StencilExtent,
};
use sidereon_core::observables::{
    predict_ranges, ObservableEphemerisSource, PredictOptions, RangePrediction,
    RangePredictionRequest,
};
use sidereon_core::positioning::EphemerisSource;
use std::path::Path;

// The atmospheric fixture inputs are finite hexadecimal literals with at most 53 significant bits.
fn binary(value: &Value) -> f64 {
    let input = value.as_str().unwrap();
    let (digits, exp) = input
        .trim_start_matches('-')
        .strip_prefix("0x")
        .unwrap()
        .split_once('p')
        .unwrap();
    let places = digits.split_once('.').map_or(0, |(_, tail)| tail.len());
    let integer = u64::from_str_radix(&digits.replace('.', ""), 16).unwrap();
    let magnitude = integer as f64 * 2.0_f64.powi(exp.parse::<i32>().unwrap() - 4 * places as i32);
    if input.starts_with('-') {
        -magnitude
    } else {
        magnitude
    }
}

fn delays(core: &Path) -> Value {
    use sidereon_core::atmosphere::{
        ionex_slant_delay_with_policy, Ionex, IonexCoveragePolicy, IonexSlantPolicy,
    };
    use sidereon_core::Wgs84Geodetic;
    let ionex: Value =
        serde_json::from_slice(&std::fs::read(core.join("ionex_golden.json")).unwrap()).unwrap();
    let file = core
        .join("ionex")
        .join(ionex["ionex_file"]["name"].as_str().unwrap());
    let grid = Ionex::parse(&std::fs::read(file).unwrap()).unwrap();
    let slant = ionex["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let row = &case["inputs"];
            let receiver = Wgs84Geodetic::new(
                binary(&row["lat_deg"]).to_radians(),
                binary(&row["lon_deg"]).to_radians(),
                0.,
            )
            .unwrap();
            let epoch = Instant::from_nanos(
                TimeScale::Utc,
                i128::from(row["epoch_s"].as_i64().unwrap()) * 1_000_000_000,
            );
            hex(ionex_slant_delay_with_policy(
                &grid,
                receiver,
                binary(&row["el_deg"]).to_radians(),
                binary(&row["az_deg"]).to_radians(),
                epoch,
                binary(&row["frequency_hz"]),
                IonexSlantPolicy::default().with_coverage(IonexCoveragePolicy::Hold),
            )
            .unwrap()
            .delay_m)
        })
        .collect::<Vec<_>>();
    json!({"ionex":slant})
}

fn sample_variance() -> Value {
    let sat = "G01".parse().unwrap();
    let rows = (0..15)
        .map(|i| {
            let k = f64::from(i);
            let xyz = std::array::from_fn(|j| {
                [20_200_000., 13_400_000., 21_700_000.][j]
                    + [12., -8., 5.][j] * k
                    + [0.03, -0.02, 0.01][j] * k * k
            });
            PreciseEphemerisSample::new(
                sat,
                Instant::from_nanos(TimeScale::Gpst, i128::from(i) * 900_000_000_000),
                xyz,
                Some(1e-6 + k * 1e-10),
            )
        })
        .collect::<Vec<_>>();
    let source = PreciseEphemerisInterpolant::from_samples(rows).unwrap();
    let query = ExactEpoch::from_binary_j2000_seconds(5.5 * 900.).unwrap();
    hex(source.ephemeris_variance_at_epoch_query(sat, &query, &query))
}

fn range_grid(core: &Path) -> Value {
    let product = load_sp3(core, VEL_SP3);
    let rebuilt =
        PreciseEphemerisSamples::from_samples(product.precise_ephemeris_samples()).unwrap();
    let epochs = product.epochs_j2000_seconds();
    let receivers = [
        [4027894., 307046., 4919474.],
        [1130000., -4830000., 3994000.],
        [-2700000., -4290000., 3855000.],
    ];
    // Digest every field of every prediction, including the presence of a clock.
    let digest = |source: &dyn ObservableEphemerisSource| {
        let mut hash = Sha256::new();
        for &sat in product.satellites().iter().take(8) {
            for receiver in receivers {
                let requests = epochs
                    .windows(2)
                    .flat_map(|pair| [pair[0], 0.5 * (pair[0] + pair[1])])
                    .skip(12)
                    .take(68)
                    .map(|t| RangePredictionRequest::new(sat, receiver, t))
                    .collect::<Vec<_>>();
                for enabled in [false, true] {
                    let mut options = PredictOptions::default();
                    options.light_time = enabled;
                    options.sagnac = enabled;
                    let mut out = vec![
                        RangePrediction {
                            geometric_range_m: 0.,
                            sat_clock_s: None,
                            transmit_time_j2000_s: 0.,
                            sat_pos_ecef_m: [0.; 3]
                        };
                        requests.len()
                    ];
                    predict_ranges(source, &requests, options, &mut out).unwrap();
                    for obs in out {
                        for value in [obs.geometric_range_m, obs.transmit_time_j2000_s]
                            .into_iter()
                            .chain(obs.sat_pos_ecef_m)
                        {
                            hash.update(value.to_be_bytes());
                        }
                        hash.update([u8::from(obs.sat_clock_s.is_some())]);
                        if let Some(clock) = obs.sat_clock_s {
                            hash.update(clock.to_be_bytes());
                        }
                    }
                }
            }
        }
        format!("{:x}", hash.finalize())
    };
    json!({"parsed":digest(&product),"samples":digest(&rebuilt)})
}

fn correlation() -> Value {
    use sidereon_core::signal::{correlate, replica, CorrelateOptions, IqSample, ReplicaOptions};
    let fs = 2_046_000.;
    let doppler = 1_000.;
    let phase = 511.;
    let code = replica(5, ReplicaOptions::new(fs, 64, phase, 0.)).unwrap();
    let iq = code
        .iter()
        .enumerate()
        .map(|(i, &chip)| {
            let angle = std::f64::consts::TAU * doppler / fs * i as f64;
            let scale = f64::from(chip) * 32767.;
            IqSample::new(
                (scale * libm::cos(angle)).round_ties_even(),
                (scale * libm::sin(angle)).round_ties_even(),
            )
        })
        .collect::<Vec<_>>();
    let mut options = CorrelateOptions::default();
    options.sample_rate_hz = fs;
    options.doppler_hz = doppler;
    options.code_phase_chips = phase;
    let result = correlate(&iq, 5, options).unwrap();
    hexes(&[result.i, result.q, result.power])
}

fn carrier_arc(fixtures: &Path) -> Value {
    use sidereon_core::carrier_phase::{
        detect_cycle_slips, smooth_iono_free_code, ArcEpoch, CycleSlipOptions,
    };

    let rows: Vec<Vec<Value>> =
        serde_json::from_slice(&std::fs::read(fixtures.join("carrier_arc.json")).unwrap()).unwrap();
    let arc: Vec<_> = rows
        .iter()
        .map(|row| {
            let float = |index: usize| row[index].as_str().map(|_| from_hex(&row[index]));
            ArcEpoch {
                phi1_cycles: float(1),
                phi2_cycles: float(2),
                p1_m: float(3),
                p2_m: float(4),
                lli1: row[5].as_i64(),
                lli2: row[6].as_i64(),
                f1_hz: float(7),
                f2_hz: float(8),
                gap_time_s: row[0].as_f64(),
                gap_epoch: None,
            }
        })
        .collect();
    let options = CycleSlipOptions::default();
    let slip_combinations: Vec<_> = detect_cycle_slips(&arc, options)
        .unwrap()
        .iter()
        .map(|row| [row.gf_m.map(hex), row.mw_m.map(hex)])
        .collect();
    let iono_free: Vec<_> = smooth_iono_free_code(&arc, options, 100)
        .unwrap()
        .iter()
        .map(|row| {
            [
                row.p_smooth_m.map(hex),
                row.p_if_m.map(hex),
                row.l_if_m.map(hex),
            ]
        })
        .collect();
    json!({"slip_combinations": slip_combinations, "iono_free": iono_free})
}

pub fn section(core: &Path, fixtures: &Path) -> Value {
    let clock = sidereon_core::rinex::clock::RinexClock::parse(
        &std::fs::read_to_string(fixtures.join("clk/synthetic_rinex_clock.clk")).unwrap(),
    )
    .unwrap();
    let gap = load_sp3(core, "GAP_G01_20201760000_15M.sp3");
    let midpoint = PreciseEphemerisInterpolant::from_samples(gap.precise_ephemeris_samples())
        .unwrap()
        .with_interpolation_options(Sp3InterpolationOptions::new(13.0).unwrap())
        .position_at_j2000_seconds("G01".parse().unwrap(), 646_260_300.)
        .unwrap();
    let daily = load_sp3(core, "COD0MGXFIN_20201770000_01D_05M_ORB.SP3");
    let stencil = StencilExtent::for_sp3(&daily).unwrap();
    json!({
        "clock":hex(clock.clock_s_at_gps_seconds("G24",1462665615.).unwrap().unwrap()),
        "midpoint":hexes(&midpoint.position.as_array()),
        "extent":hexes(&[stencil.before_s(),stencil.after_s()]),
        "variance":sample_variance(),
        "ranges":range_grid(core),
        "correlation":correlation(),
        "carrier_arc":carrier_arc(fixtures),
        "delays":delays(core),
    })
}
