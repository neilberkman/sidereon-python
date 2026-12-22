//! `tests/test_nequick_arithmetic.py`: NeQuick-G in exact and in fast arithmetic,
//! as direct calls and through every kind of solve.
//!
//! The two choices differ by about `1e-12` m in a delay, which changes the bits of
//! a solution only now and then. Each case therefore steps the first Galileo
//! coefficient of the navigation file until they do, and records it.

use std::path::Path;

use serde_json::{json, Map, Value};
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::atmosphere::{
    nequick_g_delay_m_with_arithmetic, nequick_g_stec_tecu_with_arithmetic, GalileoNequickCoeffs,
    NequickGArithmetic, NequickGRayEval,
};
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::positioning::{
    solve, solve_spp_from_rinex_obs_exact_with_policy, solve_static,
    solve_with_doppler_velocity_with_options, solve_with_exact_epoch_and_policy,
    solve_with_fallback, solve_with_placement_pseudoranges, solve_with_policy,
    spp_inputs_from_rinex_obs, Corrections, DopplerVelocityOptions, EphemerisSource,
    ExactSolveInputs, GalileoIonosphereModel, NequickGArithmeticSource, ReceiverSolution,
    RinexSppOptions, RobustConfig, SolveInputs, SppPlacementOptions, StaticEpoch, StaticSolution,
    StaticSolveOptions,
};
use sidereon_core::quality::{fde_spp, spp_robust_fde_driver, FdeSppOptions};
use sidereon_core::rinex::observations::RinexObs;
use sidereon_core::staleness::StalenessPolicy;
use sidereon_core::GnssSystem;

use crate::{default_policy, hex, load_sp3, position};

const NAV: &str = "nav/ESBC00DNK_R_20201770000_01D_MN.rnx";
const OBS: &str = "obs/ESBC00DNK_R_20201770000_01D_30S_MO_trim.rnx";
/// Observations inside the SP3 product, 40 minutes after its first epoch.
const OBS_SP3: &str = "obs/ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx";
const SP3: &str = "COD0MGXFIN_20201770000_01D_05M_ORB.SP3";
const SP3_EPOCH: usize = 80;
/// The first Galileo coefficient as the navigation file writes it.
const AI0: &str = "GAL    2.8250e+01";
const STEPS: u32 = 20_000;

/// The navigation file, the assembled inputs of both observation epochs, and the
/// SP3 product.
struct Case<'a> {
    nav: BroadcastEphemeris,
    sp3: &'a Sp3,
    obs: &'a RinexObs,
    inputs: SolveInputs,
    sp3_inputs: SolveInputs,
}

fn options(obs: &RinexObs, model: GalileoIonosphereModel) -> RinexSppOptions {
    RinexSppOptions::default_for(obs)
        .expect("default signals")
        .with_corrections(Corrections {
            ionosphere: true,
            troposphere: true,
        })
        .with_galileo_ionosphere(model)
}

fn assembled(nav: &BroadcastEphemeris, obs: &RinexObs, epoch: usize) -> SolveInputs {
    let mut inputs =
        spp_inputs_from_rinex_obs(obs, nav, &options(obs, GalileoIonosphereModel::NequickG))
            .expect("assembled inputs")
            .swap_remove(epoch)
            .inputs;
    inputs
        .observations
        .retain(|o| matches!(o.satellite_id.system, GnssSystem::Gps | GnssSystem::Galileo));
    inputs
}

/// The first five GPS and two Galileo satellites, for the solves that repeat many
/// times: the static ones and fault exclusion with precise ephemerides.
fn few(inputs: &SolveInputs) -> SolveInputs {
    let mut inputs = inputs.clone();
    let mut left = [(GnssSystem::Gps, 5), (GnssSystem::Galileo, 2)];
    inputs.observations.retain(|o| {
        left.iter_mut().any(|(system, count)| {
            let keep = o.satellite_id.system == *system && *count > 0;
            *count -= usize::from(keep);
            keep
        })
    });
    inputs
}

fn solution(solution: &ReceiverSolution) -> Vec<f64> {
    let mut values = position(solution).to_vec();
    values.push(solution.rx_clock_s);
    values.extend(&solution.residuals_m);
    values
}

fn static_solution(solution: &StaticSolution) -> Vec<f64> {
    let mut values = vec![
        solution.position.x_m,
        solution.position.y_m,
        solution.position.z_m,
    ];
    values.extend(solution.residuals_m.iter().map(|row| row.residual_m));
    values.extend(
        solution
            .per_satellite_influence
            .iter()
            .filter_map(|row| row.position_delta_m)
            .flatten(),
    );
    values
}

fn static_values(source: &dyn EphemerisSource, inputs: &SolveInputs) -> Vec<f64> {
    let inputs = few(inputs);
    let epoch = StaticEpoch::from_solve_inputs(inputs.clone());
    let mut options = StaticSolveOptions::default();
    options.initial_position_m = [
        inputs.initial_guess[0],
        inputs.initial_guess[1],
        inputs.initial_guess[2],
    ];
    static_solution(&solve_static(source, &[epoch], options).expect("static solve"))
}

type Solve = fn(&Case<'_>, NequickGArithmetic) -> Vec<f64>;

/// Every kind of solve, with precise and with broadcast ephemerides.
const SOLVES: [(&str, Solve); 14] = [
    ("sp3", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        solution(
            &solve_with_policy(&source, &case.sp3_inputs, true, default_policy()).expect("solve"),
        )
    }),
    ("sp3_exact_epoch", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        let inputs = ExactSolveInputs {
            inputs: case.sp3_inputs.clone(),
            receive_epoch: ExactEpoch::new(case.sp3_inputs.t_rx_j2000_s as i64, 0)
                .expect("whole seconds"),
        };
        let solved = solve_with_exact_epoch_and_policy(&source, &inputs, true, default_policy());
        solution(&solved.expect("solve"))
    }),
    ("sp3_doppler", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        let options = DopplerVelocityOptions::default();
        let solved =
            solve_with_doppler_velocity_with_options(&source, &case.sp3_inputs, &[], true, options);
        solution(&solved.expect("solve").receiver)
    }),
    ("sp3_placement", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        placement(&source, &case.sp3_inputs)
    }),
    ("sp3_fallback", |case, arithmetic| {
        fallback(
            std::slice::from_ref(case.sp3),
            case,
            &case.sp3_inputs,
            arithmetic,
        )
    }),
    ("sp3_fde", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        let solved = fde_spp(
            &source,
            &few(&case.sp3_inputs),
            true,
            &FdeSppOptions::default(),
        );
        solution(&solved.expect("solve").solution)
    }),
    ("sp3_robust_fde", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        let solved = spp_robust_fde_driver(
            &source,
            &few(&case.sp3_inputs),
            true,
            RobustConfig::default(),
            &FdeSppOptions::default(),
        );
        solution(&solved.expect("solve").solution)
    }),
    ("sp3_static", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(case.sp3, arithmetic);
        static_values(&source, &case.sp3_inputs)
    }),
    ("broadcast", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(&case.nav, arithmetic);
        solution(&solve(&source, &case.inputs, true).expect("solve"))
    }),
    ("broadcast_placement", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(&case.nav, arithmetic);
        placement(&source, &case.inputs)
    }),
    ("broadcast_fallback", |case, arithmetic| {
        fallback(&[], case, &case.inputs, arithmetic)
    }),
    ("broadcast_fde", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(&case.nav, arithmetic);
        let solved = fde_spp(&source, &case.inputs, true, &FdeSppOptions::default());
        solution(&solved.expect("solve").solution)
    }),
    ("broadcast_static", |case, arithmetic| {
        let source = NequickGArithmeticSource::new(&case.nav, arithmetic);
        static_values(&source, &case.inputs)
    }),
    ("rinex", |case, arithmetic| {
        let model = match arithmetic {
            NequickGArithmetic::Fast => GalileoIonosphereModel::NequickGFast,
            _ => GalileoIonosphereModel::NequickG,
        };
        let epochs = solve_spp_from_rinex_obs_exact_with_policy(
            &case.nav,
            case.obs,
            &options(case.obs, model),
            true,
            default_policy(),
        )
        .expect("RINEX solve");
        solution(epochs[0].solution.as_ref().expect("solve"))
    }),
];

fn placement(source: &dyn EphemerisSource, inputs: &SolveInputs) -> Vec<f64> {
    let codes = inputs
        .observations
        .iter()
        .map(|o| (o.satellite_id, o.pseudorange_m))
        .collect();
    let options = SppPlacementOptions::new(&codes);
    solution(&solve_with_placement_pseudoranges(source, inputs, options, true).expect("solve"))
}

fn fallback(
    precise: &[Sp3],
    case: &Case<'_>,
    inputs: &SolveInputs,
    arithmetic: NequickGArithmetic,
) -> Vec<f64> {
    let broadcast = NequickGArithmeticSource::new(&case.nav, arithmetic);
    let solved = solve_with_fallback(
        precise,
        &broadcast,
        inputs,
        StalenessPolicy::default(),
        true,
    )
    .expect("solve");
    assert_eq!(solved.source.is_precise(), !precise.is_empty());
    solution(&solved.solution)
}

fn bits(values: &[f64]) -> Vec<Value> {
    values.iter().copied().map(hex).collect()
}

fn direct() -> Value {
    let coeffs = GalileoNequickCoeffs {
        ai0: 236.831641,
        ai1: -0.39362878,
        ai2: 0.00402826613,
    };
    let ray = NequickGRayEval {
        month: 6,
        utc_hours: 12.0,
        station_lon_deg: -3.0,
        station_lat_deg: 40.0,
        station_height_m: 100.0,
        satellite_lon_deg: 25.0,
        satellite_lat_deg: 20.0,
        satellite_height_m: 23_222_000.0,
    };
    let of = |arithmetic| {
        let stec = nequick_g_stec_tecu_with_arithmetic(&coeffs, &ray, arithmetic);
        let delay = nequick_g_delay_m_with_arithmetic(&coeffs, &ray, 1_575_420_000.0, arithmetic);
        [stec.expect("slant TEC"), delay.expect("delay")]
    };
    let (exact, fast) = (of(NequickGArithmetic::Exact), of(NequickGArithmetic::Fast));
    assert!(exact
        .iter()
        .zip(&fast)
        .all(|(e, f)| e.to_bits() != f.to_bits()));
    json!({ "exact": bits(&exact), "fast": bits(&fast) })
}

pub fn section(core: &Path) -> Value {
    let read = |name: &str| std::fs::read_to_string(core.join(name)).expect("core fixture");
    let nav_text = read(NAV);
    assert_eq!(nav_text.matches(AI0).count(), 1);
    let obs = RinexObs::parse(&read(OBS)).expect("observations");
    let obs_sp3 = RinexObs::parse(&read(OBS_SP3)).expect("observations");
    let sp3 = load_sp3(core, SP3);
    let case = |step: u32| {
        let ai0 = format!("GAL    {:.4}e+01", 2.825 + f64::from(step) * 1.0e-4);
        let nav = BroadcastEphemeris::from_nav(&nav_text.replace(AI0, &ai0)).expect("navigation");
        let case = Case {
            inputs: assembled(&nav, &obs, 0),
            sp3_inputs: assembled(&nav, &obs_sp3, SP3_EPOCH),
            nav,
            sp3: &sp3,
            obs: &obs,
        };
        (ai0, case)
    };
    let mut solves = Map::new();
    for step in 0..STEPS {
        if solves.len() == SOLVES.len() {
            break;
        }
        let (ai0, case) = case(step);
        for (name, solve) in SOLVES {
            if solves.contains_key(name) {
                continue;
            }
            let exact = bits(&solve(&case, NequickGArithmetic::Exact));
            let fast = bits(&solve(&case, NequickGArithmetic::Fast));
            if exact != fast {
                eprintln!("NeQuick-G {name}: {ai0}");
                solves.insert(
                    name.to_owned(),
                    json!({ "gal": ai0, "exact": exact, "fast": fast }),
                );
            }
        }
    }
    assert_eq!(solves.len(), SOLVES.len(), "no difference found");
    json!({ "direct": direct(), "solves": solves })
}
