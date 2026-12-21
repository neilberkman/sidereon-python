//! Two-body conversions, initial orbit determination and Lambert transfers.

use serde_json::{json, Value};
use sidereon_core::astro::anomaly::{
    eccentric_to_mean, eccentric_to_true, mean_to_eccentric, mean_to_true, propagate_kepler,
    solve_kepler, true_to_eccentric, true_to_mean,
};
use sidereon_core::astro::elements::{coe2rv, rv2coe, ClassicalElements};
use sidereon_core::astro::equinoctial::{
    coe2eq, coe2mee, eq2coe, eq2rv, mee2coe, mee2rv, rv2eq, rv2mee, EquinoctialElements,
    ModifiedEquinoctialElements, RetrogradeFactor,
};
use sidereon_core::astro::iod::{gauss_angles, gibbs, hgibbs};
use sidereon_core::astro::lambert::{battin, DirectionOfEnergy, DirectionOfMotion};
use sidereon_core::astro::relative::mean_motion_from_state;
use sidereon_core::astro::state::CartesianState;

use crate::{hex, hexes};

const MU_KM3_S2: f64 = 398_600.441_8;
const RE_KM: f64 = 6_378.136_3;

type StateKm = ([f64; 3], [f64; 3]);

fn state((position, velocity): StateKm) -> Value {
    json!({ "r_km": hexes(&position), "v_km_s": hexes(&velocity) })
}

/// Elements that an orbit type leaves undefined are NaN, written as `null`.
fn classical(elements: &ClassicalElements) -> Value {
    let value = |x: f64| if x.is_nan() { Value::Null } else { hex(x) };
    json!({
        "p": value(elements.p),
        "a": value(elements.a),
        "ecc": value(elements.ecc),
        "incl": value(elements.incl),
        "raan": value(elements.raan),
        "argp": value(elements.argp),
        "nu": value(elements.nu),
        "arglat": value(elements.arglat),
        "truelon": value(elements.truelon),
        "lonper": value(elements.lonper),
    })
}

fn equinoctial(eq: &EquinoctialElements) -> Value {
    hexes(&[eq.a, eq.h, eq.k, eq.p, eq.q, eq.lambda])
}

fn modified(mee: &ModifiedEquinoctialElements) -> Value {
    hexes(&[mee.p, mee.f, mee.g, mee.h, mee.k, mee.l])
}

fn states() -> Value {
    let cases: [(&str, StateKm); 4] = [
        (
            "elliptic",
            (
                [6_524.834, 6_862.875, 6_448.296],
                [4.901_327, 5.533_756, -1.976_341],
            ),
        ),
        (
            "near_circular",
            ([7_000.0, 10.0, -20.0], [0.012, 5.3, 5.334]),
        ),
        (
            "near_equatorial",
            ([42_164.0, 120.0, 0.5], [-0.009, 3.074, 1.0e-4]),
        ),
        (
            "hyperbolic",
            ([-7_100.0, 2_300.0, 900.0], [-3.1, -11.2, 4.4]),
        ),
    ];
    let mut out = serde_json::Map::new();
    for (label, (position, velocity)) in cases {
        let factor = RetrogradeFactor::Prograde;
        let coe = rv2coe(position, velocity, MU_KM3_S2).expect("rv2coe");
        let eq = rv2eq(position, velocity, MU_KM3_S2, factor).expect("rv2eq");
        let mee = rv2mee(position, velocity, MU_KM3_S2, factor).expect("rv2mee");
        let motion = (coe.ecc < 1.0).then(|| {
            mean_motion_from_state(&CartesianState::new(0.0, position, velocity))
                .map(hex)
                .expect("mean motion")
        });
        out.insert(
            label.to_string(),
            json!({
                "state": state((position, velocity)),
                "rv2coe": classical(&coe),
                "coe2rv": state(coe2rv(&coe, MU_KM3_S2).expect("coe2rv")),
                "propagate_kepler": classical(
                    &propagate_kepler(&coe, MU_KM3_S2, 1_234.5).expect("propagate_kepler"),
                ),
                "rv2eq": equinoctial(&eq),
                "eq2rv": state(eq2rv(&eq, MU_KM3_S2).expect("eq2rv")),
                "eq2coe": classical(&eq2coe(&eq).expect("eq2coe")),
                "coe2eq": equinoctial(&coe2eq(&coe, factor).expect("coe2eq")),
                "rv2mee": modified(&mee),
                "mee2rv": state(mee2rv(&mee, MU_KM3_S2).expect("mee2rv")),
                "mee2coe": classical(&mee2coe(&mee).expect("mee2coe")),
                "coe2mee": modified(&coe2mee(&coe, factor).expect("coe2mee")),
                "mean_motion_rad_s": motion,
            }),
        );
    }
    Value::Object(out)
}

fn anomalies() -> Value {
    let cases = [
        ("elliptic", 0.7, 0.01),
        ("near_parabolic", 0.999, 0.02),
        ("parabolic", 1.0, 1.5),
        ("hyperbolic", 1.4, 2.5),
    ];
    let mut out = serde_json::Map::new();
    for (label, ecc, mean) in cases {
        let solution = solve_kepler(mean, ecc).expect("solve_kepler");
        let nu = mean_to_true(mean, ecc).expect("mean_to_true");
        out.insert(
            label.to_string(),
            json!({
                "ecc": hex(ecc),
                "mean": hex(mean),
                "anomaly": hex(solution.anomaly),
                "iterations": solution.iterations,
                "mean_to_eccentric": hex(mean_to_eccentric(mean, ecc).expect("mean_to_eccentric")),
                "mean_to_true": hex(nu),
                "eccentric_to_mean": hex(
                    eccentric_to_mean(solution.anomaly, ecc).expect("eccentric_to_mean"),
                ),
                "eccentric_to_true": hex(
                    eccentric_to_true(solution.anomaly, ecc).expect("eccentric_to_true"),
                ),
                "true_to_eccentric": hex(true_to_eccentric(nu, ecc).expect("true_to_eccentric")),
                "true_to_mean": hex(true_to_mean(nu, ecc).expect("true_to_mean")),
            }),
        );
    }
    Value::Object(out)
}

fn initial_orbits() -> Value {
    let three = |(v2, theta12, theta23, coplanarity): ([f64; 3], f64, f64, f64)| json!({ "v2_km_s": hexes(&v2), "angles_rad": hexes(&[theta12, theta23, coplanarity]) });
    let gauss = |decl_deg: [f64; 3], rtasc_deg: [f64; 3], jdf: [f64; 3], sites: [[f64; 3]; 3]| {
        let radians = |deg: [f64; 3]| deg.map(f64::to_radians);
        let (decl, rtasc) = (radians(decl_deg), radians(rtasc_deg));
        let result = gauss_angles(&decl, &rtasc, &[2_456_159.5; 3], &jdf, &sites);
        json!({
            "decl_rad": hexes(&decl),
            "rtasc_rad": hexes(&rtasc),
            "jdf": hexes(&jdf),
            "sites_km": sites.iter().map(|site| hexes(site)).collect::<Vec<_>>(),
            "result": state(result.expect("gauss_angles")),
        })
    };
    let decl = [18.667717, 35.664741, 36.996583];
    let rtasc = [0.939913, 45.025748, 67.886655];
    let jdf = [
        0.486_435_185_185_185_2,
        0.491_990_740_740_740_73,
        0.494_768_518_518_518_5,
    ];
    let sites = [
        [4_054.881, 2_748.195, 4_074.237],
        [3_956.224, 2_888.232, 4_074.364],
        [3_905.073, 2_956.935, 4_074.430],
    ];
    let reversed = |mut values: [f64; 3]| {
        values.reverse();
        values
    };
    let mut reversed_sites = sites;
    reversed_sites.reverse();
    json!({
        "gibbs": three(
            gibbs(
                &[0.0, 0.0, RE_KM],
                &[0.0, -4_464.696, -5_102.509],
                &[0.0, 5_740.323, 3_189.068],
            )
            .expect("gibbs"),
        ),
        "hgibbs": three(
            hgibbs(
                &[3_419.855_64, 6_019.826_02, 2_784.600_22],
                &[2_935.911_95, 6_326.183_24, 2_660.595_84],
                &[2_434.952_02, 6_597.386_74, 2_521.523_11],
                0.0,
                (60.0 + 16.48) / 86_400.0,
                (120.0 + 33.04) / 86_400.0,
            )
            .expect("hgibbs"),
        ),
        "gauss": gauss(decl, rtasc, jdf, sites),
        "gauss_reversed": gauss(reversed(decl), reversed(rtasc), reversed(jdf), reversed_sites),
    })
}

fn lambert() -> Value {
    use DirectionOfEnergy::{High, Low};
    use DirectionOfMotion::{Long, Short};
    let r1 = [2.5 * RE_KM, 0.0, 0.0];
    let r2 = [1.915_111_1 * RE_KM, 1.606_969_0 * RE_KM, 0.0];
    let v1 = [0.0, 4.999_792_554_221_911, 0.0];
    let transfer = |r2: [f64; 3], motion, energy, revolutions, dt_s| {
        state(battin(&r1, &r2, &v1, motion, energy, revolutions, dt_s).expect("battin"))
    };
    json!({
        "short_low": transfer(r2, Short, Low, 0, 1_000.0),
        "long_low": transfer(r2, Long, Low, 0, 21_000.0),
        "long_hyperbolic": transfer(r2, Long, Low, 0, 3_000.0),
        "short_low_one_rev": transfer(r2, Short, Low, 1, 92_854.234),
        "short_high_one_rev": transfer(r2, Short, High, 1, 92_854.234),
        "half_turn": transfer([-3.0 * RE_KM, 0.0, 0.0], Short, Low, 0, 9_000.0),
    })
}

/// The section of the two-body tests.
pub fn section() -> Value {
    json!({
        "states": states(),
        "anomalies": anomalies(),
        "initial_orbits": initial_orbits(),
        "lambert": lambert(),
    })
}
