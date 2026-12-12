use std::collections::BTreeMap;

use num_bigint::BigInt;

/// Test the affine rank of the unit directions at the supplied radian angles.
pub(super) fn full_rank(mut pairs: impl Iterator<Item = [f64; 2]>) -> bool {
    // Distinct binary64 angle pairs give distinct unit vectors: a coincidence
    // would require their angles to differ by a nonzero multiple of pi.
    // Any three distinct points on the unit sphere determine a plane.
    let Some(a) = pairs.next() else {
        return false;
    };
    let Some(b) = pairs.find(|&pair| pair != a) else {
        return false;
    };
    let Some(c) = pairs.find(|&pair| pair != a && pair != b) else {
        return false;
    };
    let basis = [a, b, c];
    let [a, b, c] = basis.map(Exponents::new);
    pairs
        .filter(|pair| !basis.contains(pair))
        .any(|pair| independent([&a, &b, &c, &Exponents::new(pair)]))
}

struct Exponents {
    horizontal: [BigInt; 2],
    elevation: BigInt,
}

impl Exponents {
    fn new([az, el]: [f64; 2]) -> Self {
        let az = angle_units(az);
        let el = angle_units(el);
        Self {
            horizontal: [&az + &el, &az - &el],
            elevation: el,
        }
    }
}

// Store each angle as an integer multiple of the smallest binary64 quantum.
fn angle_units(angle: f64) -> BigInt {
    let bits = angle.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let mantissa = fraction | (u64::from(exponent != 0) << 52);
    let units = BigInt::from(mantissa) << exponent.saturating_sub(1);
    if angle.is_sign_negative() {
        -units
    } else {
        units
    }
}

fn independent(rows: [&Exponents; 4]) -> bool {
    // Replace the east and north columns by north ± i*east. In exponential
    // form, after dropping nonzero common factors, these columns have
    // exponents ±az ± el and the up column has exponents ±el with signs ±1.
    // The Lindemann–Weierstrass theorem makes the exponentials of distinct
    // algebraic arguments linearly independent over algebraic coefficients.
    // The determinant therefore vanishes exactly when all coefficients cancel.
    let mut coefficients = BTreeMap::<BigInt, i32>::new();
    // Expand along the clock column [1, 1, 1, 1].
    for (minor, sign) in [
        ([1, 2, 3], -1),
        ([0, 2, 3], 1),
        ([0, 1, 3], -1),
        ([0, 1, 2], 1),
    ] {
        let [a, b, c] = minor.map(|i| rows[i]);
        for (first, second, up) in [(a, b, c), (b, c, a), (c, a, b)] {
            for first_exp in &first.horizontal {
                for second_exp in &second.horizontal {
                    // The second column uses the conjugate exponents.
                    let xy = first_exp - second_exp;
                    // The other permutation swaps the horizontal columns.
                    for (xy, sign) in [(&xy, sign), (&(-&xy), -sign)] {
                        *coefficients.entry(xy + &up.elevation).or_default() += sign;
                        *coefficients.entry(xy - &up.elevation).or_default() -= sign;
                    }
                }
            }
        }
    }
    coefficients.values().any(|&coefficient| coefficient != 0)
}
