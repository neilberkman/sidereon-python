//! Exact invertibility of the PPP innovation covariance Hᵀ P H + R.

use nalgebra::{DMatrix, Scalar};
use num_rational::BigRational;
use numpy::ndarray::ArrayView2;

// Every finite binary64 is a dyadic rational, so reduction modulo an odd
// prime preserves all sums and products. A nonzero determinant modulo the
// prime proves invertibility. A zero residue needs an exact rational test.
const PRIME: u64 = (1 << 31) - 1;

fn residue(value: f64) -> u64 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let significand = fraction | (u64::from(exponent != 0) << 52);
    // 2^31 = 1 modulo PRIME, including for negative powers of two.
    let shift = (exponent.max(1) - 1023 - 52).rem_euclid(31);
    let magnitude = ((significand % PRIME) << shift) % PRIME;
    if value.is_sign_negative() && magnitude != 0 {
        PRIME - magnitude
    } else {
        magnitude
    }
}

pub(super) fn invertible(
    active: &[usize],
    prior: ArrayView2<'_, f64>,
    design: &[f64],
    noise: &[f64],
    m: usize,
) -> bool {
    if m == 0 {
        return true;
    }
    let k = active.len();
    let p = DMatrix::from_fn(k, k, |i, j| prior[[active[i], active[j]]]);
    let h = DMatrix::from_fn(k, m, |i, j| design[active[i] + prior.nrows() * j]);
    let r = DMatrix::from_column_slice(m, m, noise);
    full_rank(
        &p,
        &h,
        &r,
        residue,
        |sum, a, b| (sum + a * b) % PRIME,
        // Multiply through by the pivot to avoid modular division.
        |entry, pivot, a, b| (entry * pivot + PRIME * PRIME - a * b) % PRIME,
    ) || full_rank(
        &p,
        &h,
        &r,
        |v| BigRational::from_float(v).expect("finite active input"),
        |sum, a, b| sum + a * b,
        |entry, pivot, a, b| entry - a * b / pivot,
    )
}

fn full_rank<T: Scalar + Default>(
    p: &DMatrix<f64>,
    h: &DMatrix<f64>,
    r: &DMatrix<f64>,
    convert: impl Fn(f64) -> T,
    add_product: impl Fn(T, &T, &T) -> T,
    eliminate: impl Fn(&T, &T, &T, &T) -> T,
) -> bool {
    let (k, m) = h.shape();
    let p = p.map(&convert);
    let h = h.map(&convert);
    let ph = DMatrix::from_fn(k, m, |i, j| {
        (0..k).fold(T::default(), |s, l| add_product(s, &p[(i, l)], &h[(l, j)]))
    });
    let mut q = DMatrix::from_fn(m, m, |i, j| {
        (0..k).fold(convert(r[(i, j)]), |s, l| {
            add_product(s, &h[(l, i)], &ph[(l, j)])
        })
    });
    for col in 0..m {
        let Some(pivot) = (col..m).find(|&i| q[(i, col)] != T::default()) else {
            return false;
        };
        q.swap_rows(col, pivot);
        for i in col + 1..m {
            if q[(i, col)] == T::default() {
                continue;
            }
            for j in col + 1..m {
                q[(i, j)] = eliminate(&q[(i, j)], &q[(col, col)], &q[(i, col)], &q[(col, j)]);
            }
        }
    }
    true
}
