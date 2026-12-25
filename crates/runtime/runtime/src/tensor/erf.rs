//! The error function, which the standard library of Rust does not have, for the interpreter and for executables.

use std::f64::consts::FRAC_2_SQRT_PI;

/// From here on the series would need more terms, and lose digits.
const FAR: f64 = 1.5;

/// 2/√π · ∫ exp(−t²) dt from 0 to `x`. In 10 million random cells it was at most 5 units in the last place from the exact number, so for two
/// neighbouring `x` the larger one can give a little less. Rounded to `f32` it never did.
///
/// ```
/// use moonlet_runtime::erf;
///
/// assert_eq!([erf(0.0), erf(f64::INFINITY), erf(-7.0)], [0.0, 1.0, -1.0]);
/// ```
pub fn erf(x: f64) -> f64 {
    let (far, square) = (x.abs(), x * x);
    let bell = FRAC_2_SQRT_PI * (-square).exp();
    if far < FAR {
        // DLMF 7.6.2: erf x = 2/√π · exp(−x²) · x · (1 + 2x²/3 · (1 + 2x²/5 · (1 + …))). No term is negative, so nothing cancels
        x * bell * (1..=24).rev().fold(1.0, |sum, n| 1.0 + sum * 2.0 * square / f64::from(2 * n + 1))
    } else {
        // DLMF 7.9.1: 1 − erf x = 1/√π · exp(−x²) / (x + (1/2) / (x + (2/2) / (x + (3/2) / (x + …))))
        (1.0 - bell / 2.0 / (1..=90).rev().fold(far, |below, n| far + f64::from(n) / 2.0 / below)).copysign(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The numbers were computed with 40 digits and then rounded.
    #[test_case(5e-324, 5e-324; "the smallest number")]
    #[test_case(1e-300, 1.1283791670955126e-300; "a tiny number")]
    #[test_case(0.5, 0.5204998778130465; "the series")]
    #[test_case(1.1, 0.8802050695740817; "too near for the fraction")]
    #[test_case(1.4999999999999998, 0.9661051464753106; "its last number")]
    #[test_case(1.5, 0.9661051464753108; "the first number of the fraction")]
    #[test_case(2.0, 0.9953222650189527; "too far for the series")]
    #[test_case(3.0, 0.9999779095030014; "the fraction")]
    #[test_case(5.9, 0.9999999999999999; "almost 1")]
    #[test_case(6.0, 1.0; "1 in f64")]
    #[test_case(1e300, 1.0; "a square that is infinite")]
    fn as_the_exact_number(x: f64, want: f64) {
        let apart = erf(x).to_bits().abs_diff(want.to_bits());
        assert!(apart <= 5, "{} is {apart} units from {want}", erf(x));
    }

    #[test]
    fn odd_and_never_above_1() {
        for x in (0..70_000).map(|k| f64::from(k) * 1e-4).chain([f64::MIN_POSITIVE, f64::MAX, f64::INFINITY]) {
            assert_eq!(erf(-x).to_bits(), (-erf(x)).to_bits(), "{x}");
            assert!(erf(x) <= 1.0, "{x}");
        }
        assert!(erf(f64::NAN).is_nan());
    }

    #[test]
    fn never_falls() {
        let cells: Vec<f64> = (0..70_000).map(|k| erf(f64::from(k) * 1e-4)).collect();
        assert_eq!(cells.windows(2).position(|w| w[0] > w[1]), None);
    }
}
