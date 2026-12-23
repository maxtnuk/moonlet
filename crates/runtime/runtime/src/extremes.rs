//! The larger and the smaller one of two cells, and the largest of many, for the interpreter and for executables.
//!
//! `f64::max` drops a NaN, and says nothing about the sign of a zero, which can then differ from build to build. These do not depend on
//! the order of the two.

/// The larger one. NaN if one of them is, and 0 of 0 and −0.
///
/// ```
/// use moonlet_runtime::maximum;
///
/// assert_eq!(maximum(1.0, -2.0), 1.0);
/// assert!(maximum(1.0, f64::NAN).is_nan());
/// ```
pub fn maximum(a: f64, b: f64) -> f64 {
    if a > b || a == b && a.is_sign_positive() || a.is_nan() { a } else { b }
}

/// The smaller one. NaN if one of them is, and −0 of 0 and −0.
pub fn minimum(a: f64, b: f64) -> f64 {
    if a < b || a == b && a.is_sign_negative() || a.is_nan() { a } else { b }
}

/// The numbers of the `k` largest of `n` cells, the largest first, or of all if there are fewer. What is larger is as in [`maximum`], so
/// NaN comes first and 0 before −0. Of equal cells, the one with the lower number comes first.
///
/// ```
/// use moonlet_runtime::largest;
///
/// let cells = [2.0, 5.0, 1.0, 5.0];
/// assert_eq!(largest(4, 3, |i| cells[i]), [1, 3, 0]);
/// ```
pub fn largest(n: usize, k: usize, cell: impl Fn(usize) -> f64) -> Vec<usize> {
    // every NaN is the same one here, with the sign that is above all numbers
    let key = |i: usize| if cell(i).is_nan() { f64::NAN.copysign(1.0) } else { cell(i) };
    let order = |i: &usize, j: &usize| key(*j).total_cmp(&key(*i)).then(i.cmp(j));
    let mut all: Vec<usize> = (0..n).collect();
    if (1..n).contains(&k) {
        all.select_nth_unstable_by(k - 1, order);
    }
    all.truncate(k);
    all.sort_unstable_by(order);
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[1.0, 3.0, 2.0], 2 => vec![1, 2]; "the largest first")]
    #[test_case(&[1.0, 3.0, 3.0, 3.0], 2 => vec![1, 2]; "of equal cells the first ones")]
    #[test_case(&[-0.0, 0.0, -0.0], 3 => vec![1, 0, 2]; "zeros")]
    #[test_case(&[f64::INFINITY, -f64::NAN, 1.0, f64::NAN], 3 => vec![1, 3, 0]; "any NaN is above all numbers")]
    #[test_case(&[f64::NEG_INFINITY, f64::NEG_INFINITY], 1 => vec![0]; "nothing but the smallest")]
    #[test_case(&[2.0, 4.0], 3 => vec![1, 0]; "fewer than asked for")]
    #[test_case(&[2.0], 0 => Vec::<usize>::new(); "none")]
    fn of_many(cells: &[f64], k: usize) -> Vec<usize> {
        largest(cells.len(), k, |i| cells[i])
    }

    #[test]
    fn the_largest_of_many_is_the_maximum() {
        for cells in [[-0.0, 0.0, -1.0], [0.0, -0.0, -1.0], [1.0, f64::NAN, 2.0], [f64::NEG_INFINITY; 3]] {
            let one = cells[largest(3, 1, |i| cells[i])[0]];
            assert_eq!(one.to_bits(), cells.into_iter().fold(f64::NEG_INFINITY, maximum).to_bits(), "{cells:?}");
        }
    }

    #[test_case(1.0, -2.0 => (1.0, -2.0); "two numbers")]
    #[test_case(3.0, 3.0 => (3.0, 3.0); "the same")]
    #[test_case(f64::INFINITY, f64::NEG_INFINITY => (f64::INFINITY, f64::NEG_INFINITY); "infinite")]
    fn in_both_orders(a: f64, b: f64) -> (f64, f64) {
        assert_eq!((maximum(b, a), minimum(b, a)), (maximum(a, b), minimum(a, b)));
        (maximum(a, b), minimum(a, b))
    }

    #[test]
    fn what_the_standard_library_leaves_open() {
        for (a, b) in [(0.0, -0.0), (-0.0, 0.0)] {
            assert!(maximum(a, b).is_sign_positive() && minimum(a, b).is_sign_negative());
        }
        for x in [f64::NEG_INFINITY, 1.0, f64::INFINITY, f64::NAN] {
            assert!([maximum(x, f64::NAN), maximum(f64::NAN, x), minimum(x, f64::NAN), minimum(f64::NAN, x)].iter().all(|y| y.is_nan()), "{x}");
        }
    }
}
