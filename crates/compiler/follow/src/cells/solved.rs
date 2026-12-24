//! Sums of products in which not every cell goes with every other, and the largest cells of windows.
//!
//! ```text
//! solve_triangular([[1, 0], [3, 1]], [2, 7])     [2, 7 − 3 · 2]
//! convolution([1, 2, 3], [10, 1], padding 1)     [1 · 1, 1 · 10 + 2 · 1, 2 · 10 + 3 · 1, 3 · 10]
//! largest_in([1, 3, 2], 2 cells, padding 1)      [1, 3, 3, 2]
//! ```

use crate::cells::arith::{Budget, largest};
use crate::cells::{Cell, Cells, indices, is_loose};

/// Which part of a matrix `solve_triangular` reads.
#[derive(Clone, Copy)]
pub(crate) struct Triangle {
    pub(crate) upper: bool,
    /// The diagonal is not read, and is 1.
    pub(crate) unit: bool,
}

/// How a window goes over the input, for each dimension that it goes along.
pub(crate) struct Window {
    pub(crate) stride: Vec<usize>,
    pub(crate) padding: Vec<usize>,
    pub(crate) dilation: Vec<usize>,
    pub(crate) groups: usize,
}

impl Cells {
    /// The x with `self @ x = b`, where `self` is triangular. The dimensions before the last two go together.
    pub(crate) fn solved(&self, Triangle { upper, unit }: Triangle, b: &Cells, shape: &[usize], digit: f64, budget: &Budget) -> Option<Cells> {
        let [batch @ .., n, columns] = shape else { return None };
        if self.shape.len() < 2 || b.shape.len() < 2 || self.shape[self.shape.len() - 2..] != [*n, *n] || b.shape[b.shape.len() - 2..] != [*n, *columns] {
            return None;
        }
        budget.take(shape.iter().product::<usize>() * n)?;
        let mut made = Vec::with_capacity(shape.iter().product());
        for at in indices(batch) {
            let cell = |of: &Cells, r: usize, c: usize| of.at(&[&at[..], &[r, c]].concat());
            let mut rows: Vec<Vec<Cell>> = vec![vec![]; *n];
            // each row needs those before it, or after it
            let order: Vec<usize> = if upper { (0..*n).rev().collect() } else { (0..*n).collect() };
            for (done, r) in order.iter().enumerate() {
                let row = (0..*columns).map(|c| {
                    let (first, e) = cell(b, *r, c);
                    let (mut v, mut e, mut size) = (first, e, first.abs());
                    for k in &order[..done] {
                        let ((l, el), (x, ex)) = (cell(self, *r, *k), rows[*k][c]);
                        v -= l * x;
                        e += l.abs() * ex + x.abs() * el;
                        size += (l * x).abs();
                    }
                    let (v, e) = (v, e + 2.0 * digit * size);
                    if unit {
                        return Some((v, e));
                    }
                    let (d, ed) = cell(self, *r, *r);
                    (d != 0.0 && !is_loose((d, ed))).then(|| (v / d, (e + (v / d).abs() * ed) / d.abs() + digit * (v / d).abs()))
                });
                rows[*r] = row.collect::<Option<_>>()?;
            }
            made.extend(rows.into_iter().flatten());
        }
        Some(Cells::of(shape.to_vec(), made))
    }

    /// `self` is `[batch, channels, …]`, and `weight` is `[channels of the result, channels / groups, …]`.
    pub(crate) fn convolved(&self, weight: &Cells, w: &Window, shape: &[usize], digit: f64, budget: &Budget) -> Option<Cells> {
        let ([_, channels, long @ ..], [out, own, window @ ..]) = (&self.shape[..], &weight.shape[..]) else { return None };
        let dims = long.len();
        if window.len() != dims || shape.len() != dims + 2 || [&w.stride, &w.padding, &w.dilation].iter().any(|all| all.len() != dims) || w.groups == 0 || own * w.groups != *channels || !out.is_multiple_of(w.groups) {
            return None;
        }
        budget.take(shape.iter().product::<usize>() * own * window.iter().product::<usize>())?;
        Cells::new(shape, |at| {
            let first = at[1] / (out / w.groups) * own;
            let (mut v, mut e, mut size) = (0.0, 0.0, 0.0);
            for k in indices(window) {
                // outside of the input there are zeros
                let place = (0..dims).map(|d| (at[d + 2] * w.stride[d] + k[d] * w.dilation[d]).checked_sub(w.padding[d]).filter(|i| *i < long[d])).collect::<Option<Vec<_>>>();
                let Some(place) = place else { continue };
                for c in 0..*own {
                    let ((x, ex), (y, ey)) = (self.at(&[&[at[0], first + c], &place[..]].concat()), weight.at(&[&[at[1], c], &k[..]].concat()));
                    v += x * y;
                    e += x.abs() * ey + y.abs() * ex;
                    size += (x * y).abs();
                }
            }
            (v, e + 2.0 * digit * size)
        })
    }

    /// The largest cell of each window of `kernel` cells, for the last dimensions. Cells outside do not count.
    pub(crate) fn largest_in(&self, kernel: &[usize], w: &Window, shape: &[usize], budget: &Budget) -> Option<Cells> {
        let first = self.shape.len().checked_sub(kernel.len())?;
        if shape.len() != self.shape.len() || shape[..first] != self.shape[..first] || [&w.stride, &w.padding, &w.dilation].iter().any(|all| all.len() != kernel.len()) {
            return None;
        }
        budget.take(shape.iter().product::<usize>() * kernel.iter().product::<usize>())?;
        let made = indices(shape).map(|at| {
            let place = |k: &[usize]| (0..kernel.len()).map(|d| (at[first + d] * w.stride[d] + k[d] * w.dilation[d]).checked_sub(w.padding[d]).filter(|i| *i < self.shape[first + d])).collect::<Option<Vec<_>>>();
            let line: Vec<Cell> = indices(kernel).filter_map(|k| place(&k)).map(|k| self.at(&[&at[..first], &k[..]].concat())).collect();
            largest(&line)
        });
        Some(Cells::of(shape.to_vec(), made.collect::<Option<_>>()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn exact(shape: &[usize], all: &[f64]) -> Cells {
        Cells::of(shape.to_vec(), all.iter().map(|n| (*n, 0.0)).collect())
    }

    fn numbers(c: Option<Cells>) -> Option<Vec<f64>> {
        c.map(|c| c.cells.iter().map(|c| c.0).collect())
    }

    /// `[[2, 5], [3, 4]] @ x = [2, 7]`, of which only one triangle is read.
    #[test_case(false, true => Some(vec![2., 1.]); "lower with ones")]
    #[test_case(false, false => Some(vec![1., 1.]); "lower")]
    #[test_case(true, true => Some(vec![-33., 7.]); "upper with ones")]
    #[test_case(true, false => Some(vec![-3.375, 1.75]); "upper")]
    fn a_triangle(upper: bool, unit: bool) -> Option<Vec<f64>> {
        numbers(exact(&[2, 2], &[2., 5., 3., 4.]).solved(Triangle { upper, unit }, &exact(&[2, 1], &[2., 7.]), &[2, 1], 0.0, &Budget::new(100)))
    }

    #[test]
    fn several_triangles_and_columns() {
        let a = exact(&[2, 2, 2], &[1., 0., 3., 1., 1., 0., -1., 1.]);
        let b = exact(&[2, 2], &[1., 2., 10., 20.]);
        let solved = |steps| numbers(a.solved(Triangle { upper: false, unit: true }, &b, &[2, 2, 2], 0.0, &Budget::new(steps)));
        assert_eq!(solved(16), Some(vec![1., 2., 7., 14., 1., 2., 11., 22.]));
        assert_eq!(solved(15), None);
        let zero = exact(&[2, 2], &[1., 0., 3., 0.]).solved(Triangle { upper: false, unit: false }, &b, &[2, 2], 0.0, &Budget::new(100));
        assert!(zero.is_none());
    }

    /// Over `[1, 2, 3, 4]` in the channel 0 and ten times that in the channel 1, with the window `[1, 100]` for each result.
    #[test_case(2, 1, 0, 1, &[1, 2, 3] => Some(vec![201., 302., 403., 2010., 3020., 4030.]); "each channel alone")]
    #[test_case(2, 1, 1, 1, &[1, 2, 5] => Some(vec![100., 201., 302., 403., 4., 1000., 2010., 3020., 4030., 40.]); "with zeros around")]
    #[test_case(2, 2, 0, 1, &[1, 2, 2] => Some(vec![201., 403., 2010., 4030.]); "every second place")]
    #[test_case(2, 1, 0, 2, &[1, 2, 2] => Some(vec![301., 402., 3010., 4020.]); "every second cell in a window")]
    #[test_case(1, 1, 0, 1, &[1, 2, 3] => None; "a weight for another number of groups")]
    fn a_window(groups: usize, stride: usize, padding: usize, dilation: usize, shape: &[usize]) -> Option<Vec<f64>> {
        let x = exact(&[1, 2, 4], &[1., 2., 3., 4., 10., 20., 30., 40.]);
        numbers(x.convolved(&exact(&[2, 1, 2], &[1., 100., 1., 100.]), &Window { stride: vec![stride], padding: vec![padding], dilation: vec![dilation], groups }, shape, 0.0, &Budget::new(100)))
    }

    /// Over `[-1, -2, -3, -4]`.
    #[test_case(2, 2, 0, 1, 2 => Some(vec![-1., -3.]); "one after the other")]
    #[test_case(2, 1, 1, 1, 5 => Some(vec![-1., -1., -2., -3., -4.]); "nothing outside counts")]
    #[test_case(2, 1, 0, 2, 2 => Some(vec![-1., -2.]); "every second cell")]
    #[test_case(2, 1, 0, 1, 5 => None; "a window without a cell")]
    fn the_largest(kernel: usize, stride: usize, padding: usize, dilation: usize, n: usize) -> Option<Vec<f64>> {
        let window = Window { stride: vec![stride], padding: vec![padding], dilation: vec![dilation], groups: 1 };
        numbers(exact(&[1, 4], &[-1., -2., -3., -4.]).largest_in(&[kernel], &window, &[1, n], &Budget::new(100)))
    }

    /// With one group, a result has the cells of all channels.
    #[test]
    fn all_channels_in_two_dimensions() {
        let x = exact(&[1, 2, 2, 2], &[1., 2., 3., 4., 10., 20., 30., 40.]);
        let w = exact(&[1, 2, 1, 2], &[1., 0., 0., 2.]);
        let window = Window { stride: vec![1; 2], padding: vec![0; 2], dilation: vec![1; 2], groups: 1 };
        assert_eq!(numbers(x.convolved(&w, &window, &[1, 1, 2, 1], 0.0, &Budget::new(100))), Some(vec![41., 83.]));
    }
}
