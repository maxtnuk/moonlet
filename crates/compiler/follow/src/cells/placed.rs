//! Operations in which numbers say where cells go, or where they are in an order.
//!
//! ```text
//! scatter(x, dim 1, at, v)        x[r, at[r, k]] = v[r, k]
//! x[:, at] = v                    x[r, at[k]] = v[r, k]
//! searchsorted([0, 1, 3], 1)      1, and 2 with right=true
//! cummax([1, 0, 3])               [1, 1, 3]
//! ```

use crate::cells::{Cell, Cells, indices};
use crate::cells::arith::Budget;

impl Cells {
    /// With the cells of `from` at the numbers `at` along `dim`, or added to what is there. `None` if a number is no place there, and if two
    /// different cells go to one place: which one stays is not known.
    pub(crate) fn scattered(&self, dim: usize, at: &Cells, from: &Cells, add: bool, digit: f64, budget: &Budget) -> Option<Cells> {
        budget.take(self.cells.len() + at.cells.len())?;
        let n = *self.shape.get(dim)?;
        let mut cells = self.cells.to_vec();
        let mut written = vec![false; cells.len()];
        for i in indices(&at.shape) {
            let (k, off) = at.at(&i);
            if off != 0.0 || k.fract() != 0.0 || k < 0.0 || k >= n as f64 {
                return None;
            }
            let to = i.iter().zip(&self.shape).enumerate().fold(0, |p, (d, (i, n))| p * n + if d == dim { k as usize } else { *i });
            let c = from.at(&i);
            if add {
                let (v, e) = cells[to];
                cells[to] = (v + c.0, e + c.1 + digit * (v + c.0).abs());
            } else if written[to] && cells[to] != c {
                return None;
            } else {
                cells[to] = c;
            }
            written[to] = true;
        }
        Some(Cells::of(self.shape.clone(), cells))
    }

    /// `x[:, at] = from` for the dimension `dim`, or `+=`. `None` as for `scattered`.
    pub(crate) fn with_rows(&self, dim: usize, at: &Cells, from: &Cells, add: bool, digit: f64, budget: &Budget) -> Option<Cells> {
        let (before, after) = (self.shape.get(..dim)?, self.shape.get(dim + 1..)?);
        let shape = [before, &at.shape, after].concat();
        budget.take(shape.iter().product())?;
        // the numbers can have several dimensions, or none
        let row = [before, &[at.cells.len()], after].concat();
        let each = Cells::new(&shape, |i| at.at(&i[dim..dim + at.shape.len()]))?.reshaped(&row)?;
        self.scattered(dim, &each, &Cells::new(&shape, |i| from.at(&i))?.reshaped(&row)?, add, digit, budget)
    }

    /// `out[r, k] = x[r, at[r, k]]` for the dimension `dim`. `None` if there is no such cell. If a number is not known, it can be any cell of the line.
    pub(crate) fn gathered(&self, dim: usize, at: &Cells, budget: &Budget) -> Option<Cells> {
        let n = *self.shape.get(dim)?;
        if at.shape.len() != self.shape.len() || at.cells.iter().any(|(v, _)| v.fract() != 0.0 || *v < 0.0 || *v >= n as f64) {
            return None;
        }
        budget.take(at.cells.len())?;
        Cells::new(&at.shape, |mut i| {
            let (k, off) = at.at(&i);
            let mut entry = |k: usize| {
                i[dim] = k;
                self.at(&i)
            };
            let own = entry(k as usize);
            if off == 0.0 { own } else { (own.0, (0..n).map(entry).fold(0.0, |far, c| far.max((c.0 - own.0).abs() + c.1 + own.1))) }
        })
    }

    /// How many numbers of each row of this are before each of `x`, and with `right` those that are the same as well. `None` if a number was rounded.
    pub(crate) fn searched(&self, x: &Cells, right: bool, budget: &Budget) -> Option<Cells> {
        if self.cells.iter().chain(&*x.cells).any(|c| c.1 != 0.0 || c.0.is_nan()) {
            return None;
        }
        let n = *self.shape.last()?;
        budget.take(x.cells.len() * n)?;
        // one row is for all of them
        let row = |i: &[usize]| if self.shape.len() == 1 { 0 } else { i[..i.len() - 1].iter().zip(&self.shape).fold(0, |k, (i, n)| k * n + i) };
        Cells::new(&x.shape, |i| {
            let (v, first) = (x.at(&i).0, row(&i) * n);
            let before = self.cells[first..first + n].iter().take_while(|c| c.0 < v || right && c.0 == v).count();
            (before as f64, 0.0)
        })
    }
}

/// What `next` makes of each cell and of all before it.
pub(crate) fn running(line: &[Cell], next: impl Fn(Cell, Cell) -> Cell) -> Vec<Cell> {
    let mut so_far: Option<Cell> = None;
    line.iter().map(|c| *so_far.insert(so_far.map_or(*c, |s| next(s, *c)))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn exact(shape: &[usize], all: &[f64]) -> Cells {
        Cells::of(shape.to_vec(), all.iter().map(|v| (*v, 0.0)).collect())
    }

    #[test_case(&[2, 1], &[(1., 0.), (0., 0.)], 1 => Some(vec![(2., 0.), (3., 0.)]); "a cell of each row")]
    #[test_case(&[1, 2], &[(1., 0.), (0., 0.)], 0 => Some(vec![(3., 0.), (2., 0.)]); "a cell of each column")]
    #[test_case(&[2, 1], &[(1., 2.), (0., 0.)], 1 => Some(vec![(2., 1.), (3., 0.)]); "a number that can be another one")]
    #[test_case(&[2, 1], &[(2., 0.), (0., 0.)], 1 => None; "no such cell")]
    fn gathers(shape: &[usize], at: &[Cell], dim: usize) -> Option<Vec<Cell>> {
        exact(&[2, 2], &[1., 2., 3., 4.]).gathered(dim, &Cells::of(shape.to_vec(), at.to_vec()), &Budget::new(100)).map(|c| c.cells.to_vec())
    }

    #[test_case(&[2., 0., 1., 1.], &[1., 2., 3., 3.], false => Some(vec![2., 9., 1., 9., 3., 9.]); "each to its place")]
    #[test_case(&[2., 0., 1., 1.], &[1., 2., 3., 4.], false => None; "two to one place")]
    #[test_case(&[2., 0., 1., 1.], &[1., 2., 3., 4.], true => Some(vec![11., 9., 10., 9., 16., 9.]); "added")]
    #[test_case(&[3., 0., 1., 1.], &[1., 2., 3., 3.], false => None; "after the end")]
    #[test_case(&[-1., 0., 1., 1.], &[1., 2., 3., 3.], false => None; "before the first")]
    fn to_places(at: &[f64], from: &[f64], add: bool) -> Option<Vec<f64>> {
        let x = exact(&[2, 3], &[9.; 6]);
        let made = x.scattered(1, &exact(&[2, 2], at), &exact(&[2, 2], from), add, 0.0, &Budget::new(100))?;
        Some(made.cells.iter().map(|c| c.0).collect())
    }

    #[test_case(&[2, 3], 1, (&[2], &[2., 0.]), &[1., 2., 3., 4.], false => Some(vec![2., 9., 1., 4., 9., 3.]); "columns")]
    #[test_case(&[3, 2], 0, (&[2, 1], &[2., 0.]), &[1., 2., 3., 4.], false => Some(vec![3., 4., 9., 9., 1., 2.]); "numbers in two dimensions")]
    #[test_case(&[3, 2], 0, (&[], &[1.]), &[1., 2.], false => Some(vec![9., 9., 1., 2., 9., 9.]); "one number")]
    #[test_case(&[3, 2], 0, (&[2], &[1., 1.]), &[1., 2., 3., 4.], true => Some(vec![9., 9., 13., 15., 9., 9.]); "one row twice, added")]
    #[test_case(&[3, 2], 0, (&[2], &[1., 1.]), &[1., 2., 3., 4.], false => None; "one row twice")]
    #[test_case(&[3, 2], 0, (&[2], &[1., 3.]), &[1., 2., 3., 4.], false => None; "after the last row")]
    fn some_rows(shape: &[usize], dim: usize, at: (&[usize], &[f64]), from: &[f64], add: bool) -> Option<Vec<f64>> {
        let x = exact(shape, &vec![9.; shape.iter().product()]);
        let own = [&shape[..dim], at.0, &shape[dim + 1..]].concat();
        let made = x.with_rows(dim, &exact(at.0, at.1), &exact(&own, from), add, 0.0, &Budget::new(100))?;
        Some(made.cells.iter().map(|c| c.0).collect())
    }

    #[test_case(false => vec![1., 0., 3., 0.]; "left")]
    #[test_case(true => vec![2., 0., 3., 1.]; "right")]
    fn in_an_order(right: bool) -> Vec<f64> {
        let rows = exact(&[2, 3], &[0., 1., 3., 4., 5., 6.]);
        let made = rows.searched(&exact(&[2, 2], &[1., -1., 9., 4.]), right, &Budget::new(100)).unwrap();
        made.cells.iter().map(|c| c.0).collect()
    }

    #[test]
    fn so_far() {
        let line = [(1., 0.), (0., 0.), (3., 0.1)];
        assert_eq!(running(&line, |a, b| (a.0 + b.0, a.1 + b.1)), [(1., 0.), (1., 0.), (4., 0.1)]);
        assert_eq!(running(&line, |a, b| (a.0.max(b.0), a.1.max(b.1))), [(1., 0.), (1., 0.), (3., 0.1)]);
    }
}
