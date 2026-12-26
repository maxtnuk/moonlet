//! The operations of tensors that `compute::made` does not need, because programs do not use them for numbers without an input. Each cell comes
//! with how far a run can be from it, as there. Both sides use these: the system, whose axes have names, and the run, whose dimensions have none.

use std::cell::Cell as Counter;
use crate::cells::{Cell, Cells, fitted, rounded};
use crate::system::points::NEAR;

/// How many steps are done at most, in all of an answer. A product of `[16, 64]` and `[64, 64]` has 65,536.
pub(crate) struct Budget {
    left: Counter<usize>,
    short: Counter<bool>,
}

impl Budget {
    pub(crate) fn new(steps: usize) -> Budget {
        Budget { left: Counter::new(steps), short: Counter::new(false) }
    }

    /// Whether something was not computed for want of steps.
    pub(crate) fn was_short(&self) -> bool {
        self.short.get()
    }

    /// Takes so many steps. `None` if fewer are left.
    pub(crate) fn take(&self, steps: usize) -> Option<()> {
        let left = self.left.get().checked_sub(steps);
        match left {
            Some(n) => self.left.set(n),
            None => self.short.set(true),
        }
        left.map(|_| ())
    }
}

/// Whether two numbers cannot be the same but for what rounding does. `most`: the largest number next to them.
pub(crate) fn differ(a: Cell, b: Cell, most: f64) -> bool {
    let ((a, ea), (b, eb)) = (a, b);
    // nothing is said of what is not known
    !(a.is_nan() || b.is_nan() || ea.is_nan() || eb.is_nan()) && a != b && (a.is_infinite() || b.is_infinite() || (a - b).abs() > 4.0 * (ea + eb) + NEAR * most)
}

/// `op` is one of `lt`, `le`, `gt`, `ge`, `eq` and `ne`.
pub(crate) fn holds(op: &str, a: f64, b: f64) -> bool {
    match op {
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        "ge" => a >= b,
        "eq" => a == b,
        _ => a != b,
    }
}

/// The largest cell that is a number.
pub(crate) fn most(cells: &[Cell]) -> f64 {
    cells.iter().map(|c| c.0.abs()).filter(|n| n.is_finite()).fold(0.0, f64::max)
}

/// Whether a number is another one than 0. What was rounded can be 0 in a run and not here, or the other way round.
fn truth((v, e): Cell) -> Option<bool> {
    if v != 0.0 && v.abs() > e { Some(true) } else { ((v, e) == (0.0, 0.0)).then_some(false) }
}

impl Cells {
    /// Which cells are true, or if `of` is false, which ones are false. A cell is no number if that is not known.
    pub(crate) fn truths(&self, of: bool) -> Cells {
        Cells::of(self.shape.clone(), self.cells.iter().map(|c| (truth(*c).map_or(f64::NAN, |t| f64::from(t == of)), 0.0)).collect())
    }

    /// Cell by cell, where a dimension of one cell goes with all of the other operand.
    pub(crate) fn both(&self, op: &str, digit: f64, shape: &[usize], y: &Cells) -> Option<Cells> {
        cell(op, digit, (1.0, 0.0), (1.0, 0.0))?;
        let made = Cells::new(shape, |i| cell(op, digit, self.at(&i), y.at(&i)).expect("the operation is known"))?;
        // f64::max and min take the other number for one that is none
        let lost = matches!(op, "maximum" | "minimum") && self.cells.iter().chain(&*y.cells).any(|c| c.0.is_nan());
        (!lost).then_some(made)
    }

    /// `x & y` and `x | y`, where every number but 0 is true. A cell is no number if it is not known.
    pub(crate) fn joined(&self, and: bool, shape: &[usize], y: &Cells) -> Option<Cells> {
        Cells::new(shape, |i| {
            let made = match (truth(self.at(&i)), truth(y.at(&i))) {
                // one of them decides: a 0 for `&`, and any other number for `|`
                (Some(a), _) | (_, Some(a)) if a != and => Some(a),
                (Some(_), Some(_)) => Some(and),
                _ => None,
            };
            (made.map_or(f64::NAN, f64::from), 0.0)
        })
    }

    pub(crate) fn both_within(&self, op: &str, digit: f64, shape: &[usize], y: &Cells, budget: &Budget) -> Option<Cells> {
        budget.take(shape.iter().product())?;
        self.both(op, digit, shape, y)
    }

    /// Each cell with the same number.
    pub(crate) fn mapped(&self, op: &str, digit: f64, n: f64) -> Option<Cells> {
        self.both(op, digit, &self.shape, &Cells::text(n, digit))
    }

    /// `Σ x ⊙ y`. Each dimension of an operand has a label, and the labels that are not in `out` are summed over.
    pub(crate) fn product(x: (&Cells, &[usize]), y: (&Cells, &[usize]), out: &[usize], digit: f64, budget: &Budget) -> Option<Cells> {
        let mut labels: Vec<usize> = out.to_vec();
        labels.extend(x.1.iter().chain(y.1).filter(|l| !out.contains(l)));
        let mut seen = vec![];
        labels.retain(|l| !seen.contains(l) && { seen.push(*l); true });
        let size = |l: usize| [x, y].iter().flat_map(|(c, own)| own.iter().zip(&c.shape)).filter(|(k, _)| **k == l).map(|(_, n)| *n).max();
        let sizes: Vec<usize> = labels.iter().map(|l| size(*l)).collect::<Option<_>>()?;
        let step = |(c, own): (&Cells, &[usize]), l: usize| {
            let k = own.iter().position(|o| *o == l)?;
            (c.shape[k] > 1).then(|| c.shape[k + 1..].iter().product::<usize>())
        };
        let steps: Vec<(usize, usize)> = labels.iter().map(|l| (step(x, *l).unwrap_or(0), step(y, *l).unwrap_or(0))).collect();
        budget.take(sizes.iter().product())?;
        // where the cells of both are for each combination of these labels, the last one first
        let places = |of: std::ops::Range<usize>| {
            let mut all = vec![(0, 0)];
            for k in of {
                let (p, q) = steps[k];
                all = all.iter().flat_map(|(a, b)| (0..sizes[k]).map(move |i| (a + i * p, b + i * q))).collect();
            }
            all
        };
        let (outer, inner) = (places(0..out.len()), places(out.len()..labels.len()));
        let cells = outer.iter().map(|(a, b)| {
            let (mut v, mut e, mut size) = (0.0, 0.0, 0.0);
            for (i, j) in &inner {
                let ((p, ep), (q, eq)) = (x.0.cells[a + i], y.0.cells[b + j]);
                v += p * q;
                e += p.abs() * eq + q.abs() * ep;
                size += (p * q).abs();
            }
            (v, e + 2.0 * digit * size)
        });
        Some(Cells::of(sizes[..out.len()].to_vec(), cells.collect()))
    }

    /// Each line along a dimension for itself. All of them must become equally long.
    pub(crate) fn lines(&self, dim: usize, budget: &Budget, mut f: impl FnMut(&[Cell]) -> Option<Vec<Cell>>) -> Option<Cells> {
        budget.take(self.cells.len())?;
        let (n, inner) = (*self.shape.get(dim)?, self.shape[dim + 1..].iter().product::<usize>());
        let outer = self.cells.len().checked_div(n * inner)?;
        let made: Vec<Vec<Cell>> = (0..outer * inner).map(|k| {
            let first = k / inner * inner * n + k % inner;
            f(&(0..n).map(|i| self.cells[first + i * inner]).collect::<Vec<_>>())
        }).collect::<Option<_>>()?;
        let long = made.first()?.len();
        let cells = (0..outer * long * inner).map(|k| made[k / (inner * long) * inner + k % inner][k / inner % long]).collect();
        let mut shape = self.shape.clone();
        shape[dim] = long;
        Some(Cells::of(shape, cells))
    }
}

pub(crate) fn softmax(line: &[Cell], digit: f64) -> Vec<Cell> {
    let top = line.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
    let all: f64 = line.iter().map(|c| (c.0 - top).exp()).sum();
    let off = line.iter().filter(|c| c.0.is_finite()).map(|c| c.1).fold(0.0, f64::max);
    line.iter().map(|(v, _)| {
        let p = (v - top).exp() / all;
        // for f32 the smallest ones are 0, and their logarithm is not known
        let gone = if v.is_finite() { 1e-36 } else { 0.0 };
        (p, if p == 0.0 { gone } else { gone + p * (2.0 * off + digit * (v - top).abs() + 4.0 * digit) })
    }).collect()
}

pub(crate) fn summed(line: &[Cell], digit: f64) -> Cell {
    (line.iter().map(|c| c.0).sum(), line.iter().map(|c| c.1 + digit * c.0.abs()).sum())
}

pub(crate) fn largest(line: &[Cell]) -> Option<Cell> {
    let v = line.iter().map(|c| c.0).reduce(f64::max)?;
    Some((v, line.iter().map(|c| c.1).fold(0.0, f64::max)))
}

/// The `k` largest cells in order. These are known even if some of them are the same.
pub(crate) fn highest(line: &[Cell], k: usize) -> Option<Vec<Cell>> {
    if k > line.len() || line.iter().any(|c| c.0.is_nan() || c.1.is_nan()) {
        return None;
    }
    let off = line.iter().map(|c| c.1).fold(0.0, f64::max);
    let mut all: Vec<f64> = line.iter().map(|c| c.0).collect();
    all.sort_by(|a, b| b.total_cmp(a));
    // rounding does not make infinity of another cell
    Some(all[..k].iter().map(|v| (*v, if v.is_infinite() { 0.0 } else { off })).collect())
}

/// The places of the `k` largest cells. If two of them are so close that a run can have them in another order, it can be any place.
pub(crate) fn best(line: &[Cell], k: usize) -> Option<Vec<Cell>> {
    places(line, k, false)
}

/// `stable`: of two exact numbers that are the same, the one that comes first in the line stays the first.
pub(crate) fn places(line: &[Cell], k: usize, stable: bool) -> Option<Vec<Cell>> {
    let mut order: Vec<usize> = (0..line.len()).collect();
    // -0 is the same number as 0
    order.sort_by(|a, b| (line[*b].0 + 0.0).total_cmp(&(line[*a].0 + 0.0)));
    if k > line.len() || line.iter().any(|c| c.0.is_nan() || c.1.is_nan()) {
        return None;
    }
    let most = most(line);
    let same = |a: Cell, b: Cell| stable && a == b && a.1 == 0.0;
    let close = |a: usize| order.get(a + 1).is_some_and(|b| !differ(line[order[a]], line[*b], most) && !same(line[order[a]], line[*b]));
    Some((0..k).map(|a| (order[a] as f64, if close(a) || a > 0 && close(a - 1) { line.len() as f64 } else { 0.0 })).collect())
}

pub(crate) fn cell(op: &str, digit: f64, x: Cell, y: Cell) -> Option<Cell> {
    let ((a, ea), (b, eb)) = (x, y);
    let (v, e) = match op {
        "silu" => {
            let s = 1.0 / (1.0 + (-a).exp());
            // the slope is s + a · s · (1 − s), which is at most 1.1, and left of −3 smaller the further left it is
            let near = a + ea;
            let slope = if near < -3.0 { near.exp() * (1.0 - near) } else { 1.1 };
            // of a large number the exponential hardly counts
            (a * s, slope * ea + digit * (a * s).abs() * (2.0 + a.abs() * (1.0 - s)))
        }
        "sigmoid" => {
            let s = 1.0 / (1.0 + (-a).exp());
            // the slope is s · (1 − s), which is largest at 0
            (s, (-(a.abs() - ea).max(0.0)).exp().min(0.25) * ea + digit * s * (2.0 + a.abs() * (1.0 - s)))
        }
        "softplus" => {
            let v = a.max(0.0) + (-a.abs()).exp().ln_1p();
            // of a large number a program can give the number itself, as `softplus` of PyTorch does above 20
            (v, ea + digit * v * (2.0 + a.abs().min(1.0)) + if a >= 15.0 { (-a).exp() } else { 0.0 })
        }
        // near 0 a root is much further off than its number: √0.0001 is 0.01
        "sqrt" => (a.sqrt(), if ea == 0.0 { 0.0 } else { (ea / (2.0 * a.sqrt())).min(ea.sqrt()) }),
        "abs" => (a.abs(), ea),
        // only for numbers that are not rounded: the floors of 1.999 and 2.001 are not the same
        "floor_divide" => (if ea + eb == 0.0 { (a / b).floor() } else { f64::NAN }, 0.0),
        // as far off as the one that is chosen, if the other one is far away from it
        "maximum" | "minimum" => {
            let first = (a > b) == (op == "maximum");
            let far = (a - b).abs() > 4.0 * (ea + eb);
            (if first { a } else { b }, if !far { ea.max(eb) } else if first { ea } else { eb })
        }
        _ => return crate::cells::cell(op, digit, x, y),
    };
    let finite = a.is_finite() && b.is_finite();
    let (v, e) = if finite { fitted((v, e), digit) } else { (v, e) };
    Some((v, if v.is_infinite() { 0.0 } else { e + rounded(v, digit) }))
}

impl Cells {

    /// The entries of `x` along `dim` with these numbers. `None` if there is no such entry. If a number is not known, it can be any of them.
    pub(crate) fn taken(&self, dim: usize, at: &Cells, budget: &Budget) -> Option<Cells> {
        let n = *self.shape.get(dim)?;
        if at.cells.iter().any(|(v, _)| v.fract() != 0.0 || *v < 0.0 || *v >= n as f64) {
            return None;
        }
        let shape = [&self.shape[..dim], &at.shape[..], &self.shape[dim + 1..]].concat();
        budget.take(shape.iter().product())?;
        Cells::new(&shape, |i| {
            let (k, off) = at.at(&i[dim..dim + at.shape.len()]);
            let entry = |k: usize| self.at(&[&i[..dim], &[k], &i[dim + at.shape.len()..]].concat());
            let own = entry(k as usize);
            if off == 0.0 { own } else { (own.0, (0..n).map(entry).fold(0.0, |far, c| far.max((c.0 - own.0).abs() + c.1 + own.1))) }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn exact(shape: &[usize], all: &[f64]) -> Cells {
        Cells::of(shape.to_vec(), all.iter().map(|v| (*v, 0.0)).collect())
    }

    fn numbers(c: &Cells) -> Vec<f64> {
        c.cells.iter().map(|c| c.0).collect()
    }

    /// Which places are known.
    #[test_case(&[(2.0, 0.0), (5.0, 0.0), (2.0, 0.0)], false => vec![Some(1), None, None]; "two that are the same")]
    #[test_case(&[(2.0, 0.0), (5.0, 0.0), (2.0, 0.0)], true => vec![Some(1), Some(0), Some(2)]; "two that are the same, and stay in their order")]
    #[test_case(&[(-0.0, 0.0), (5.0, 0.0), (0.0, 0.0)], true => vec![Some(1), Some(0), Some(2)]; "-0 before 0")]
    #[test_case(&[(2.0, 0.1), (5.0, 0.0), (2.0, 0.1)], true => vec![Some(1), None, None]; "two that rounding can turn round")]
    #[test_case(&[(2.0, 0.0), (5.0, 0.0), (2.0, 0.1)], true => vec![Some(1), None, None]; "one that was rounded")]
    fn order(line: &[Cell], stable: bool) -> Vec<Option<usize>> {
        places(line, line.len(), stable).unwrap().into_iter().map(|(v, off)| (off == 0.0).then_some(v as usize)).collect()
    }

    #[test]
    fn products() {
        let (x, y) = (exact(&[2, 3], &[1., 2., 3., 4., 5., 6.]), exact(&[3], &[1., 10., 100.]));
        let b = Budget::new(100);
        assert_eq!(numbers(&Cells::product((&x, &[0, 1]), (&y, &[1]), &[0], 0.0, &b).unwrap()), [321., 654.]);
        // the labels say what goes together, and not the order
        assert_eq!(numbers(&Cells::product((&x, &[1, 0]), (&exact(&[2], &[1., 10.]), &[1]), &[0], 0.0, &b).unwrap()), [41., 52., 63.]);
        assert_eq!(numbers(&Cells::product((&x, &[0, 1]), (&exact(&[2, 1], &[1., 10.]), &[0, 1]), &[1, 0], 0.0, &b).unwrap()), [1., 40., 2., 50., 3., 60.]);
        assert!(Cells::product((&x, &[0, 1]), (&y, &[1]), &[0], 0.0, &Budget::new(5)).is_none());
    }

    #[test_case(1.0, 2.0 => ["lt", "le", "ne"].to_vec(); "a smaller one")]
    #[test_case(2.0, 2.0 => ["le", "ge", "eq"].to_vec(); "the same number")]
    #[test_case(3.0, 2.0 => ["gt", "ge", "ne"].to_vec(); "a larger one")]
    #[test_case(f64::NAN, 2.0 => ["ne"].to_vec(); "no number")]
    fn comparisons(a: f64, b: f64) -> Vec<&'static str> {
        ["lt", "le", "gt", "ge", "eq", "ne"].into_iter().filter(|op| holds(op, a, b)).collect()
    }

    /// How far off the larger or the smaller one of two can be.
    #[test_case("maximum", (1e12, 1e5), (3., 0.) => (1e12, 1e5); "the larger one")]
    #[test_case("minimum", (1e12, 1e5), (3., 0.) => (3., 0.); "the smaller one")]
    #[test_case("maximum", (3., 0.), (4., 0.5) => (4., 0.5); "either of them")]
    #[test_case("maximum", (4., 0.), (3., 0.5) => (4., 0.5); "either of them the other way round")]
    #[test_case("maximum", (3., 0.), (3., 0.) => (3., 0.); "the same")]
    fn extremes(op: &str, x: Cell, y: Cell) -> Cell {
        cell(op, 0.0, x, y).unwrap()
    }

    /// The error covers what the function does to a number that is as far off as said.
    #[test_case("silu", -1000.0, 0.01 => true; "silu far on the left, where it is flat")]
    #[test_case("silu", -5.0, 3.0 => false; "silu on the left")]
    #[test_case("silu", -3.2, 0.5 => false; "silu across the bound")]
    #[test_case("silu", 1.0, 0.5 => false; "silu on the right")]
    #[test_case("sigmoid", -40.0, 0.5 => true; "sigmoid far on the left")]
    #[test_case("sigmoid", 6.0, 2.0 => false; "sigmoid on the right")]
    #[test_case("sigmoid", 0.5, 1.0 => false; "sigmoid around 0")]
    fn flat_functions(op: &str, v: f64, off: f64) -> bool {
        let at = |v| cell(op, 0.0, (v, 0.0), (0.0, 0.0)).unwrap().0;
        let (own, error) = cell(op, 0.0, (v, off), (0.0, 0.0)).unwrap();
        assert!((-10..=10).all(|k| (at(v + off * f64::from(k) / 10.0) - own).abs() <= error), "{error}");
        error < 1e-12
    }

    /// Of 0 and of a number that can be 0.
    #[test_case(true => [Some(0.), Some(0.), Some(0.), Some(1.), None, None, None]; "and")]
    #[test_case(false => [Some(0.), Some(1.), None, Some(1.), Some(1.), Some(1.), Some(1.)]; "or")]
    fn truths(and: bool) -> [Option<f64>; 7] {
        let open = (0.1, 0.2);
        let (x, y) = (Cells::of(vec![7], vec![(0., 0.), (0., 0.), (0., 0.), (3., 1.), (3., 1.), (f64::NAN, 0.), (0., 0.1)]), Cells::of(vec![7], vec![(0., 0.), (2., 0.), open, (-1., 0.), open, (1., 0.), (1., 0.)]));
        let made: Vec<Option<f64>> = x.joined(and, &[7], &y).unwrap().cells.iter().map(|c| (!c.0.is_nan()).then_some(c.0)).collect();
        made.try_into().unwrap()
    }

    #[test_case((0., 0.) => Some(false); "nothing")]
    #[test_case((0., 0.1) => None; "0 here and maybe not in a run")]
    #[test_case((0.1, 0.1) => None; "maybe 0 in a run")]
    #[test_case((-0.2, 0.1) => Some(true); "surely not 0")]
    #[test_case((f64::NEG_INFINITY, 0.) => Some(true); "infinity")]
    #[test_case((f64::NAN, 0.) => None; "no number")]
    fn a_truth(c: Cell) -> Option<bool> {
        let of = |not| Cells::of(vec![1], vec![c]).truths(not).cells[0].0;
        assert!(of(true).is_nan() && of(false).is_nan() || of(true) + of(false) == 1.0);
        assert_eq!(truth(c), (!of(true).is_nan()).then_some(of(true) == 1.0));
        truth(c)
    }

    #[test]
    fn each_line() {
        let x = exact(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let sum = |dim| numbers(&x.lines(dim, &Budget::new(99), |l| Some(vec![summed(l, 0.0)])).unwrap());
        assert_eq!((sum(0), sum(1), sum(2)), (vec![6., 8., 10., 12.], vec![4., 6., 12., 14.], vec![3., 7., 11., 15.]));
        let turned = x.lines(1, &Budget::new(99), |l| Some(l.iter().rev().copied().collect())).unwrap();
        assert_eq!(numbers(&turned), [3., 4., 1., 2., 7., 8., 5., 6.]);
    }

    #[test_case(&[3., 1., 2.], 2 => Some(vec![(0., 0.), (2., 0.)]); "in order")]
    #[test_case(&[3., 3., 2.], 1 => Some(vec![(0., 3.)]); "two are the same")]
    #[test_case(&[3., 2., 2.], 1 => Some(vec![(0., 0.)]); "the same after those that count")]
    #[test_case(&[3., 2., 2.], 2 => Some(vec![(0., 0.), (1., 3.)]); "the same as one that is left out")]
    #[test_case(&[f64::NEG_INFINITY, 2., f64::NEG_INFINITY], 2 => Some(vec![(1., 0.), (0., 3.)]); "hidden cells")]
    #[test_case(&[3., 2.], 3 => None; "more than there are")]
    fn the_largest(line: &[f64], k: usize) -> Option<Vec<Cell>> {
        best(&exact(&[line.len()], line).cells, k)
    }

    #[test_case(&[(0.0, 0.0), (0.0, 0.1), (-1.0, 0.0)], 2 => Some(vec![(0.0, 0.1), (0.0, 0.1)]); "the same twice")]
    #[test_case(&[(1.0, 0.0), (f64::NEG_INFINITY, 0.0), (3.0, 0.0)], 3 => Some(vec![(3.0, 0.0), (1.0, 0.0), (f64::NEG_INFINITY, 0.0)]); "in order")]
    #[test_case(&[(f64::NEG_INFINITY, 0.0), (3.0, 0.1)], 2 => Some(vec![(3.0, 0.1), (f64::NEG_INFINITY, 0.0)]); "a hidden cell beside one that was rounded")]
    #[test_case(&[(1.0, 0.0), (2.0, f64::NAN)], 1 => None; "a cell that can be anything")]
    #[test_case(&[(1.0, 0.0)], 2 => None; "more than there are")]
    fn the_highest(line: &[Cell], k: usize) -> Option<Vec<Cell>> {
        highest(line, k)
    }

    #[test_case((1.0, 0.0), (1.1, 0.0), 1.1 => true; "another number")]
    #[test_case((1.0, 0.0), (1.000001, 0.0), 1.0 => false; "digits")]
    #[test_case((1.0, 0.03), (1.1, 0.0), 1.1 => false; "within what rounding does")]
    #[test_case((0.0, 0.0), (0.01, 0.0), 1e4 => false; "next to a large number")]
    #[test_case((f64::NEG_INFINITY, 0.0), (1.0, 0.0), 1.0 => true; "a hidden cell")]
    #[test_case((f64::NAN, 0.0), (1.0, 0.0), 1.0 => false; "no number")]
    #[test_case((2.0, f64::NAN), (1.0, 0.0), 1.0 => false; "not known how far off")]
    fn numbers_that_differ(a: Cell, b: Cell, most: f64) -> bool {
        differ(a, b, most)
    }

    #[test]
    fn a_softmax_with_a_hidden_cell() {
        let p = softmax(&[(1.0, 0.0), (f64::NEG_INFINITY, 0.0), (1.0, 0.0)], 1e-7);
        assert_eq!((p[0].0, p[1], p[2].0), (0.5, (0.0, 0.0), 0.5));
    }

    #[test]
    fn entries() {
        let x = exact(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let b = Budget::new(99);
        assert_eq!(numbers(&x.taken(0, &exact(&[2], &[2., 0.]), &b).unwrap()), [5., 6., 1., 2.]);
        assert_eq!(numbers(&x.taken(1, &exact(&[1], &[1.]), &b).unwrap()), [2., 4., 6.]);
        // any of the rows, which are up to 4 apart
        assert_eq!(x.taken(0, &Cells::of(vec![1], vec![(0., 3.)]), &b).unwrap().cells[..], [(1., 4.), (2., 4.)]);
        assert!(x.taken(0, &exact(&[1], &[3.]), &b).is_none());
        assert!(x.taken(0, &exact(&[1], &[-1.]), &b).is_none());
    }

    /// `x + 1e6 - 1e6` in `f32` can be off by more than a digit of x.
    #[test]
    fn digits_that_are_lost() {
        let digit = f64::from(f32::EPSILON);
        let up = cell("add", digit, (0.3, 0.0), (1e6, 0.0)).unwrap();
        let down = cell("sub", digit, up, (1e6, 0.0)).unwrap();
        assert!(!differ(down, (0.31, 0.0), 0.31));
        assert!(differ(cell("add", digit, (0.3, 0.0), (0.0, 0.0)).unwrap(), (0.31, 0.0), 0.31));
        assert!(cell("sqrt", digit, (0.0, 1e-8), (0.0, 0.0)).unwrap().1 >= 1e-4);
    }
}
