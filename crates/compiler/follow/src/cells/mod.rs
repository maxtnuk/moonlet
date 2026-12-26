//! Cells of tensors as numbers, each with how far a run can be from it.
//!
//! Nothing here knows of a system or a run.

pub(crate) mod arith;
pub(crate) mod number;
pub(crate) mod placed;
pub(crate) mod solved;

use std::f64::consts::FRAC_2_SQRT_PI;
use std::rc::Rc;
use moonlet_runtime::erf;
use crate::cells::number::{is_whole, put};
use crate::system::points::NEAR;

/// Larger tensors are not computed: 4096 tokens with 64 cells each, or a mask of 512 × 512.
pub(crate) const CELLS: usize = 1 << 18;

/// A number as it is without rounding, and how far the run can be from it.
pub(crate) type Cell = (f64, f64);

#[derive(Debug, Clone)]
pub(crate) struct Cells {
    pub(crate) shape: Vec<usize>,
    pub(crate) cells: Rc<Vec<Cell>>,
}

/// How much one step rounds, relative to the number.
pub(crate) fn rounding(elem: &str) -> Option<f64> {
    Some(match elem {
        "f64" => f64::EPSILON,
        "f32" => f64::from(f32::EPSILON),
        "f16" => 2f64.powi(-10),
        "bf16" => 2f64.powi(-7),
        "i64" | "i32" | "int16" | "int8" | "uint8" | "bool" => 0.0,
        _ => return None,
    })
}

/// How far a number can move when a type rounds it. Whole numbers, numbers such as 0.5 and infinity do not move.
pub(crate) fn rounded(v: f64, digit: f64) -> f64 {
    let first = v.abs() / 2f64.powf(v.abs().log2().floor());
    if v == 0.0 || v.is_infinite() || digit == 0.0 || (first / digit).fract() == 0.0 { 0.0 } else { digit * v.abs() }
}

/// A cell that a type may not have. Where a number is too large, a run computes something else than the formula, which is not wrong because of that.
/// One that is too small can be 0 in a run.
pub(crate) fn fitted((v, e): Cell, digit: f64) -> Cell {
    let (low, high) = if digit == f64::EPSILON || digit == 0.0 { (1e-300, 1e300) } else if digit == 2f64.powi(-10) { (1e-4, 6e4) } else { (1e-36, 1e36) };
    if v.abs() > high { (f64::NAN, 0.0) } else if v != 0.0 && v.abs() < low { (v, e + low) } else { (v, e) }
}

/// Whether a type has this number, which is more than `fitted` takes. Masks have the smallest one, -3.4e38, instead of -∞.
fn is_end(v: f64, digit: f64) -> bool {
    let end = (2.0 - digit) * 2f64.powi(if digit == f64::EPSILON { 1023 } else if digit == 2f64.powi(-10) { 15 } else { 127 });
    v.abs() <= end && rounded(v, digit) == 0.0 && fitted((v, 0.0), digit).0.is_nan()
}

/// Whether `x + y` is `x`, because `x` is a number at the end of the type and `y` is less than its last digit.
fn swallows((v, e): Cell, y: Cell, digit: f64) -> bool {
    // a quarter of the digit is never more than half of the way to the next number
    e == 0.0 && y.0.abs() + y.1 < v.abs() * digit / 4.0 && is_end(v, digit)
}

/// Whether a number can be 0, or far off next to its size.
fn is_loose((v, e): Cell) -> bool {
    e >= v.abs() / 2.0 && e > 0.0
}

/// All indices of a shape, the last dimension first.
pub(crate) fn indices(shape: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    (0..shape.iter().product()).map(move |mut k| {
        let mut at = vec![0; shape.len()];
        for (a, n) in at.iter_mut().zip(shape).rev() {
            (*a, k) = (k % n, k / n);
        }
        at
    })
}

impl Cells {
    /// As many cells as the shape says, in its order.
    pub(crate) fn of(shape: Vec<usize>, cells: Vec<Cell>) -> Cells {
        Cells { shape, cells: Rc::new(cells) }
    }

    pub(crate) fn new(shape: &[usize], cell: impl FnMut(Vec<usize>) -> Cell) -> Option<Cells> {
        (shape.iter().product::<usize>() <= CELLS).then(|| Cells { shape: shape.to_vec(), cells: Rc::new(indices(shape).map(cell).collect()) })
    }

    /// The cell, where a dimension of one cell, or one that is not there, has the same everywhere.
    pub(crate) fn at(&self, index: &[usize]) -> Cell {
        let own = &index[index.len() - self.shape.len()..];
        self.cells[own.iter().zip(&self.shape).fold(0, |k, (i, n)| k * n + if *n == 1 { 0 } else { *i })]
    }

    pub(crate) fn reshaped(&self, shape: &[usize]) -> Option<Cells> {
        (shape.iter().product::<usize>() == self.cells.len()).then(|| Cells { shape: shape.to_vec(), cells: self.cells.clone() })
    }

    /// Half of the cells, if each is there twice along `dim`: `[1, 2, 1, 2]` if `first`, and otherwise `[1, 1, 2, 2]`.
    pub(crate) fn half(&self, dim: usize, first: bool) -> Option<Cells> {
        let n = *self.shape.get(dim)?;
        if n < 2 || !n.is_multiple_of(2) {
            return None;
        }
        let mut shape = self.shape.clone();
        shape[dim] = n / 2;
        let of = |i: &[usize], k: usize| {
            let mut i = i.to_vec();
            i[dim] = if first { i[dim] + k * n / 2 } else { 2 * i[dim] + k };
            self.at(&i)
        };
        indices(&shape).all(|i| of(&i, 0) == of(&i, 1)).then(|| Cells::new(&shape, |i| of(&i, 0)))?
    }

    /// The number, if it is only one.
    pub(crate) fn number(&self) -> Option<f64> {
        if let ([], [(n, _)]) = (&self.shape[..], &self.cells[..]) { Some(*n) } else { None }
    }

    /// The last cell, if it is known well enough to tell it from another number.
    pub(crate) fn last(&self) -> Option<f64> {
        self.cells.last().filter(|(v, e)| *e <= NEAR / 2.0 * v.abs()).map(|c| c.0)
    }

    /// A number in the text of a program. A type may not have it: 100000003 is 100000000 in f32. It gets the
    /// next one that it has, which is half a digit away at most.
    pub(crate) fn text(n: f64, digit: f64) -> Cells {
        Cells::of(vec![], vec![(n, rounded(n, digit) / 2.0)])
    }

    /// The cells as this type has them, or `None` if one of them is not known.
    pub(crate) fn put(self, elem: &str) -> Option<Cells> {
        let known = |(v, e): &Cell| !v.is_nan() && !e.is_nan();
        if self.cells.iter().all(|c| known(c) && put(elem, c.0) == Some(c.0)) {
            return Some(self);
        }
        let cells = self.cells.iter().map(|c| Some((put(elem, c.0).filter(|_| known(c))?, c.1))).collect::<Option<_>>()?;
        Some(Cells::of(self.shape, cells))
    }

    /// Whether both are the same but for what rounding does, and this one was not rounded much more than the other.
    pub(crate) fn is(&self, other: &Cells, elem: &str) -> bool {
        let digit = rounding(elem).unwrap_or(0.0);
        self.shape == other.shape && self.cells.iter().zip(&*other.cells).all(|((a, ea), (b, eb))| {
            // infinity is not close to anything
            a == b && ea <= eb || (a - b).is_finite() && (a - b).abs() <= 1e-6 * a.abs().max(b.abs()) + 1e-12 && *ea <= 16.0 * eb.max(digit * b.abs()) && !is_whole(elem)
        })
    }
}

/// What both sides compute cell by cell. An operation of one operand does not read `y`. `None` if the operation is not known here.
pub(crate) fn cell(op: &str, digit: f64, x: Cell, y: Cell) -> Option<Cell> {
    if op == "reciprocal" {
        return cell("div", digit, (1.0, 0.0), x);
    }
    let ((a, ea), (b, eb)) = (x, y);
    if matches!(op, "add" | "sub") && (swallows(x, y, digit) || swallows(y, x, digit)) {
        return Some((if swallows(x, y, digit) { a } else if op == "add" { b } else { -b }, 0.0));
    }
    let (v, e) = match op {
        "convert" => (a, ea),
        "add" => (a + b, ea + eb),
        "sub" => (a - b, ea + eb),
        "mul" => (a * b, a.abs() * eb + b.abs() * ea),
        "div" => (a / b, (ea + (a / b).abs() * eb) / b.abs()),
        "exp" => (a.exp(), a.exp() * ea),
        "log" => (a.ln(), if ea == 0.0 { 0.0 } else { ea / a.abs() }),
        // the slope is 2/√π · exp(−a²), which is largest at the end of the range that is next to 0
        "erf" => (erf(a), FRAC_2_SQRT_PI * (-(a.abs() - ea).max(0.0).powi(2)).exp() * ea),
        "cos" => (a.cos(), ea),
        "sin" => (a.sin(), ea),
        "pow" => (a.powf(b), a.powf(b).abs() * ((b * ea / a).abs() + if eb == 0.0 { 0.0 } else { a.ln().abs() * eb } + b.abs() * digit)),
        _ => return None,
    };
    let finite = a.is_finite() && b.is_finite();
    if finite && (is_loose(y) && op == "div" || is_loose(x) && op == "pow" && b < 0.0) {
        return Some((f64::NAN, 0.0));
    }
    // log 0 is −∞, and not only too large
    let exact = op == "log" && (a, ea) == (0.0, 0.0);
    // the exact product or sum of exact numbers is what every program gets
    let exact = exact || ea + eb == 0.0 && matches!(op, "convert" | "add" | "sub" | "mul") && is_end(v, digit);
    let (v, e) = if finite && !exact { fitted((v, e), digit) } else { (v, e) };
    // exp is never 0, so this one is only smaller than what f64 has
    let e = if op == "exp" && v == 0.0 && finite { 1e-300 } else { e };
    // 0 and infinity are not rounded
    Some((v, if v == 0.0 && e.is_nan() || v.is_infinite() && (a.is_infinite() || op == "log" && ea == 0.0) {
        0.0
    } else {
        // these are not computed exactly, whatever comes out
        e + match op {
            "exp" | "log" | "cos" | "sin" | "pow" => digit * v.abs(),
            // the erf of moonlet is up to 5 units off in f64
            "erf" => 3.0 * digit * v.abs(),
            _ => rounded(v, digit),
        }
    }))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(0.5 => true; "a half")]
    #[test_case(0.1 => false; "a tenth")]
    #[test_case(16777217.0 => false; "a digit more than f32 has")]
    #[test_case(f64::NEG_INFINITY => true; "minus infinity")]
    fn numbers_that_stay(n: f64) -> bool {
        rounded(n, f64::from(f32::EPSILON)) == 0.0
    }

    #[test_case("add", 3.0, f64::from(f32::MIN), "f32" => Some(f64::from(f32::MIN)); "a score and the smallest number")]
    #[test_case("add", f64::from(f32::MIN), 3.0, "f32" => Some(f64::from(f32::MIN)); "the other way round")]
    #[test_case("sub", 3.0, f64::from(f32::MAX), "f32" => Some(f64::from(f32::MIN)); "less the largest number")]
    #[test_case("sub", f64::from(f32::MIN), 3.0, "f32" => Some(f64::from(f32::MIN)); "a little less than the smallest one")]
    #[test_case("add", 15.0, -65504.0, "f16" => Some(-65504.0); "half of a digit is more")]
    #[test_case("add", 16.0, -65504.0, "f16" => None; "half of a digit")]
    #[test_case("add", f64::from(f32::MIN), f64::from(f32::MIN), "f32" => None; "twice the smallest number")]
    #[test_case("add", 3.0, -1e39, "f32" => None; "a number that f32 does not have")]
    #[test_case("add", 3.0, -(2f64.powi(130)), "f32" => None; "one that would have few digits")]
    #[test_case("add", 3.0, f64::from(f32::MIN), "bf16" => None; "the smallest number of another type")]
    #[test_case("mul", 1.0, f64::from(f32::MIN), "f32" => Some(f64::from(f32::MIN)); "a product")]
    #[test_case("mul", 1.5, f64::from(f32::MIN), "f32" => None; "a product that is too large")]
    #[test_case("mul", 1.1, 1.1e37, "f32" => None; "a product that is rounded")]
    fn beside_the_smallest_number(op: &str, a: f64, b: f64, elem: &str) -> Option<f64> {
        let (v, e) = cell(op, rounding(elem).unwrap(), (a, 0.0), (b, 0.0)).unwrap();
        (!v.is_nan()).then(|| assert_eq!(e, 0.0)).map(|()| v)
    }

    /// In f32, `exp(-200)` is 0 and `exp(200)` is infinity, and here they are not.
    #[test_case("exp", -4000.0 => (true, true); "smaller than any type has")]
    #[test_case("exp", -200.0 => (true, true); "smaller than f32 has")]
    #[test_case("exp", 200.0 => (false, false); "larger than f32 has")]
    #[test_case("exp", 20.0 => (true, false); "large")]
    #[test_case("convert", 0.0 => (true, false); "zero")]
    fn numbers_that_a_type_has(op: &str, x: f64) -> (bool, bool) {
        let digit = f64::from(f32::EPSILON);
        let made = cell(op, digit, (x, 0.0), (0.0, 0.0)).unwrap();
        (!made.0.is_nan(), is_loose(made))
    }

    /// What may be 0 in a run gives nothing that is known.
    #[test_case("div", (1e-20, 0.0), (1e-36, 1e-36) => true; "divided by it")]
    #[test_case("div", (1.0, 0.0), (1e-3, 1e-10) => false; "divided by a small number")]
    #[test_case("pow", (1e-40, 1e-36), (-0.5, 0.0) => true; "its inverse root")]
    #[test_case("pow", (1e-40, 1e-36), (0.5, 0.0) => false; "its root")]
    #[test_case("mul", (1e-40, 1e-36), (2.0, 0.0) => false; "twice")]
    fn numbers_that_may_be_0(op: &str, x: Cell, y: Cell) -> bool {
        cell(op, f64::from(f32::EPSILON), x, y).unwrap().0.is_nan()
    }

    pub(crate) fn made(shape: &[usize], cells: &[Cell]) -> Cells {
        Cells { shape: shape.to_vec(), cells: Rc::new(cells.to_vec()) }
    }

    #[test_case("f32", (1.0, 1e-7), (1.0, 1e-7) => true; "the same")]
    #[test_case("f32", (1.0 + 1e-9, 1e-7), (1.0, 1e-7) => true; "the last digit")]
    #[test_case("f32", (1.0 + 1e-5, 1e-7), (1.0, 1e-7) => false; "another number")]
    #[test_case("f32", (1.0, 1e-3), (1.0, 1e-7) => false; "a number that may be far off")]
    #[test_case("i32", (1.0, 0.0), (1.0 + 1e-9, 0.0) => false; "whole numbers")]
    #[test_case("f32", (f64::NEG_INFINITY, 0.0), (f64::NEG_INFINITY, 0.0) => true; "minus infinity")]
    #[test_case("f32", (f64::NEG_INFINITY, 0.0), (1.0, 0.0) => false; "minus infinity and a number")]
    fn compared(elem: &str, a: Cell, b: Cell) -> bool {
        made(&[1], &[a]).is(&made(&[1], &[b]), elem)
    }

    /// What can be off grows as far as the operation makes it.
    #[test_case("add", (1e8, 10.0), (-1e8, 0.0) => (0.0, 10.0); "digits that are gone")]
    #[test_case("mul", (3.0, 0.5), (4.0, 0.25) => (12.0, 2.75); "a product")]
    #[test_case("div", (8.0, 1.0), (4.0, 1.0) => (2.0, 0.75); "a quotient")]
    #[test_case("reciprocal", (4.0, 1.0), (0.0, 0.0) => (0.25, 0.0625); "one over a value")]
    #[test_case("exp", (0.0, 0.5), (0.0, 0.0) => (1.0, 0.5); "exp")]
    #[test_case("exp", (f64::NEG_INFINITY, 0.0), (0.0, 0.0) => (0.0, 0.0); "exp of minus infinity")]
    #[test_case("log", (1.0, 0.5), (0.0, 0.0) => (0.0, 0.5); "log")]
    #[test_case("log", (0.0, 0.0), (0.0, 0.0) => (f64::NEG_INFINITY, 0.0); "log of 0")]
    #[test_case("erf", (0.0, 0.5), (0.0, 0.0) => (0.0, FRAC_2_SQRT_PI / 2.0); "erf where it is steepest")]
    #[test_case("erf", (f64::NEG_INFINITY, 0.0), (0.0, 0.0) => (-1.0, 0.0); "erf of minus infinity")]
    #[test_case("pow", (2.0, 0.0), (3.0, 0.0) => (8.0, 0.0); "a power")]
    fn errors(op: &str, x: Cell, y: Cell) -> Cell {
        cell(op, 0.0, x, y).unwrap()
    }

    /// 0.8427007929497148 is between 1/2 and 1, where a unit is 2⁻⁵³.
    #[test]
    fn erf_is_off_by_five_units() {
        assert!(cell("erf", f64::EPSILON, (1.0, 0.0), (0.0, 0.0)).unwrap().1 >= 5.0 * 2f64.powi(-53));
    }

    #[test_case(3.0, "f32" => 0.0; "a whole number")]
    #[test_case(0.375, "bf16" => 0.0; "a short fraction")]
    #[test_case(257.0, "bf16" => 2f64.powi(-7) * 257.0; "a whole number that is too long")]
    #[test_case(16_777_217.0, "f32" => f64::from(f32::EPSILON) * 16_777_217.0; "one that is too long for f32")]
    #[test_case(0.0, "f32" => 0.0; "zero")]
    fn exact(v: f64, elem: &str) -> f64 {
        rounded(v, rounding(elem).unwrap())
    }
}
