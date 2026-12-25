//! A few random numbers for each value of a system, as if it had only these cells. Two values with other numbers are not the same.

use moonlet_runtime::erf;
use moonlet_same::{Expr, Id};
use std::collections::BTreeSet;
use crate::cells::number::number_of;
use crate::system::Program;
use crate::system::chains::{Linear, Reader};

/// How many random numbers each input gets, for each half of an axis that is rotated. A softmax and an rmsnorm need several cells.
const EACH: usize = 3;

pub(crate) const CELLS: usize = 2 * EACH;

/// Numbers that differ by less, next to the largest, can come from digits that a program wrote or left out.
pub(crate) const NEAR: f64 = 5e-6;

/// First the cells of one half, and then of the other. A value without a rotated axis has the same in both.
pub(crate) type Point = [f64; CELLS];

/// Numbers that look random, and are the same each time.
fn random(id: Id, rotated: bool) -> Point {
    std::array::from_fn(|k| {
        let mut x = (id * CELLS + if rotated { k } else { k % EACH } + 1) as u64;
        for _ in 0..3 {
            x = (x ^ (x >> 31)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let n = (x >> 11) as f64 / (1u64 << 53) as f64;
        if x & 1 == 0 { 0.4 + n } else { -0.4 - n }
    })
}

/// The other half of the same cell.
pub(crate) fn half(k: usize) -> usize {
    (k + EACH) % CELLS
}

/// `over`: whether the operation is over the axis that is rotated.
pub(crate) fn computed(op: &str, attrs: &[String], x: Point, y: Option<Point>, over: bool) -> Option<Point> {
    let each = |f: fn(f64) -> f64| Some(x.map(f));
    let both = |f: fn(f64, f64) -> f64| y.map(|y| std::array::from_fn(|k| f(x[k], y[k])));
    // the sum over the cells that a softmax sees next to this one
    let sum = |x: Point| -> Point { std::array::from_fn(|k| (0..CELLS).filter(|j| over || j / EACH == k / EACH).map(|j| x[j]).sum()) };
    let made: Point = match op {
        "convert" | "rename" | "flatten" | "unflatten" | "lookup" | "select" | "causal_inf" => Some(x),
        "scale" => number_of(attrs, "by").map(|n| x.map(|v| v * n)),
        "offset" => number_of(attrs, "by").map(|n| x.map(|v| v + n)),
        "silu" => each(|v| v / (1.0 + (-v).exp())),
        "exp" => each(f64::exp),
        "log" => each(f64::ln),
        "erf" => each(erf),
        "reciprocal" => each(f64::recip),
        "cos" => each(f64::cos),
        "sin" => each(f64::sin),
        "sqrt" => each(f64::sqrt),
        "clamp_min" => number_of(attrs, "by").map(|n| x.map(|v| v.max(n))),
        "clamp_max" => number_of(attrs, "by").map(|n| x.map(|v| v.min(n))),
        "rotate_half" => Some(std::array::from_fn(|k| if k < EACH { -x[half(k)] } else { x[half(k)] })),
        "matmul" if over => both(|a, b| a * b).map(|p: Point| std::array::from_fn(|k| p[k] + p[half(k)])),
        "mul" | "matmul" => both(|a, b| a * b),
        "add" => both(|a, b| a + b),
        "sub" => both(|a, b| a - b),
        "div" => both(|a, b| a / b),
        "maximum" => both(f64::max),
        "minimum" => both(f64::min),
        "softmax" => {
            let all = sum(x.map(f64::exp));
            Some(std::array::from_fn(|k| x[k].exp() / all[k]))
        }
        "rmsnorm" => number_of(attrs, "eps").map(|eps| {
            let (all, n) = (sum(x.map(|v| v * v)), if over { CELLS } else { EACH });
            std::array::from_fn(|k| x[k] / (all[k] / n as f64 + eps).sqrt())
        }),
        _ => None,
    }?;
    // where numbers end, everything looks equal or nothing does
    made.iter().all(|v| v.abs() < 1e9).then_some(made)
}

impl Program {
    pub(crate) fn all_points(&self) -> Vec<Option<Point>> {
        let mut all: Vec<Option<Point>> = vec![];
        for (id, e) in self.whole.all().iter().enumerate() {
            let halves = |axis: &str| self.halves.get(axis);
            let mut attrs = e.attrs.iter().map(|a| a.trim_start_matches("over=").trim_start_matches("axis="));
            all.push(match (self.tables.last(id), &e.reads[..]) {
                // the last cell stays the last one, whatever the shape. The run does not say which dimension is rotated
                (Some(n), _) => self.axes(id).iter().filter_map(|a| halves(a.0)).all(|d| self.tables.last_but(id, d) == Some(n)).then_some([n; CELLS]),
                // nothing is known of the numbers that a function gives, but the same ones come from the same arguments. In any order, since it could be a sum
                (None, reads) if self.functions.contains(&e.op) => {
                    let mut seed = reads.to_vec();
                    seed.sort_unstable();
                    let same = |f: &Expr| {
                        let mut own = f.reads.clone();
                        own.sort_unstable();
                        (&f.op, &f.attrs, f.result, &own) == (&e.op, &e.attrs, e.result, &seed)
                    };
                    let first = self.whole.all().iter().position(same).expect("it is one itself");
                    Some(random(first, self.axes(id).iter().any(|a| halves(a.0).is_some())))
                }
                // these numbers are neither 0 nor 1
                (None, []) if self.truths.contains(&id) => None,
                (None, []) if e.op == "input" => Some(random(id, self.axes(id).iter().any(|a| halves(a.0).is_some()))),
                (None, [x, more @ ..]) if e.result == 0 => all[*x].and_then(|x| {
                    let over = attrs.clone().any(|a| halves(a).is_some());
                    match (e.op.as_str(), more) {
                        // of a mask and of a lookup only the first operand counts
                        ("causal_inf", _) => Some(x),
                        ("lookup", _) => (!over).then_some(x),
                        ("select", _) if over => {
                            let (size, index) = (halves(attrs.next()?)?, attrs.next()?.strip_prefix("index=")?.parse::<usize>().ok()?);
                            // `select x axis=r index=1` of {j:4, r:2} is the second half. It has no rotated axis, so it is the same in both halves of its own
                            (size.inner == 1).then(|| std::array::from_fn(|k| x[k % EACH + EACH * index]))
                        }
                        (_, []) => computed(&e.op, &e.attrs, x, None, over),
                        (_, [y]) => computed(&e.op, &e.attrs, x, Some(all[*y]?), over),
                        _ => None,
                    }
                }),
                _ => None,
            });
        }
        all
    }
}

/// Which values of the system have no numbers because of a sum, the largest cells along an axis, a `cut` or a `join`, a root or logarithm of a negative one, or an input of `truths`. That a tensor of the run is none of these cannot be said.
pub(crate) fn blind(all: &[Expr], points: &[Option<Point>], truths: &BTreeSet<Id>) -> Vec<bool> {
    let mut blind: Vec<bool> = vec![];
    for (id, (e, p)) in all.iter().zip(points).enumerate() {
        blind.push(p.is_none() && (truths.contains(&id) || matches!(e.op.as_str(), "sqrt" | "log" | "sum" | "amax" | "topk" | "top_k" | "cut" | "join") || e.reads.iter().any(|r| blind[*r])));
    }
    blind
}

/// Whether these can be the same but for digits.
pub(crate) fn near(a: &Point, b: &Point) -> bool {
    let most = a.iter().chain(b).fold(0.0, |m: f64, v| m.max(v.abs()));
    a.iter().zip(b).all(|(a, b)| (a - b).abs() <= NEAR * most)
}

/// What an operation reads of its operand: `softmax(x + 1)` is `softmax(x)`.
pub(crate) fn read(op: &str, x: Point) -> Point {
    if op == "softmax" { std::array::from_fn(|k| x[k] - x[k / EACH * EACH]) } else { x }
}

impl Program {
    /// Whether `x · by + plus` can be one of the values `there` that the system reads.
    pub(crate) fn is_read(&self, reader: Reader, there: &[Id], x: Id, l: &Linear) -> bool {
        let op = if let Reader::Line(op) = reader { op } else { "" };
        let Some(at) = self.points[x].map(|x| read(op, x.map(|v| v * l.by + l.plus))) else { return false };
        there.iter().filter_map(|id| self.points[*id]).any(|own| near(&read(op, own), &at))
    }

    /// Whether two values of the system look like the same numbers in two formulas, such as a bound of -0.5, and the same one twice. None if that is
    /// not known because of a sum or a root.
    pub(crate) fn look_equal(&self, a: Id, b: Id) -> Option<bool> {
        let all = self.whole.all();
        if all[a].elem != all[b].elem {
            return Some(false);
        }
        match (self.points[a], self.points[b]) {
            (Some(x), Some(y)) => Some(near(&x, &y)),
            _ => (!self.blind[a] && !self.blind[b]).then_some(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn value(op: &str, x: Point, y: Point, over: bool) -> Point {
        computed(op, &[], x, Some(y), over).unwrap()
    }

    /// What is equal for all numbers has to be so here.
    #[test]
    fn formulas() {
        let (x, w, u) = (random(1, true), random(2, true), random(3, true));
        let (bracket, apart) = (value("matmul", value("add", x, w, false), u, true), value("add", value("matmul", x, u, true), value("matmul", w, u, true), false));
        assert!(near(&bracket, &apart));
        let turned = |x| value("rotate_half", x, x, false);
        assert_eq!(turned(turned(x)), x.map(|v| -v));
        // two vectors that are turned by one angle have the same product
        let rope = |x: Point, a: f64| value("add", x.map(|v| v * a.cos()), turned(x).map(|v| v * a.sin()), false);
        assert!(near(&value("matmul", rope(x, 0.7), rope(w, 0.7), true), &value("matmul", x, w, true)));
        assert!(!near(&value("matmul", rope(x, 0.7), rope(w, 0.8), true), &value("matmul", x, w, true)));
        assert!(near(&value("reciprocal", x, x, false), &value("div", [1.0; CELLS], x, false)));
        // softmax(x + 1) is softmax(x), and that of 2 · x is not
        let read = |x| read("softmax", x);
        assert!(near(&read(x.map(|v| v + 1.0)), &read(x)) && !near(&read(x.map(|v| v * 2.0)), &read(x)));
        assert!(near(&value("softmax", x.map(|v| v + 1.0), x, false), &value("softmax", x, x, false)));
    }

    #[test_case(false => true; "a value without a rotated axis has the same in both halves")]
    #[test_case(true => false; "one with it has others")]
    fn both_halves(rotated: bool) -> bool {
        let x = random(5, rotated);
        (0..EACH).all(|k| x[k] == x[half(k)])
    }
}
