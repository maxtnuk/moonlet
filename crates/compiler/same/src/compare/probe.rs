//! Whether the result of an expression changes when one value in it does, with a number in the place of every tensor.
//!
//! Two ways from an input to a result can cancel out, as those of `v` in `(w + v) - v`, `w · v - v · w` and `cos(v) - cos(-v)`. For inputs of
//! which all cells are the same number, most instructions do on that number what they do on a cell, and a `matmul` multiplies by the size of its
//! axis. What is equal for all inputs is equal for these too. So a result that changes does depend on the value, except for what
//! [`Proof::needs`](super::proof::Proof) looks at: a `softmax` and a `rmsnorm` would make the same of all such inputs, and are other functions here.

use super::proof::LINEAR;
use super::stacked::STACK;
use crate::expr::{Expr, Exprs, Id};
use std::collections::{HashMap, HashSet};

pub(super) struct Probe<'a> {
    exprs: &'a Exprs,
    /// The expressions behind the result, each after those that it reads.
    lines: Vec<Id>,
    /// The sizes of the axes in relation to the largest one. `None`: several axes have the name.
    sizes: HashMap<&'a str, Option<f64>>,
    /// Sums and products of what a `rotate_half` makes. A second one makes `-x` of `x`, which one number for all cells cannot show.
    turned: HashSet<Id>,
    /// How many axes a value has, if that is known.
    pub(super) axes: &'a HashMap<Id, usize>,
}

impl<'a> Probe<'a> {
    pub(super) fn new(exprs: &'a Exprs, result: Id, sizes: &'a [(String, usize)], axes: &'a HashMap<Id, usize>) -> Probe<'a> {
        let lines: Vec<Id> = exprs.between(&Default::default(), &[result]).into_iter().collect();
        // the parts of an axis have their sizes where they are cut
        let parts = lines.iter().flat_map(|id| &exprs.get(*id).attrs).filter_map(|a| a.split_once(':')).filter_map(|(a, n)| Some((a, n.parse().ok()?)));
        let mut found: HashMap<&str, Option<usize>> = HashMap::new();
        for (axis, n) in sizes.iter().map(|(a, n)| (a.as_str(), *n)).chain(parts) {
            let size = found.entry(axis).or_insert(Some(n));
            *size = size.filter(|m| *m == n);
        }
        let mut turned = HashSet::new();
        for id in &lines {
            let e = exprs.get(*id);
            if e.op == "rotate_half" || LINEAR.contains(&e.op.as_str()) && e.reads.iter().any(|r| turned.contains(r)) {
                turned.insert(*id);
            }
        }
        let largest = found.values().flatten().copied().max().unwrap_or(1).max(1) as f64;
        Probe { exprs, lines, sizes: found.into_iter().map(|(a, n)| (a, n.map(|n| n as f64 / largest))).collect(), turned, axes }
    }

    /// Whether the result is another one if the values `of` are.
    pub(super) fn moves(&self, of: &dyn Fn(Id) -> bool) -> bool {
        let parts = |e: &Expr| match e.op.as_str() {
            "update" => 2,
            op if op == "join" || op == STACK => e.reads.len(),
            _ => 1,
        };
        let several = self.lines.iter().map(|id| parts(self.exprs.get(*id))).max().unwrap_or(1);
        // it can be only another part that has the value
        let takes_part = self.lines.iter().any(|id| ["cut", "select", "lookup"].contains(&self.exprs.get(*id).op.as_str()));
        let other = |part: usize| {
            let ((a, m), (b, n)) = (self.result(part, &|id| of(id).then_some(0.9)), self.result(part, &|id| of(id).then_some(1.2)));
            // far more than rounding can do, and never so if one of them is infinite
            (a - b).abs() > 1e-11 * m.max(n)
        };
        if takes_part { (0..several).all(other) } else { (0..several).any(other) }
    }

    /// And how large a number on the way to it is at most, with all that it can be multiplied by later.
    fn result(&self, part: usize, given: &dyn Fn(Id) -> Option<f64>) -> (f64, f64) {
        let (mut largest, mut factors) = (1.0f64, 1.0f64);
        let mut all: HashMap<Id, f64> = HashMap::with_capacity(self.lines.len());
        for id in &self.lines {
            let value = given(*id).unwrap_or_else(|| self.value(*id, part, &all));
            // `max` would drop a NaN
            largest = if value.is_nan() { f64::INFINITY } else { largest.max(value.abs()) };
            factors *= by(self.exprs.get(*id)).filter(|_| self.exprs.get(*id).op == "scale").map_or(1.0, |n| n.abs().max(1.0));
            all.insert(*id, value);
        }
        (self.lines.last().map_or(f64::NAN, |id| all[id]), largest * factors)
    }

    fn value(&self, id: Id, part: usize, all: &HashMap<Id, f64>) -> f64 {
        let e = self.exprs.get(id);
        let read = |k: usize| all[&e.reads[k]];
        let by = || by(e).unwrap_or(f64::NAN);
        let size = |axis: &str| self.sizes.get(axis).copied().flatten().unwrap_or(f64::NAN);
        let over = || e.attrs.iter().find_map(|a| a.strip_prefix("over=")).map_or(f64::NAN, size);
        if let Some(n) = self.exprs.number(id) {
            return n as f64;
        }
        match e.op.as_str() {
            // positive, because some instructions are only defined for that. What is equal for all inputs is equal for these
            _ if e.input_name().is_some() => 0.5 + (id as f64 * 0.618_033_988_75).fract(),
            "position" => 0.7,
            "matmul" => read(0) * read(1) * e.attrs.iter().map(|a| size(a)).product::<f64>(),
            "mul" => read(0) * read(1),
            "add" => read(0) + read(1),
            "sub" => read(0) - read(1),
            "div" => read(0) / read(1),
            "scale" => read(0) * by(),
            "offset" => read(0) + by(),
            "maximum" => read(0).max(read(1)),
            "minimum" => read(0).min(read(1)),
            "clamp_min" => read(0).max(by()),
            "clamp_max" => read(0).min(by()),
            "sqrt" => read(0).sqrt(),
            "log" => read(0).ln(),
            "silu" => read(0) / (1.0 + (-read(0)).exp()),
            "exp" => read(0).exp(),
            "cos" => read(0).cos(),
            "sin" => read(0).sin(),
            "sum" => read(0) * over(),
            "sumsq" => read(0).powi(2) * over(),
            // one of the parts, the same one everywhere
            "join" => read(part.min(e.reads.len() - 1)),
            op if op == STACK => read(part.min(e.reads.len() - 1)),
            // all rows or none are written
            "update" => read(if part == 0 { 0 } else { 2 }),
            "topk" if e.result == 1 => 0.7,
            "rotate_half" if self.turned.contains(&e.reads[0]) => f64::NAN,
            "rename" | "flatten" | "unflatten" | "cut" | "select" | "lookup" | "convert" | "amax" | "topk" | "rotate_half" | "causal_inf" | "causal_zero" => read(0),
            // the same of `x` and `-x`, but for the sign
            "rmsnorm" => read(0).asinh(),
            // what is the same along the axis makes no difference
            "softmax" => (1.3 * all[&self.without_same(e.reads[0])] + 0.4).asinh(),
            _ => (0..e.reads.len()).map(|k| (k as f64 + 1.3) * read(k)).sum::<f64>().asinh() + e.result as f64 + 0.4,
        }
    }

    /// `x` of `x + 2`, and of `x + b` if `b` has fewer axes.
    fn without_same(&self, mut id: Id) -> Id {
        loop {
            let e = self.exprs.get(id);
            let full = |k: usize| self.axes.contains_key(&id) && e.reads.get(k).is_some_and(|r| self.axes.get(r) == self.axes.get(&id));
            id = match (e.op.as_str(), full(0), full(1)) {
                ("offset", ..) | ("add" | "sub", true, false) => e.reads[0],
                ("add", false, true) => e.reads[1],
                _ => return id,
            }
        }
    }
}

/// The number of `scale x by=2`.
fn by(e: &Expr) -> Option<f64> {
    e.attrs.iter().find_map(|a| a.strip_prefix("by=")?.parse().ok())
}
