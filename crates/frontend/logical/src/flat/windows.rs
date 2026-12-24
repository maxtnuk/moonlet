//! Windows as computations, so that a compiler needs no rule for them.
//!
//! The entries that a window has are looked up by their numbers. Those that would be before the first entry of the axis, or after the last
//! one, do not exist: the lookup reads an entry that does, and they are left out like the cells of a condition (see `conditions`).
//!
//! ```
//! let text = "\
//! conv(x : {tok:9, h:2}, w : {k:4, h}):
//!   return sum(window(x, tok -> tok, k:4, before=3) * w, over=k)
//! ";
//! let (flat, _) = moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap();
//! assert_eq!(flat.without_conditions().unwrap().to_string(), "\
//! conv(x : {tok:9, h:2} f32, w : {k:4, h:2} f32):
//!   tok_position = position(tok)
//!   k_position = position(k)
//!   tok_k = tok_position + k_position
//!   tok_k_offset = tok_k + -3
//!   tok_k_min = clamp_min(tok_k_offset, by=0)
//!   window_from = rename x {tok → tok_from}
//!   window = window_from[tok_from = tok_k_min]
//!   mul = window ⊙ w
//!   k_scale = k_position ⊙ -1
//!   k_scale_offset = k_scale + 3
//!   mul_causal = causal_zero(mul, tok_position, k_scale_offset)
//!   conv = sum over k (mul_causal)
//!   return conv
//! ");
//! ```

use crate::error::Problem;
use crate::flat::conditions::{Limit, Only, Rewriter};
use crate::flat::{Compute, Step, Value};
use crate::ops::signs;
use crate::syntax::Reach;
use moonlet::{Attr, Decimal};
use std::fmt::{self, Display, Formatter};

/// One end of the axis that windows are made of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Edge {
    Before(Reach),
    /// With the size of the axis.
    After(Reach, usize),
}

impl Display for Edge {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", if matches!(self, Edge::Before(_)) { "the entries before the first one" } else { "the entries after the last one" })
    }
}

/// As the attribute of an instruction. Positions are `i32`, so these are too.
fn decimal(n: i64) -> Decimal {
    Decimal::new(n as f64).expect("a whole number is a number")
}

impl Rewriter<'_> {
    /// Looks up the entries of the windows.
    pub(super) fn window(&mut self, s: &Step) -> Result<(), Box<Problem>> {
        let Compute::Window { input, from, to, by: (by, _), reach } = &s.compute else { unreachable!("only windows are given") };
        let mut all = self.of(input).to_vec();
        if let Some((c, _)) = all.iter().find(|(c, _)| c.axis == *from || c.seer() == from) {
            let why = format!("not supported yet: windows along {from}, but {} is about it", c.text());
            return Err(self.stop(s, &why, ""));
        }
        let size = self.size(from);
        let far = self.scaled(s, to, reach.stride, false);
        let near = self.scaled(s, by, reach.dilation, false);
        let axes = vec![(to.clone(), self.size(to)), (by.clone(), self.size(by))];
        let mut at = self.numbers(s, &format!("{to}_{by}"), axes.clone(), Compute::Add(far, near));
        at = self.with(s, "offset", "offset", at, -(reach.before as i64));
        if reach.before > 0 {
            at = self.with(s, "clamp_min", "min", at, 0);
            all.push((Limit { axis: by.clone(), limit: Only::Window { of: to.clone(), edge: Edge::Before(*reach) } }, false));
        }
        if let (Some(size), true) = (size, reach.after > 0) {
            at = self.with(s, "clamp_max", "max", at, size as i64 - 1);
            all.push((Limit { axis: by.clone(), limit: Only::Window { of: to.clone(), edge: Edge::After(*reach, size) } }, false));
        }
        // the numbers can have the axis `from` too, so that of the table needs another name
        let table = self.new_axis(from);
        let old = self.value(input);
        // a lookup gives the axes of the numbers first, so those before `from` are in the numbers too
        for (a, size) in old.axes.iter().take_while(|(a, _)| a != from).collect::<Vec<_>>().into_iter().rev() {
            let position = self.position(s, a);
            let none = self.with(s, "scale", "none", position, 0);
            let axes = [vec![(a.clone(), *size)], self.value(&at).axes].concat();
            at = self.numbers(s, &format!("{a}_{at}"), axes, Compute::Add(none, at));
        }
        let axes = old.axes.iter().map(|(a, n)| (if a == from { table.clone() } else { a.clone() }, *n)).collect();
        let moved = Value { name: self.fresh(&format!("{}_from", s.outputs[0].name)), axes, elem: old.elem };
        let moved = self.add(s, moved, Compute::Rename { input: input.clone(), from: from.clone(), to: table.clone(), until: None, same: None });
        self.keep(Step { compute: Compute::Lookup { table: moved, axis: table, ids: at }, ..s.clone() }, all);
        Ok(())
    }

    /// The numbers for which `causal_inf` and `causal_zero` leave out what is beyond an edge: those of the windows, and those inside of them.
    pub(super) fn edge(&mut self, s: &Step, of: &str, by: &str, edge: &Edge) -> (String, String) {
        match edge {
            // n * stride + k * dilation - before >= 0
            Edge::Before(r) => {
                let k = self.scaled(s, by, r.dilation, true);
                (self.scaled(s, of, r.stride, false), self.with(s, "offset", "offset", k, r.before as i64))
            }
            // n * stride + k * dilation - before <= size - 1
            Edge::After(r, size) => {
                let n = self.scaled(s, of, r.stride, true);
                (self.with(s, "offset", "offset", n, (size - 1 + r.before) as i64), self.scaled(s, by, r.dilation, false))
            }
        }
    }

    /// The positions of an axis times a number, or times its negative.
    fn scaled(&mut self, s: &Step, axis: &str, by: usize, negative: bool) -> String {
        let at = self.position(s, axis);
        self.with(s, "scale", "scale", at, if negative { -(by as i64) } else { by as i64 })
    }

    /// Whole numbers and another one. Nothing is added if that changes nothing.
    fn with(&mut self, s: &Step, op: &str, label: &str, x: String, by: i64) -> String {
        if (op, by) == ("scale", 1) || (op, by) == ("offset", 0) {
            return x;
        }
        let axes = self.value(&x).axes;
        let wish = format!("{}_{label}", x.trim_end_matches("_position").trim_end_matches("_offset"));
        self.numbers(s, &wish, axes, Compute::Op { def: signs()[op].clone(), inputs: vec![x], attrs: vec![Attr::Decimal(decimal(by))] })
    }

    fn size(&self, axis: &str) -> Option<usize> {
        self.flat.sizes.iter().find(|(a, _)| a == axis).map(|(_, n)| *n)
    }

    /// Another name for an axis, which no value of the program has. It is the same one each time.
    fn new_axis(&mut self, of: &str) -> String {
        if let Some((a, _)) = self.axes.iter().find(|(_, x)| *x == of) {
            return a.clone();
        }
        let used = |a: &str| self.flat.sizes.iter().chain(&self.flat.bounds).any(|(x, _)| x == a) || self.flat.symbolic.iter().any(|(x, _)| x == a);
        let mut name = format!("{of}_from");
        while used(&name) {
            name.push('_');
        }
        self.axes.insert(name.clone(), of.to_string());
        name
    }
}
