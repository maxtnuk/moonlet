//! Which cells of a run are NaN for sure.
//!
//! ```text
//! s = scores.masked_fill(hidden, -inf)    all cells of the first token are -inf
//! p = s.softmax(-1)                       its line is 0 / 0
//! y = p @ v                               and so are the cells that come from it
//! ```
//!
//! `Cells` have a NaN for what is not known, such as a number that is too large for its type, and a run can be right there. So this is found apart
//! from them. It begins only at what is NaN whatever the inputs are, and ends at each operation that is not known here: `nan_to_num` takes it away.

use std::collections::HashMap;
use std::rc::Rc;
use crate::cells::{Cell, Cells, rounding};
use crate::cells::number::elem;
use crate::log::{Arg, Call, Tensor};
use crate::log::views::{VIEWS, only_views};
use crate::replay::{Node, Open, Replay, index};
use crate::replay::computed::place;

/// Cells of a result that are NaN in the run, and numbers in the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NoNumber {
    /// The numbers of the cells, counted through the whole tensor. Never empty.
    pub(super) cells: Vec<usize>,
    pub(super) shape: Vec<usize>,
    pub(crate) from: Rc<Start>,
    pub(crate) masks: Vec<Mask>,
}

/// What can hide cells, and gives a NaN.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mask {
    pub(crate) rank: usize,
    pub(crate) place: String,
    /// The numbers of the tensors.
    pub(crate) reads: Vec<usize>,
    pub(crate) out: usize,
}

/// The line that made the first NaN.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Start {
    pub(crate) place: String,
    pub(crate) text: &'static str,
    pub(crate) help: &'static str,
}

const HIDDEN: (&str, &str) = ("a `softmax` over cells that are all `-inf` gives NaN", "leave at least one cell of each line that is not `-inf`: look at the mask, and whether each token sees itself");

const PRODUCT: (&str, &str) = ("0 times an infinite number is NaN", "put the infinite number only where it belongs, with `masked_fill` or `where`");

const SUM: (&str, &str) = ("infinite numbers are taken from each other, which gives NaN", "do this before the infinite numbers are there");

/// 1 for each cell that is NaN, and 0 for one of which that is not known.
#[derive(Debug, Clone)]
pub(super) struct Nan {
    cells: Cells,
    from: Rc<Start>,
}

/// Each cell of the result is NaN if one of the operands is so there.
const EACH: [&str; 28] = [
    "add", "sub", "rsub", "mul", "div", "neg", "abs", "exp", "log", "sqrt", "rsqrt", "square", "reciprocal", "erf", "cos", "sin", "tanh", "sigmoid", "silu", "gelu", "relu", "leaky_relu", "softplus", "maximum", "minimum",
    "clamp", "clamp_min", "clamp_max",
];

/// These give cells of their operand, or make one of several, so that with 1 for a NaN they give more than 0 where one is.
const MOVES: [&str; 12] = ["copy", "cat", "stack", "repeat", "_to_copy", "roll", "flip", "index_select", "sum", "mean", "amax", "cumsum"];

const NONE: Cell = (0.0, 0.0);

const ONE: Cell = (1.0, 0.0);

impl NoNumber {
    /// The place of the first cell, by dimension.
    pub(crate) fn cell(&self) -> Vec<usize> {
        index(self.cells[0], &self.shape)
    }

    /// Those that are NaN each time. `None` if one time has none, or if there were fewer than `least`.
    pub(super) fn always(all: Vec<Option<NoNumber>>, least: usize) -> Option<NoNumber> {
        let enough = all.len() >= least;
        let mut all = all.into_iter();
        let first = all.next().flatten().filter(|_| enough)?;
        all.try_fold(first, |mut a, b| {
            let b = b?;
            a.cells.retain(|k| b.cells.contains(k));
            a.masks.retain(|m| b.masks.contains(m));
            Some(a).filter(|a| !a.cells.is_empty())
        })
    }
}

impl Replay<'_> {
    /// Where the run has NaN, and the plan a number.
    pub(super) fn no_number(&mut self, o: &Open) -> Option<NoNumber> {
        let nan = self.nan(o.node)?;
        // it is not known if it has a NaN itself
        self.wanted(o, &nan.cells.shape)?;
        let cells: Vec<usize> = (0..nan.cells.cells.len()).filter(|k| nan.cells.cells[*k] == ONE).collect();
        (!cells.is_empty()).then(|| NoNumber { cells, shape: nan.cells.shape, from: nan.from, masks: self.masks(o.node) })
    }

    /// The masks before a softmax that makes a NaN of them.
    fn masks(&self, node: usize) -> Vec<Mask> {
        let nodes = self.nodes;
        let mut found = vec![];
        for k in crate::system::filled::needed(node, |k| nodes[k].reads()) {
            let Node::Op { call, .. } = &nodes[k] else { continue };
            if !call.plain().ends_with("softmax") || self.nans.get(&k).is_none_or(Option::is_none) {
                continue;
            }
            for m in nodes[k].reads().into_iter().filter_map(|k| Self::mask(&nodes[k])) {
                if !found.contains(&m) {
                    found.push(m);
                }
            }
        }
        found
    }

    fn mask(node: &Node) -> Option<Mask> {
        let Node::Op { rank, call, outs, which, .. } = node else { return None };
        let hides = matches!(call.plain().trim_end_matches('_'), "masked_fill" | "where" | "add" | "sub");
        hides.then(|| Mask { rank: *rank, place: call.place.clone(), reads: call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0.id).collect(), out: outs[*which].id })
    }

    fn nan(&mut self, node: usize) -> Option<Nan> {
        // the cells of all that it reads
        self.of(node);
        let nodes = self.nodes;
        for k in crate::system::filled::needed(node, |k| if self.nans.contains_key(&k) { vec![] } else { nodes[k].reads() }) {
            if !self.nans.contains_key(&k) {
                let found = self.nan_of(&nodes[k]).filter(|n| n.cells.cells.contains(&ONE));
                self.nans.insert(k, found);
            }
        }
        self.nans[&node].clone()
    }

    fn nan_of(&self, node: &Node) -> Option<Nan> {
        let nan = |k: &usize| self.nans.get(k).cloned().flatten();
        let any = |parts: &[usize]| parts.iter().find_map(nan);
        match node {
            Node::Known(_) => None,
            Node::Rows { of, dim, span } => {
                let n = nan(of)?;
                Some(Nan { cells: self.rows(&n.cells, *dim, span)?, ..n })
            }
            Node::Op { rank, call, outs, which, reads } => self.nan_after(*rank, call, outs, *which, reads),
            Node::Reduced { how, parts, out } => {
                let first = any(parts).filter(|_| matches!(how.as_str(), "sum" | "avg"))?;
                let others: Vec<Cells> = parts.iter().filter_map(nan).map(|n| n.cells).collect();
                let cells = Cells::new(&first.cells.shape, |i| if others.iter().any(|c| c.at(&i) == ONE) { ONE } else { NONE })?;
                Some(Nan { cells: cells.reshaped(&out.shape)?, ..first })
            }
            Node::Gathered { parts, out } => {
                let first = any(parts)?;
                let zeros = |k: &usize| Some(vec![NONE; self.cells.get(k)?.as_ref()?.cells.len()]);
                let all = parts.iter().map(|k| nan(k).map(|n| n.cells.cells.to_vec()).or_else(|| zeros(k))).collect::<Option<Vec<_>>>()?.concat();
                Some(Nan { cells: Cells::of(vec![all.len()], all).reshaped(&out.shape)?, ..first })
            }
            Node::Written { rank, into, views, value, out } => {
                let first = any(&[*into, *value])?;
                let at = self.placed(*rank, views, out)?;
                let read = |k: &usize, shape: &[usize]| nan(k).map(|n| n.cells).or_else(|| zeros(shape));
                Some(Nan { cells: written(&read(into, &out.shape)?, &at, &read(value, &at.shape)?)?, ..first })
            }
        }
    }

    fn nan_after(&self, rank: usize, call: &Call, outs: &[Rc<Tensor>], which: usize, reads: &HashMap<usize, usize>) -> Option<Nan> {
        let (out, op) = (&outs[which], call.plain().trim_end_matches('_'));
        // a whole number and a bool are never NaN
        if !is_float(out) {
            return None;
        }
        let nan = |t: &Tensor| self.nans.get(reads.get(&t.id)?)?.clone();
        let cells = |t: &Tensor| self.cells.get(reads.get(&t.id)?)?.clone();
        let read = |t: &Tensor| nan(t).map(|n| n.cells).or_else(|| zeros(&t.shape));
        let operands: Vec<&Rc<Tensor>> = call.args.iter().flat_map(|(_, a)| a.tensors()).map(|t| t.0).collect();
        let first = operands.iter().find_map(|t| nan(t));
        let begins = |(text, help): (&'static str, &'static str)| Rc::new(Start { place: call.place.clone(), text, help });
        let or = |all: &[Cells]| Cells::new(&out.shape, |i| if all.iter().any(|c| c.at(&i) == ONE) { ONE } else { NONE });
        if matches!(op, "softmax" | "_softmax" | "log_softmax" | "_log_softmax") {
            // not `_safe_softmax`, nor an attention in one call: these have 0 for a line that is hidden
            let t = call.arg("self").tensor()?;
            let had = nan(t);
            let x = if let Some(n) = &had { n.cells.clone() } else { cells(t)? };
            let gone = |l: &[Cell]| if had.is_some() { l.contains(&ONE) } else { l.iter().all(|c| c.0 == f64::NEG_INFINITY && is_sure(c)) };
            let made = x.lines(place(call.arg("dim"), &x)?, self.budget, |l| Some(vec![if gone(l) { ONE } else { NONE }; l.len()]))?;
            return Some(Nan { cells: made, from: had.map_or_else(|| begins(HIDDEN), |n| n.from) });
        }
        let Some(first) = first else {
            let alone = matches!(call.arg("alpha"), Arg::None | Arg::Number(1.0));
            if !matches!(op, "mul" | "add" | "sub") || !alone {
                return None;
            }
            let x = cells(call.arg("self").tensor()?)?;
            let y = match call.arg("other") {
                Arg::Number(n) => Cells::of(vec![], vec![(*n, 0.0)]),
                a => cells(a.tensor()?)?,
            };
            let made = Cells::new(&out.shape, |i| {
                let (a, b) = (x.at(&i), y.at(&i));
                let v = match op {
                    "mul" => a.0 * b.0,
                    "add" => a.0 + b.0,
                    _ => a.0 - b.0,
                };
                if v.is_nan() && is_sure(&a) && is_sure(&b) { ONE } else { NONE }
            })?;
            return Some(Nan { cells: made, from: begins(if op == "mul" { PRODUCT } else { SUM }) });
        };
        let made = match op {
            _ if EACH.contains(&op) => or(&operands.iter().filter_map(|t| nan(t)).map(|n| n.cells).collect::<Vec<_>>())?,
            "mm" | "bmm" | "mv" => {
                let (x, y) = (call.arg("self").tensor()?, call.arg(match op { "mv" => "vec", _ => "mat2" }).tensor()?);
                self.product(op, [&read(x)?, &read(y)?])?
            }
            "addmm" => or(&[read(call.arg("self").tensor()?)?, self.product("mm", [&read(call.arg("mat1").tensor()?)?, &read(call.arg("mat2").tensor()?)?])?])?,
            // what is hidden after it gets another number
            "masked_fill" => {
                let (x, hidden) = (read(call.arg("self").tensor()?)?, cells(call.arg("mask").tensor()?)?);
                Cells::new(&out.shape, |i| if hidden.at(&i) == NONE { x.at(&i) } else { NONE })?
            }
            // what is added around it can be any number
            "constant_pad_nd" => {
                let x = read(call.arg("self").tensor()?)?;
                let padded = |x: &Cells| self.op(rank, call, outs, which, &|_| Some(x.clone()));
                let (made, plain) = (padded(&x)?, padded(&zeros(&x.shape)?)?);
                Cells::new(&out.shape, |i| if made.at(&i) == plain.at(&i) { NONE } else { ONE })?
            }
            _ if VIEWS.contains(&op) || only_views(op) || MOVES.contains(&op) => {
                let moved = self.op(rank, call, outs, which, &|t| if is_float(t) { read(t) } else { cells(t) })?;
                Cells::of(moved.shape.clone(), moved.cells.iter().map(|c| if c.0 > 0.0 { ONE } else { NONE }).collect())
            }
            _ => return None,
        };
        Some(Nan { cells: made, ..first })
    }

    /// A cell of a product is NaN if one of those that it is summed over is: also 0 · NaN is.
    fn product(&self, op: &str, [x, y]: [&Cells; 2]) -> Option<Cells> {
        let [a, b, out]: [&[usize]; 3] = match op {
            "bmm" => [&[3, 0, 2], &[3, 2, 1], &[3, 0, 1]],
            "mv" => [&[0, 2], &[2], &[0]],
            _ => [&[0, 2], &[2, 1], &[0, 1]],
        };
        let ones = |c: &Cells| Cells::of(c.shape.clone(), vec![ONE; c.cells.len()]);
        let (p, q) = (Cells::product((x, a), (&ones(y), b), out, 0.0, self.budget)?, Cells::product((&ones(x), a), (y, b), out, 0.0, self.budget)?);
        Cells::new(&p.shape, |i| if p.at(&i).0 + q.at(&i).0 > 0.0 { ONE } else { NONE })
    }
}

fn is_float(t: &Tensor) -> bool {
    rounding(elem(&t.dtype)).is_some_and(|digit| digit > 0.0)
}

/// Whether this is an infinite number or 0 in the run too. What is only too large for a type is never infinite in `Cells`.
fn is_sure((v, e): &Cell) -> bool {
    v.is_infinite() && e.is_finite() || (*v, *e) == NONE
}

fn zeros(shape: &[usize]) -> Option<Cells> {
    Cells::new(shape, |_| NONE)
}

/// `into`, where the cells `at` are those of `value` now.
pub(super) fn written(into: &Cells, at: &Cells, value: &Cells) -> Option<Cells> {
    let mut cells = into.cells.to_vec();
    at.cells.iter().zip(&*value.cells).for_each(|(k, c)| cells[k.0 as usize] = *c);
    (at.shape == value.shape).then(|| Cells::of(into.shape.clone(), cells))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Answer;
    use crate::replay::tests::{answer, said, word};
    use test_case::test_case;

    /// An attention of three tokens, in which a token does not see those AFTER the one that is `BY` further.
    const SYSTEM: &str = r#"  chip:ld1: load x ← ext → x : {q:3, k:3} ELEM ^
  chip:ld2: load w ← ext → w : {k:3, h:2} ELEM ^
  chip:e1: position axis=q → a : {q:3} i32 ^
  chip:e2: position axis=k → b : {k:3} i32 ^
  chip:e3: offset a[q] by=BY → c : {q:3} i32 ^  after(chip:e1)
  chip:e4: causal_inf x[q, k], c[q], b[k] → s : {q:3, k:3} ELEM ^  after(chip:ld1, chip:e2, chip:e3)
  chip:e5: softmax s[q, k] over=k → p : {q:3, k:3} ELEM ^  after(chip:e4)
  chip:e6: matmul p[q, k], w[k, h] contract=k → y : {q:3, h:2} ELEM ^  after(chip:e5, chip:ld2)
  return y
"#;

    const INPUTS: [&str; 5] = ["input x %0:T[3,3]&0 at [0,0]", "input w %1:T[3,2]&1 at [0,0]", "arange(end=3, dtype=none) -> %2:int64[3]&2", "unsqueeze(self=%2, dim=1) -> %3:int64[3,1]&2", "ge(self=%2, other=%3) -> %4:bool[3,3]&4"];

    const FILL: &str = "masked_fill(self=%0, mask=%4, value=-inf) -> %5:T[3,3]&5";

    const SOFTMAX: &str = "_softmax(self=%5, dim=-1, half_to_float=false) -> %6:T[3,3]&6";

    const PRODUCT: &str = "mm(self=%6, mat2=%1) -> %9:T[3,2]&9";

    fn attention(by: i32, run: &[&str]) -> String {
        said("f32", 1, &SYSTEM.replace("BY", &by.to_string()), &[&INPUTS[..], run, &["result %9 @ f.py:9"]].concat())
    }

    /// The first token sees nothing: its line of the softmax is NaN, and so is that of the result.
    #[test_case(0, &[FILL, SOFTMAX, PRODUCT] => "different"; "a token that does not see itself")]
    #[test_case(-1, &["abs(self=%0) -> %7:T[3,3]&7", "masked_fill(self=%7, mask=%4, value=-inf) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => "unclear"; "the plan has the same NaN")]
    #[test_case(0, &[FILL, SOFTMAX, PRODUCT, "nan_to_num_(self=!%9, nan=0.0, posinf=none, neginf=none) -> %9"] => "unclear"; "taken away after it")]
    #[test_case(0, &[FILL, "_safe_softmax(self=%5, dim=-1, dtype=none) -> %6:T[3,3]&6", PRODUCT] => "unclear"; "a softmax that gives 0 for such a line")]
    #[test_case(0, &["masked_fill(self=%0, mask=%4, value=-inf) -> %5:T[3,3]&5", "_softmax(self=%5, dim=-1, half_to_float=false) -> %7:T[3,3]&7", "masked_fill(self=%7, mask=%4, value=0) -> %6:T[3,3]&6", PRODUCT] => "unclear"; "hidden after it")]
    #[test_case(0, &["_to_copy(self=%4, dtype=?dtype) -> %7:T[3,3]&7", "mul(self=%7, other=-inf) -> %8:T[3,3]&8", "add(self=%0, other=%8, alpha=1) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => "different"; "a mask of 0 and 1 times an infinite number")]
    #[test_case(0, &["add(self=%0, other=-inf, alpha=1) -> %7:T[3,3]&7", "sub(self=%7, other=%7, alpha=1) -> %6:T[3,3]&6", PRODUCT] => "different"; "an infinite number less itself")]
    fn a_line_that_is_hidden(by: i32, run: &[&str]) -> String {
        word(&attention(by, run)).into()
    }

    /// What is computed from the line that is NaN in %6. The plan has the product.
    #[test_case(&["silu(self=%6) -> %7:T[3,3]&7", "mul(self=%7, other=0) -> %8:T[3,3]&8", "mm(self=%8, mat2=%1) -> %9:T[3,2]&9"]; "cell by cell, also times 0")]
    #[test_case(&["t(self=%6) -> %7:T[3,3]&6", "t(self=%7) -> %8:T[3,3]&6", "mm(self=%8, mat2=%1) -> %9:T[3,2]&9"]; "turned twice")]
    #[test_case(&["unsqueeze(self=%6, dim=0) -> %7:T[1,3,3]&6", "unsqueeze(self=%1, dim=0) -> %8:T[1,3,2]&1", "bmm(self=%7, mat2=%8) -> %10:T[1,3,2]&10", "view(self=%10, size=[3, 2]) -> %9:T[3,2]&10"]; "in a batch")]
    #[test_case(&["clone(self=%1, memory_format=none) -> %9:T[3,2]&9", "slice(self=%9, dim=0, start=0, end=1, step=1) -> %7:T[1,2]&9", "slice(self=%6, dim=0, start=0, end=1, step=1) -> %8:T[1,3]&6", "mm(self=%8, mat2=%1) -> %10:T[1,2]&10", "copy_(self=!%7, src=%10, non_blocking=false) -> %7"]; "written into a part")]
    #[test_case(&["constant_pad_nd(self=%6, pad=[0, 0, 0, 1], value=1.0) -> %7:T[4,3]&7", "slice(self=%7, dim=0, start=0, end=3, step=1) -> %8:T[3,3]&7", "mm(self=%8, mat2=%1) -> %9:T[3,2]&9"]; "with a row more, which is cut off")]
    #[test_case(&["softmax(self=%6, dim=0, dtype=none) -> %7:T[3,3]&7", "mm(self=%7, mat2=%1) -> %9:T[3,2]&9"]; "a softmax the other way")]
    fn what_comes_from_it(run: &[&str]) {
        let said = attention(0, &[&[FILL, SOFTMAX], run].concat());
        assert!(said.starts_with("different: a `softmax` over cells that are all `-inf` gives NaN\n  note: cell [0, 0] of `y` at f.py:9 is NaN because of it, and a number in the plan"), "{said}");
    }

    /// A part of a tensor without a NaN is a number.
    #[test_case("0, end=2" => "different"; "with the line")]
    #[test_case("1, end=3" => "unclear"; "without it")]
    fn some_lines(rows: &str) -> String {
        let system = SYSTEM.replace("BY", "0").replace("return y", "return z").replace("  return", "  chip:ld3: load v ← ext → v : {t:2, h:2} ELEM ^\n  chip:e7: silu v[t, h] → z : {t:2, h:2} ELEM ^  after(chip:ld3)\n  return");
        let part = format!("slice(self=%7, dim=0, start={rows}, step=1) -> %8:T[2,2]&7");
        // an operation that is not known, so that no other cell can be computed
        let run = [&INPUTS[..], &["input v %20:T[2,2]&20 at [0,0]", FILL, SOFTMAX, "mm(self=%6, mat2=%1) -> %7:T[3,2]&7", &part, "erfinv(self=%20) -> %21:T[2,2]&21", "add(self=%8, other=%21, alpha=1) -> %9:T[2,2]&9", "result %9 @ f.py:9"]].concat();
        word(&said("f32", 1, &system, &run)).into()
    }

    /// With an infinite number or a NaN only for some inputs, or only because it is too large, the run can be right.
    #[test_case(&["log(self=%0) -> %3:T[6]&3", "mul(self=%3, other=2) -> %4:T[6]&4", "exp(self=%4) -> %9:T[6]&9"]; "the logarithm of a negative number")]
    #[test_case(&["exp(self=%0) -> %3:T[6]&3", "exp(self=%3) -> %4:T[6]&4", "sub(self=%4, other=%4, alpha=1) -> %9:T[6]&9"]; "a number that is too large less itself")]
    #[test_case(&["mul(self=%0, other=1e+30) -> %3:T[6]&3", "mul(self=%3, other=1e+30) -> %4:T[6]&4", "mul(self=%4, other=0) -> %9:T[6]&9"]; "0 times a number that is too large")]
    #[test_case(&["abs(self=%0) -> %2:T[6]&2", "mul(self=%2, other=0.1) -> %3:T[6]&3", "mul(self=%2, other=0.1) -> %4:T[6]&4", "sub(self=%3, other=%4, alpha=1) -> %5:T[6]&5", "mul(self=%5, other=inf) -> %9:T[6]&9"]; "what may be 0, times an infinite number")]
    fn not_for_all_inputs(run: &[&str]) {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM ^\n  chip:e1: mul x[t], x[t] → y : {t:6} ELEM ^  after(chip:ld1)\n  return y\n";
        let said = said("f32", 1, system, &[&["input x %0:T[6]&0 at [0]"], run, &["result %9 @ f.py:9"]].concat());
        assert!(!said.contains("NaN"), "{said}");
    }

    /// The rows that are added are numbers.
    #[test_case(0 => "different"; "the line of the softmax")]
    #[test_case(3 => "unclear"; "a line of ones after it")]
    fn beside_what_is_added(first: usize) -> String {
        let system = SYSTEM.replace("BY", "0").replace("return y", "return z").replace("  return", "  chip:ld3: load v ← ext → v : {t:1, g:3} ELEM ^\n  chip:e7: silu v[t, g] → z : {t:1, g:3} ELEM ^  after(chip:ld3)\n  return");
        let part = format!("slice(self=%7, dim=0, start={first}, end={}, step=1) -> %8:T[1,3]&7", first + 1);
        // what `erfinv` makes is not known, so the cells cannot be compared
        let run = [&INPUTS[..], &["input v %20:T[1,3]&20 at [0,0]", FILL, SOFTMAX, "constant_pad_nd(self=%6, pad=[0, 0, 0, 1], value=1.0) -> %7:T[4,3]&7", &part, "erfinv(self=%20) -> %21:T[1,3]&21", "add(self=%8, other=%21, alpha=1) -> %9:T[1,3]&9", "result %9 @ f.py:9"]].concat();
        word(&said("f32", 1, &system, &run)).into()
    }

    /// The line of the mask is left out beside its NaN. Any other line that is no value of the plan can be another mistake, and stays.
    #[test_case("x", &[FILL, SOFTMAX, PRODUCT] => ""; "a mask that hides too much")]
    #[test_case("x", &["_to_copy(self=%4, dtype=?dtype) -> %7:T[3,3]&7", "mul(self=%7, other=-inf) -> %8:T[3,3]&8", "add(self=%0, other=%8, alpha=1) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => ""; "numbers that give a NaN before the softmax")]
    #[test_case("x", &["cumsum(self=%0, dim=1, dtype=none) -> %7:T[3,3]&7", "masked_fill(self=%7, mask=%4, value=-inf) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => "`cumsum`, which is not understood here"; "what is hidden is not known")]
    #[test_case("x", &["aten::cumsum(self=%0, dim=1, dtype=none) -> %7:T[3,3]&7 @ f.py:5", "masked_fill(self=%7, mask=%4, value=-inf) -> %8:T[3,3]&8", "add(self=%0, other=%8, alpha=1) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => "`cumsum`, which is not understood here"; "what is added is not known since another line")]
    #[test_case("x", &["clamp(self=%0, min=none, max=-inf) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => "`clamp_max` of `x` `by=-inf`, which the plan does not compute"; "no mask")]
    #[test_case("u", &["_to_copy(self=%4, dtype=?dtype) -> %7:T[3,3]&7", "mul(self=%7, other=-inf) -> %8:T[3,3]&8", "add(self=%0, other=%8, alpha=1) -> %5:T[3,3]&5", SOFTMAX, PRODUCT] => "numbers that the run makes without an input, and that the plan does not have"; "the plan hides cells of another value, and the mask is added")]
    #[test_case("u", &[FILL, SOFTMAX, PRODUCT] => "`masked_fill`, which is not understood here"; "the plan hides cells of another value")]
    #[test_case("x", &[FILL, SOFTMAX, PRODUCT, "erfinv(self=%1) -> %10:T[3,2]&10", "result %10 @ f.py:9"] => "`erfinv`, which is not understood here"; "another result")]
    fn what_is_said_beside_it(hides: &str, run: &[&str]) -> String {
        let two = run.len() > 3 && run[3].starts_with("erfinv");
        let system = SYSTEM.replace("BY", "0").replace("  chip:e4: causal_inf x", &format!("  chip:e7: silu x[q, k] → u : {{q:3, k:3}} ELEM ^  after(chip:ld1)\n  chip:e4: causal_inf {hides}"));
        let system = system.replace("after(chip:ld1, chip:e2, chip:e3)", if hides == "u" { "after(chip:e7, chip:e2, chip:e3)" } else { "after(chip:ld1, chip:e2, chip:e3)" });
        let system = if two { system.replace("return y", "chip:e8: silu w[k, h] → z : {k:3, h:2} ELEM ^  after(chip:ld2)\n  return y, z") } else { system };
        let mut run = [&INPUTS[..], run].concat();
        run.insert(run.iter().position(|l| *l == PRODUCT).unwrap() + 1, "result %9 @ f.py:9");
        let Answer::Different(found) = answer("f32", 1, &system, &run) else { panic!("it is different") };
        let (nan, others): (Vec<&crate::Finding>, Vec<&crate::Finding>) = found.iter().partition(|f| f.notes.iter().any(|n| n.contains("is NaN because of it")));
        assert_eq!(nan.len(), 1, "{found:?}");
        others.iter().map(|f| f.text.as_str()).collect::<Vec<_>>().join("; ")
    }

    /// The second rank has another mask, which hides nothing and makes no NaN.
    #[test]
    fn the_mask_of_another_rank() {
        let system = SYSTEM.replace("BY", "0").replace("h:2} ELEM ^", "h:6/chip} ELEM").replace("w[k, h]", "w[k, h/chip]");
        let mask = ["input w %1:T[3,3]&1 at [0,START]", "add(self=%3, other=START, alpha=1) -> %7:int64[3,1]&7", "ge(self=%2, other=%7) -> %4:bool[3,3]&4"];
        let run = [&[INPUTS[0], INPUTS[2], INPUTS[3]], &mask[..], &[FILL, SOFTMAX, "mm(self=%6, mat2=%1) -> %9:T[3,3]&9", "result %9 @ f.py:9"]].concat();
        let Answer::Different(found) = answer("f32", 2, &system, &run) else { panic!("it is different") };
        let ranks = |has: &str| found.iter().filter(|f| crate::message::tests::said(f).contains(has)).map(|f| f.ranks.clone()).collect::<Vec<_>>();
        assert_eq!((ranks("NaN because of it"), ranks("`masked_fill`, which")), (vec![vec![0]], vec![vec![1]]), "{found:?}");
    }

    #[test]
    fn a_mask_that_is_not_always_why() {
        let mask = |out| Mask { rank: 0, place: String::new(), out, reads: vec![] };
        let with = |all: &[usize]| of(&[0]).map(|n| NoNumber { masks: all.iter().map(|k| mask(*k)).collect(), ..n });
        assert_eq!(NoNumber::always(vec![with(&[1, 2]), with(&[2])], 2).unwrap().masks, [mask(2)]);
    }

    /// Each rank has one head. Only one of them hides too much, and the sum or the row of both has its NaN.
    #[test_case("allreduce_(tensors=[%6])", " reduce sum", "%6" => "different"; "added up")]
    #[test_case("allreduce_(tensors=[%6])", " reduce max", "%6" => "unclear"; "the largest one")]
    #[test_case("_allgather_base_(output_tensor=%8:T[2,3,3]&8, input_tensor=%6)", "", "%7" => "different"; "one after the other")]
    fn on_one_rank(exchange: &str, how: &str, result: &str) -> String {
        let gathers = result == "%7";
        let system = "  chip:ld1: load x ← ext → x : {q:3, k:3} ELEM ^\n  chip:e1: silu x[q, k] → y : {q:3, k:3} ELEM ^  after(chip:ld1)\n  return y\n";
        let begin = format!("begin 0 c10d::{exchange} group 0 [0,1]{how} @ f.py:2");
        let mut run = vec![INPUTS[0], INPUTS[2], INPUTS[3], INPUTS[4], FILL, SOFTMAX, &begin, "waited 0"];
        if gathers {
            run.push("select(self=%8, dim=0, index=0) -> %7:T[3,3]&8");
        }
        let last = format!("result {result} @ f.py:9");
        run.push(&last);
        word(&said("f32", 2, system, &run)).into()
    }

    #[test]
    fn how_to_repair_it() {
        let Answer::Different(found) = answer("f32", 1, &SYSTEM.replace("BY", "0"), &[&INPUTS[..], &[FILL, SOFTMAX, PRODUCT, "result %9 @ f.py:9"]].concat()) else { panic!("it is different") };
        assert_eq!((found[0].place.as_str(), found[0].help.as_deref()), ("f.py:1", Some(HIDDEN.1)));
    }

    fn of(cells: &[usize]) -> Option<NoNumber> {
        let from = Rc::new(Start { place: String::new(), text: "", help: "" });
        (!cells.is_empty()).then(|| NoNumber { cells: cells.to_vec(), shape: vec![4], from, masks: vec![] })
    }

    #[test_case(&[&[0, 1], &[1, 2]] => Some(vec![1]); "the cell of both")]
    #[test_case(&[&[0], &[1]] => None; "another one each time")]
    #[test_case(&[&[0], &[]] => None; "once none")]
    #[test_case(&[&[], &[0]] => None; "none at first")]
    #[test_case(&[&[0]] => None; "too few")]
    fn each_time(all: &[&[usize]]) -> Option<Vec<usize>> {
        NoNumber::always(all.iter().map(|c| of(c)).collect(), 2).map(|n| n.cells)
    }
}
