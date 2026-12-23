//! Numbers that a program makes without any input, such as the angles of a rotary embedding and a causal mask.
//!
//! The system has `position axis=tok`, and a program has `torch.arange(16)`, and there are many ways to go
//! on from there. So nothing is compared step by step: both sides are computed, and a tensor is a value of the system if it has the same cells.
//!
//! ```text
//! position axis=hd → … → exp → flatten → {hd:64}        f = torch.exp(torch.arange(32) * -0.36);  torch.cat([f, f])
//! causal_inf s, tok, t                                  s + torch.full((16, 16), -math.inf).triu(1)
//! ```
//!
//! How far a cell can be off by rounding is computed too. `(x + 1e8) - 1e8` does not count as x.

use std::rc::Rc;
use crate::cells::{Cell, Cells, rounded, rounding};
use crate::cells::number::{elem, is_whole};
use crate::compute::{Computer, Step};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::system::tables::{both, mapped};

impl Computer<'_> {
    /// The cells of a tensor that no input is in.
    pub(crate) fn cells(&self, t: &Tensor) -> Option<Cells> {
        match (self.step)(t) {
            Some(Step::Made(c)) => Some(c),
            Some(Step::Constant(n)) => Cells::new(&t.shape, |_| (n, rounded(n, rounding(elem(&t.dtype)).unwrap_or(0.0)))),
            Some(_) => None,
            None => {
                let known = self.known(t).ok()?;
                known.iter().find_map(|p| self.program.tables.cells(p)).filter(|c| c.shape == t.shape)
            }
        }
    }

    /// What this operation makes, if no input is in it.
    pub(crate) fn made(&self, out: &Tensor) -> Option<Cells> {
        let number = |a: &str| if let Arg::Number(n) = self.call.arg(a) { Some(*n) } else { None };
        let whole = |a: &str| self.call.arg(a).whole();
        let elem = elem(&out.dtype);
        let digit = rounding(elem)?;
        let op = self.op().trim_end_matches('_');
        let shape = &out.shape[..];
        let operand = |a: &str| match self.call.arg(a) {
            Arg::Tensor { tensor, .. } => self.cells(tensor),
            Arg::Number(n) => Some(Cells::text(*n, digit)),
            _ => None,
        };
        let made = match op {
            "arange" => {
                let (start, step) = (number("start").unwrap_or(0.0), number("step").unwrap_or(1.0));
                Cells::new(shape, |i| {
                    let far = step * i[0] as f64;
                    (start + far, rounded(start, digit) + rounded(far, digit) + rounded(start + far, digit))
                })
            }
            "zeros" | "zeros_like" | "new_zeros" | "ones" | "ones_like" | "new_ones" | "full" | "full_like" | "new_full" | "lift_fresh" => {
                let Some(Step::Constant(n)) = self.constant(out) else { return None };
                Cells::new(shape, |_| (n, rounded(n, digit)))
            }
            "permute" | "cat" | "stack" => self.rearranged(op, out),
            "where" => {
                let (c, x, y) = (operand("condition")?, operand("self")?, operand("other")?);
                Cells::new(shape, |i| if c.at(&i).0 != 0.0 { x.at(&i) } else { y.at(&i) })
            }
            _ => {
                let x = operand("self")?;
                let dim = |a: &str| Some(whole(a)?.rem_euclid(x.shape.len().max(1) as i64) as usize);
                match op {
                    "view" | "_unsafe_view" | "reshape" | "unsqueeze" | "squeeze" | "clone" | "contiguous" | "detach" | "alias" | "_reshape_alias" | "flatten" => x.reshaped(shape),
                    "expand" => Cells::new(shape, |i| x.at(&i)),
                    "repeat" => {
                        let new = shape.len().checked_sub(x.shape.len())?;
                        Cells::new(shape, |mut i| {
                            i.iter_mut().skip(new).zip(&x.shape).for_each(|(k, n)| *k %= n);
                            x.at(&i)
                        })
                    }
                    "t" => Cells::new(shape, |i| x.at(&i.into_iter().rev().collect::<Vec<_>>())),
                    "transpose" => {
                        let (a, b) = (dim("dim0")?, dim("dim1")?);
                        Cells::new(shape, |mut i| {
                            i.swap(a, b);
                            x.at(&i)
                        })
                    }
                    "slice" | "select" => {
                        let (d, n) = (dim("dim")?, *x.shape.get(dim("dim")?)? as i64);
                        let first = whole(if op == "slice" { "start" } else { "index" }).unwrap_or(0);
                        let (first, step) = ((if first < 0 { first + n } else { first }).clamp(0, n) as usize, if op == "slice" { whole("step")? as usize } else { 0 });
                        Cells::new(shape, |mut i| {
                            if op == "slice" { i[d] = first + step * i[d] } else { i.insert(d, first) }
                            x.at(&i)
                        })
                    }
                    "triu" | "tril" => {
                        let k = whole("diagonal").unwrap_or(0);
                        let n = shape.len().checked_sub(2)?;
                        Cells::new(shape, |i| {
                            let above = i[n + 1] as i64 - i[n] as i64;
                            if op == "triu" && above >= k || op == "tril" && above <= k { x.at(&i) } else { (0.0, 0.0) }
                        })
                    }
                    "to_copy" | "_to_copy" => match (elem, self.call.arg("self").tensor()?.dtype.as_str()) {
                        ("bool", _) => Cells::new(shape, |i| (f64::from(x.at(&i).0 != 0.0), 0.0)),
                        // to whole numbers it cuts
                        (e, from) if is_whole(e) && !matches!(from, "int64" | "int32" | "bool") => None,
                        _ => mapped("convert", digit, &x, 0.0),
                    },
                    "neg" => mapped("mul", 0.0, &x, -1.0),
                    "reciprocal" => both("div", digit, shape, &Cells { shape: vec![], cells: Rc::new(vec![(1.0, 0.0)]) }, &x),
                    "exp" | "log" | "cos" | "sin" => mapped(op, digit, &x, 0.0),
                    "add" | "sub" | "rsub" if number("alpha") != Some(1.0) => None,
                    "rsub" => both("sub", digit, shape, &operand("other")?, &x),
                    "div" if *self.call.arg("rounding_mode") != Arg::None => None,
                    "add" | "sub" | "mul" | "div" => both(op, digit, shape, &x, &operand("other")?),
                    "pow" => both("pow", digit, shape, &x, &operand("exponent")?),
                    "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
                        let y = operand("other")?;
                        // two numbers that were rounded can be the same or not
                        if x.cells.iter().chain(&*y.cells).any(|c| c.1 != 0.0) {
                            return None;
                        }
                        let holds = |a: f64, b: f64| match op {
                            "lt" => a < b,
                            "le" => a <= b,
                            "gt" => a > b,
                            "ge" => a >= b,
                            "eq" => a == b,
                            _ => a != b,
                        };
                        Cells::new(shape, |i| (f64::from(holds(x.at(&i).0, y.at(&i).0)), 0.0))
                    }
                    "logical_not" => Cells::new(shape, |i| (f64::from(x.at(&i).0 == 0.0), 0.0)),
                    "bitwise_not" if elem == "bool" => Cells::new(shape, |i| (1.0 - x.at(&i).0, 0.0)),
                    "masked_fill" => {
                        let (mask, value) = (operand("mask")?, self.number("value")?);
                        Cells::new(shape, |i| if mask.at(&i).0 != 0.0 { (value, digit * value.abs()) } else { x.at(&i) })
                    }
                    _ => None,
                }
            }
        };
        made.filter(|c| c.shape == out.shape && c.is_known(is_whole(elem)))
    }

    fn rearranged(&self, op: &str, out: &Tensor) -> Option<Cells> {
        let n = out.shape.len();
        if op == "permute" {
            let x = self.cells(self.call.arg("self").tensor()?)?;
            let Arg::List(dims) = self.call.arg("dims") else { return None };
            let dims: Vec<usize> = dims.iter().map(|d| Some(d.whole()?.rem_euclid(n as i64) as usize)).collect::<Option<_>>()?;
            return Cells::new(&out.shape, |i| {
                let mut own = vec![0; n];
                dims.iter().zip(i).for_each(|(d, k)| own[*d] = k);
                x.at(&own)
            });
        }
        let Arg::List(all) = self.call.arg("tensors") else { return None };
        let parts: Vec<Cells> = all.iter().map(|a| self.cells(a.tensor()?)).collect::<Option<_>>()?;
        let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(n.max(1) as i64) as usize;
        Cells::new(&out.shape, |mut i| {
            if op == "stack" {
                let k = i.remove(dim);
                return parts[k].at(&i);
            }
            let mut k = 0;
            while i[dim] >= parts[k].shape[dim] {
                i[dim] -= parts[k].shape[dim];
                k += 1;
            }
            parts[k].at(&i)
        })
    }

    /// `x + mask`, `x.masked_fill(hidden, -inf)` and `torch.where(seen, x, -inf)`, if the system has it as `causal_inf`.
    pub(crate) fn hidden(&self, out: &Tensor) -> Option<Vec<Piece>> {
        let arg = |a: &str| self.call.arg(a).tensor().map(|t| &**t);
        let below = |t: &Tensor| matches!((self.step)(t), Some(Step::Constant(n)) if n == f64::NEG_INFINITY);
        let (x, mask) = match self.op().trim_end_matches('_') {
            "add" if *self.call.arg("alpha") == Arg::Number(1.0) => {
                let (a, b) = (arg("self")?, arg("other")?);
                let (x, m) = if self.cells(b).is_some() { (a, b) } else { (b, a) };
                (x, added(&self.cells(m)?)?)
            }
            "masked_fill" if self.number("value") == Some(f64::NEG_INFINITY) => (arg("self")?, self.cells(arg("mask")?)?),
            "where" if below(arg("other")?) => (arg("self")?, turned(&self.cells(arg("condition")?)?)),
            "where" if below(arg("self")?) => (arg("other")?, self.cells(arg("condition")?)?),
            _ => return None,
        };
        if x.dtype != out.dtype || x.shape != out.shape {
            return None;
        }
        let found = self.masked(&self.known(x).ok()?, &mask, elem(&out.dtype));
        (!found.is_empty()).then_some(found)
    }

    /// Every `causal_inf` of one of these that hides just these cells.
    pub(crate) fn masked(&self, all: &[Piece], hidden: &Cells, elem: &str) -> Vec<Piece> {
        let lines = || self.program.whole.all().iter().enumerate().filter(|(_, e)| e.op == "causal_inf" && e.elem == elem);
        let mut found = vec![];
        for p in all.iter().filter(|p| p.sums.is_empty()) {
            for (id, _) in lines().filter(|(id, e)| e.reads[0] == p.of && self.program.tables.hides(*id, p, hidden) == Some(true)) {
                found.push(Piece { of: id, ..p.clone() });
            }
        }
        found
    }

    /// The cells that a mask of `scaled_dot_product_attention` hides: numbers are added, and `True` is what is seen.
    pub(crate) fn attention_mask(&self, arg: &str) -> Option<Cells> {
        let mask = self.call.arg(arg).tensor()?;
        let cells = self.cells(mask)?;
        if mask.dtype == "bool" { Some(turned(&cells)) } else { added(&cells) }
    }

    /// The mask of `is_causal=True`.
    pub(crate) fn causal(&self, scores: &[usize]) -> Option<Cells> {
        Cells::new(&scores[scores.len().checked_sub(2)?..], |i| (f64::from(i[1] > i[0]), 0.0))
    }
}

fn turned(seen: &Cells) -> Cells {
    Cells { shape: seen.shape.clone(), cells: Rc::new(seen.cells.iter().map(|c| (f64::from(c.0 == 0.0), 0.0)).collect()) }
}

/// Which cells are hidden by adding these numbers, if that is all that it does.
fn added(mask: &Cells) -> Option<Cells> {
    let hides = |c: &Cell| (c.0 == 0.0 || c.0 == f64::NEG_INFINITY).then_some((f64::from(c.0 != 0.0), 0.0));
    Some(Cells { shape: mask.shape.clone(), cells: Rc::new(mask.cells.iter().map(hides).collect::<Option<_>>()?) })
}

#[cfg(test)]
mod tests {
    use crate::cells::tests::made;
    use super::*;
    use test_case::test_case;

    /// `x ⊙ t`, where t has the cells [[0, 1, 2], [3, 4, 5]].
    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {a:2, b:3} f32
  chip:e1: position axis=c → c : {c:6} i32 ^
  chip:e2: unflatten c[c] c→a:2,b:3 → ab : {a:2, b:3} i32 ^  after(chip:e1)
  chip:e3: convert ab[a, b] → t : {a:2, b:3} f32 ^  after(chip:e2)
  chip:e4: mul x[a, b], t[a, b] → y : {a:2, b:3} f32  after(chip:ld1, chip:e3)
  return y
";

    const SIX: &str = "arange(end=6, dtype=none) -> %1:int64[6]";

    const FLOATS: &str = "arange(end=6, dtype=none) -> %1:float32[6]";

    /// Each line is an operation, and %9 is multiplied by x.
    fn said(lines: &[&str]) -> &'static str {
        let ops: String = lines.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[2,3]&0\n{ops}aten::mul(self=%0, other=%9) -> %10:float32[2,3]&99 @ f.py:2\nresult %10 @ f.py:3\nfinished\n");
        // each tensor has memory of its own
        let log = log.lines().enumerate().map(|(k, l)| if l.contains("-> %") && !l.contains('&') { l.replacen(" @", &format!("&{k} @"), 1) + "\n" } else { format!("{l}\n") }).collect::<String>();
        match crate::follow(&moonlet::System::parse("s", SYSTEM).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }

    #[test_case(&[SIX, "view(self=%1, size=[2, 3]) -> %2:int64[2,3]", "_to_copy(self=%2, dtype=?dtype) -> %9:float32[2,3]"] => "matches"; "arange and a view")]
    #[test_case(&[SIX, "view(self=%1, size=[2, 3]) -> %9:int64[2,3]"] => "looks equal"; "whole numbers in a product")]
    #[test_case(&[FLOATS, "view(self=%1, size=[3, 2]) -> %2:float32[3,2]", "t(self=%2) -> %9:float32[2,3]"] => "different"; "the cells in another order")]
    #[test_case(&["arange(start=2, end=8, step=1, dtype=none) -> %1:float32[6]", "sub(self=%1, other=2, alpha=1) -> %2:float32[6]", "view(self=%2, size=[2, 3]) -> %9:float32[2,3]"] => "matches"; "another start that is taken off")]
    #[test_case(&["arange(start=5, end=-1, step=-1, dtype=none) -> %1:float32[6]", "rsub(self=%1, other=5, alpha=1) -> %2:float32[6]", "view(self=%2, size=[2, 3]) -> %9:float32[2,3]"] => "matches"; "steps back")]
    #[test_case(&["arange(end=3, dtype=none) -> %1:float32[3]", "add(self=%1, other=3, alpha=1) -> %2:float32[3]", "stack(tensors=[%1, %2], dim=0) -> %9:float32[2,3]"] => "matches"; "rows that are stacked")]
    #[test_case(&["arange(end=3, dtype=none) -> %1:float32[3]", "add(self=%1, other=3, alpha=1) -> %2:float32[3]", "stack(tensors=[%2, %1], dim=0) -> %9:float32[2,3]"] => "different"; "rows that are stacked in another order")]
    #[test_case(&["arange(end=12, dtype=none) -> %1:float32[12]", "slice(self=%1, dim=0, start=0, end=12, step=2) -> %2:float32[6]", "div(self=%2, other=2) -> %3:float32[6]", "view(self=%3, size=[2, 3]) -> %9:float32[2,3]"] => "matches"; "every second one")]
    #[test_case(&[FLOATS, "add(self=%1, other=100000000.0, alpha=1) -> %2:float32[6]", "sub(self=%2, other=100000000.0, alpha=1) -> %3:float32[6]", "view(self=%3, size=[2, 3]) -> %9:float32[2,3]"] => "unclear"; "digits that are lost")]
    #[test_case(&[FLOATS, "add(self=%1, other=100000000.0, alpha=1) -> %2:float32[6]", "sub(self=%2, other=100000003.0, alpha=1) -> %3:float32[6]", "view(self=%3, size=[2, 3]) -> %9:float32[2,3]"] => "unclear"; "other numbers with digits that are lost")]
    #[test_case(&[FLOATS, "mul(self=%1, other=0.1) -> %2:float32[6]", "ge(self=%2, other=0.3) -> %3:bool[6]", "where(condition=%3, self=%1, other=%1) -> %4:float32[6]", "view(self=%4, size=[2, 3]) -> %9:float32[2,3]"] => "unclear"; "a comparison that rounding decides")]
    #[test_case(&[FLOATS, "exp(self=%1) -> %2:float32[6]", "view(self=%2, size=[2, 3]) -> %9:float32[2,3]"] => "different"; "other numbers")]
    #[test_case(&["arange(end=262145, dtype=none) -> %1:float32[262145]", "slice(self=%1, dim=0, start=0, end=6, step=1) -> %2:float32[6]", "view(self=%2, size=[2, 3]) -> %9:float32[2,3]"] => "unclear"; "a tensor that is too large")]
    #[test_case(&["arange(end=3, dtype=none) -> %1:float32[3]", "arange(end=2, dtype=none) -> %2:float32[2]", "mul(self=%2, other=3) -> %3:float32[2]", "unsqueeze(self=%3, dim=1) -> %4:float32[2,1]", "add(self=%4, other=%1, alpha=1) -> %9:float32[2,3]"] => "matches"; "numbers of rows and of columns")]
    #[test_case(&["arange(start=2, end=8, step=1, dtype=none) -> %1:float32[6]", "lift_fresh(self=%2:int64[]&2, value=2) -> %2", "sub(self=%1, other=%2, alpha=1) -> %3:float32[6]", "view(self=%3, size=[2, 3]) -> %9:float32[2,3]"] => "matches"; "a whole number in a tensor")]
    fn numbers(lines: &[&str]) -> &'static str {
        said(lines)
    }

    #[test_case(&[0.0, f64::NEG_INFINITY] => Some(vec![0.0, 1.0]); "a mask")]
    #[test_case(&[0.0, -1e9] => None; "a large number is no mask")]
    #[test_case(&[1.0, f64::NEG_INFINITY] => None; "a mask that also adds")]
    fn masks(cells: &[f64]) -> Option<Vec<f64>> {
        let cells: Vec<Cell> = cells.iter().map(|c| (*c, 0.0)).collect();
        added(&made(&[2], &cells)).map(|m| m.cells.iter().map(|c| c.0).collect())
    }

    /// Of a mask over one cell nothing is hidden, and a program can leave it out.
    #[test_case(1 => "looks equal"; "one cell")]
    #[test_case(2 => "different"; "two cells")]
    fn no_mask(n: usize) -> &'static str {
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {{tok:3, t:{n}}} f32\n  chip:e1: position axis=tok → p : {{tok:3}} i32 ^\n  chip:e2: position axis=t → q : {{t:{n}}} i32 ^
  chip:e3: causal_inf x[tok, t], p[tok], q[t] → m : {{tok:3, t:{n}}} f32  after(chip:ld1, chip:e1, chip:e2)
  chip:e4: silu m[tok, t] → y : {{tok:3, t:{n}}} f32  after(chip:e3)\n  return y\n");
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,{n}]&0\naten::silu(self=%0) -> %1:float32[3,{n}]&1 @ f.py:1\nresult %1 @ f.py:2\nfinished\n");
        match crate::follow(&moonlet::System::parse("s", &system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }
}
