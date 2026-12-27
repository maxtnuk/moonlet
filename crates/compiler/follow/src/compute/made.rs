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
use crate::cells::{CELLS, Cell, Cells, rounded, rounding};
use crate::cells::arith::{Budget, holds};
use crate::cells::number::{elem, is_integer, is_small, put};
use crate::compute::uneven::{CELLWISE, Rows, Span, Uneven, is_attention};
use crate::compute::{Computer, Step};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;

impl Computer<'_> {
    /// The cells of a tensor that the run made without an input. `None` if an input is in it.
    pub(crate) fn cells(&self, t: &Tensor) -> Option<Cells> {
        match (self.step)(t) {
            Some(Step::Made(c)) => Some(c),
            // `arange(n) < 5` can be a mask, and not only the first step of a lookup
            Some(Step::Rows(r)) => r.cells(self.program)?.reshaped(&t.shape),
            Some(Step::Constant(n)) => Cells::new(&t.shape, |_| (n, rounded(n, rounding(elem(&t.dtype)).unwrap_or(0.0)))),
            Some(_) => None,
            None => {
                let known = self.known(t).ok()?;
                known.iter().find_map(|p| self.program.tables.cells(p)).filter(|c| c.shape == t.shape)
            }
        }
    }

    pub(crate) fn cells_of(&self, arg: &str) -> Option<Cells> {
        self.cells(self.call.arg(arg).tensor()?)
    }

    pub(crate) fn cells_or_number(&self, arg: &str, digit: f64) -> Option<Cells> {
        self.call.arg(arg).number().map_or_else(|| self.cells_of(arg), |n| Some(Cells::text(n, digit)))
    }

    pub(crate) fn made(&self, out: &Tensor) -> Option<Cells> {
        let number = |a: &str| self.call.arg(a).number();
        let whole = |a: &str| self.call.arg(a).whole();
        let elem = elem(&out.dtype);
        let digit = rounding(elem)?;
        let op = self.op().trim_end_matches('_');
        let shape = &out.shape[..];
        let operand = |a: &str| self.cells_or_number(a, digit);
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
            "mm" => Cells::product((&operand("self")?, &[0, 2]), (&operand("mat2")?, &[2, 1]), &[0, 1], digit, &Budget::new(CELLS)),
            "bmm" => Cells::product((&operand("self")?, &[3, 0, 2]), (&operand("mat2")?, &[3, 2, 1]), &[3, 0, 1], digit, &Budget::new(CELLS)),
            "constant_pad_nd" => self.padded_with(shape, digit),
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
                    "slice" | "select" => self.cells_sliced(&x, out),
                    "triu" | "tril" => {
                        let k = whole("diagonal").unwrap_or(0);
                        let n = shape.len().checked_sub(2)?;
                        Cells::new(shape, |i| {
                            let above = i[n + 1] as i64 - i[n] as i64;
                            if op == "triu" && above >= k || op == "tril" && above <= k { x.at(&i) } else { (0.0, 0.0) }
                        })
                    }
                    "to_copy" | "_to_copy" => match (elem, self.call.arg("self").tensor()?.dtype.as_str()) {
                        ("bool", _) => Some(x.truths(true)),
                        // digits are cut off, so a number that was rounded can become another one
                        (e, from) if is_integer(e) && !is_integer(self::elem(from)) && from != "bool" => None,
                        _ => x.mapped("convert", digit, 0.0),
                    },
                    "neg" => x.mapped("mul", 0.0, -1.0),
                    "reciprocal" => Cells { shape: vec![], cells: Rc::new(vec![(1.0, 0.0)]) }.both("div", digit, shape, &x),
                    "exp" | "log" | "erf" | "cos" | "sin" => x.mapped(op, digit, 0.0),
                    "add" | "sub" | "rsub" if number("alpha") != Some(1.0) => None,
                    "rsub" => operand("other")?.both("sub", digit, shape, &x),
                    "div" if *self.call.arg("rounding_mode") != Arg::None => None,
                    "add" | "sub" | "mul" | "div" => x.both(op, digit, shape, &operand("other")?),
                    "maximum" | "minimum" => x.both(op, digit, shape, &operand("other")?),
                    "relu" => x.mapped("maximum", digit, 0.0),
                    "clamp" | "clamp_min" | "clamp_max" => {
                        let mut x = x;
                        for (a, op) in [("min", "maximum"), ("max", "minimum")] {
                            if *self.call.arg(a) != Arg::None {
                                x = x.both(op, digit, shape, &operand(a)?)?;
                            }
                        }
                        Some(x)
                    }
                    "pow" => x.both("pow", digit, shape, &operand("exponent")?),
                    "lt" | "le" | "gt" | "ge" | "eq" | "ne" => {
                        let y = operand("other")?;
                        // two numbers that were rounded can be the same or not
                        let known = self.compares_as_written() && x.cells.iter().chain(&*y.cells).all(|c| c.1 == 0.0);
                        known.then(|| Cells::new(shape, |i| (f64::from(holds(op, x.at(&i).0, y.at(&i).0)), 0.0)))?
                    }
                    // for integers `&` and `|` go over the bits, and only for `bool` over true and false
                    "bitwise_and" | "bitwise_or" if elem != "bool" => None,
                    "bitwise_and" | "bitwise_or" | "logical_and" | "logical_or" => x.joined(op.ends_with("and"), shape, &operand("other")?),
                    "logical_not" => Some(x.truths(false)),
                    "bitwise_not" if elem == "bool" => Cells::new(shape, |i| (1.0 - x.at(&i).0, 0.0)),
                    "masked_fill" => {
                        let (mask, value) = (operand("mask")?, self.number("value")?);
                        Cells::new(shape, |i| if mask.at(&i).0 != 0.0 { (value, rounded(value, digit)) } else { x.at(&i) })
                    }
                    _ => None,
                }
            }
        };
        made.filter(|c| c.shape == out.shape)?.put(elem)
    }

    /// `x[1:7:2]`, and `x[-1]`, whose dimension is gone.
    fn cells_sliced(&self, x: &Cells, out: &Tensor) -> Option<Cells> {
        let whole = |a: &str| self.call.arg(a).whole();
        let dim = whole("dim")?.rem_euclid(x.shape.len().max(1) as i64) as usize;
        let n = *x.shape.get(dim)? as i64;
        let from = |k: i64| (if k < 0 { k + n } else { k }).clamp(0, n) as usize;
        if self.op().trim_end_matches('_') == "select" {
            let at = from(whole("index").unwrap_or(0));
            return Cells::new(&out.shape, |mut i| {
                i.insert(dim, at);
                x.at(&i)
            });
        }
        let (first, step) = (from(whole("start").unwrap_or(0)), whole("step")? as usize);
        Cells::new(&out.shape, |mut i| {
            i[dim] = first + step * i[dim];
            x.at(&i)
        })
    }

    /// `x > 300` compares with 44 if x is `uint8`.
    pub(crate) fn compares_as_written(&self) -> bool {
        let (x, n) = (self.call.arg("self").tensor(), self.call.arg("other").number());
        x.zip(n).is_none_or(|(x, n)| !is_small(elem(&x.dtype)) || put(elem(&x.dtype), n) == Some(n))
    }

    fn rearranged(&self, op: &str, out: &Tensor) -> Option<Cells> {
        let n = out.shape.len();
        if op == "permute" {
            let x = self.cells_of("self")?;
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

    /// The ways to read the operands: `uneven`, and with it what the numbers can be that the run made for these rows only, such as the angles of its
    /// tokens or the rows of a mask.
    pub(super) fn with_made_rows<'t>(&self, op: &str, tensors: &[&'t Rc<Tensor>], uneven: Vec<Rows<'t>>) -> Vec<Vec<Rows<'t>>> {
        let Some((x, first)) = uneven.first().cloned() else { return vec![] };
        let mut all = vec![uneven];
        if CELLWISE.contains(&op) || is_attention(op) {
            // dimensions are paired from the last one on
            let after = x.shape.len() - first.dim;
            for t in tensors.iter().filter(|t| self.uneven_of(t).is_none()) {
                let rows = t.shape.len().checked_sub(after).map_or(vec![], |dim| self.made_rows(t, dim, &first));
                if !rows.is_empty() {
                    all = all.iter().flat_map(|a| rows.iter().map(|u| [a.clone(), vec![(*t, u.clone())]].concat())).collect();
                }
            }
        }
        all
    }

    /// What numbers without an input can be as the rows of `like` along `dim`: those of a value of the system, and those of whole masks. Each of them
    /// is right, and which one it is meant to be is seen from what reads it.
    fn made_rows(&self, t: &Tensor, dim: usize, like: &Uneven) -> Vec<Uneven> {
        let span = &like.span;
        let Some(cells) = self.cells(t).filter(|_| t.shape.get(dim) == Some(&span.len)) else { return vec![] };
        let (tables, elem) = (&self.program.tables, elem(&t.dtype));
        let values = Some(tables.find_rows(self.program, &cells, elem, dim, span)).filter(|v| !v.is_empty()).map(|v| Ok(self.program.alike(v)));
        let masks = tables.whole_masks(&cells, elem, dim, span).into_iter().map(|m| Err(Box::new(Step::Made(m))));
        let rows = |whole| Uneven { whole, dim, span: Span::new(span.start, span.len, span.size, false), why: like.why.clone() };
        // if all rows are here, these are the numbers themselves
        let own = Some(span).filter(|s| s.is_all()).and_then(|s| cells.first(dim, s.size)).map(|c| Err(Box::new(Step::Made(c))));
        values.into_iter().chain(masks).chain(own).map(rows).collect()
    }

    /// What `x + mask`, `x.masked_fill(hidden, -inf)` and `torch.where(seen, x, -inf)` hide, and of which tensor.
    pub(super) fn masking(&self) -> Option<(&Tensor, Cells)> {
        let arg = |a: &str| self.call.arg(a).tensor().map(|t| &**t);
        let below = |t: &Tensor| matches!((self.step)(t), Some(Step::Constant(n)) if n == f64::NEG_INFINITY);
        Some(match self.op().trim_end_matches('_') {
            "add" if *self.call.arg("alpha") == Arg::Number(1.0) => {
                let (a, b) = (arg("self")?, arg("other")?);
                let (x, m) = if self.cells(b).is_some() { (a, b) } else { (b, a) };
                (x, self.cells(m)?.hides()?)
            }
            "masked_fill" if self.number("value") == Some(f64::NEG_INFINITY) => (arg("self")?, self.cells(arg("mask")?)?),
            "where" if below(arg("other")?) => (arg("self")?, self.cells(arg("condition")?)?.turned()),
            "where" if below(arg("self")?) => (arg("other")?, self.cells(arg("condition")?)?),
            _ => return None,
        })
    }

    /// What `masking` finds, as the value of the system if that has a `causal_inf` for it.
    pub(crate) fn hidden(&self, out: &Tensor) -> Option<Vec<Piece>> {
        let (x, mask) = self.masking()?;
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
        if mask.dtype == "bool" { Some(cells.turned()) } else { cells.hides() }
    }

    /// The mask of `is_causal=True`.
    pub(crate) fn causal(&self, scores: &[usize]) -> Option<Cells> {
        Cells::new(&scores[scores.len().checked_sub(2)?..], |i| (f64::from(i[1] > i[0]), 0.0))
    }
}

impl Cells {
    pub(super) fn first(&self, dim: usize, n: usize) -> Option<Cells> {
        let mut shape = self.shape.clone();
        *shape.get_mut(dim)? = n;
        Cells::new(&shape, |i| self.at(&i))
    }

    fn turned(&self) -> Cells {
        Cells { shape: self.shape.clone(), cells: Rc::new(self.cells.iter().map(|c| (f64::from(c.0 == 0.0), 0.0)).collect()) }
    }

    /// Which cells are hidden by adding these numbers, if that is all that it does.
    fn hides(&self) -> Option<Cells> {
        let hides = |c: &Cell| (c.0 == 0.0 || c.0 == f64::NEG_INFINITY).then_some((f64::from(c.0 != 0.0), 0.0));
        Some(Cells { shape: self.shape.clone(), cells: Rc::new(self.cells.iter().map(hides).collect::<Option<_>>()?) })
    }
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
  chip:ld1: load x ← ext → x : {a:2, b:3} f32 ^
  chip:e1: position axis=c → c : {c:6} i32 ^
  chip:e2: unflatten c[c] c→a:2,b:3 → ab : {a:2, b:3} i32 ^  after(chip:e1)
  chip:e3: convert ab[a, b] → t : {a:2, b:3} f32 ^  after(chip:e2)
  chip:e4: mul x[a, b], t[a, b] → y : {a:2, b:3} f32 ^  after(chip:ld1, chip:e3)
  return y
";

    const SIX: &str = "arange(end=6, dtype=none) -> %1:int64[6]";

    const FLOATS: &str = "arange(end=6, dtype=none) -> %1:float32[6]";

    /// Each line is an operation, and %9 is multiplied by x.
    fn said(lines: &[&str]) -> &'static str {
        let ops: String = lines.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[2,3]&0\n{ops}aten::mul(self=%0, other=%9) -> %10:float32[2,3]&99 @ f.py:2\nresult %10 @ f.py:3\nfinished\n");
        // each tensor has memory of its own
        let log = log.lines().enumerate().map(|(k, l)| if l.contains("-> %") && !l.contains('&') { l.replacen(" @", &format!("&{k} @"), 1) + "\n" } else { format!("{l}\n") }).collect::<String>();
        match crate::follow(&moonlet::System::parse("s", SYSTEM).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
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

    /// Of the numbers 0 to 5, those that are more than 256, which is 0 in `uint8`.
    #[test_case("int64" => "matches"; "a type that has it")]
    #[test_case("uint8" => "unclear"; "a type that does not have it")]
    fn compared_with_a_large_number(dtype: &str) -> &'static str {
        said(&[&format!("arange(end=6, dtype=none) -> %1:{dtype}[6]"), "gt(self=%1, other=256) -> %2:bool[6]", &format!("masked_fill(self=%1, mask=%2, value=1) -> %3:{dtype}[6]"), &format!("view(self=%3, size=[2, 3]) -> %4:{dtype}[2,3]"), "_to_copy(self=%4, dtype=?dtype) -> %9:float32[2,3]"])
    }

    const ONES: [&str; 3] = [SIX, "view(self=%1, size=[2, 3]) -> %3:int64[2,3]", "ones_like(self=%3, dtype=none) -> %4:int64[2,3]"];

    /// The cells of t are 0 and 5 others: `t ⊙ (t & 1)` is t, and `1 + t - (t | 1)` too.
    #[test_case(&["logical_and(self=%3, other=%4) -> %6:bool[2,3]", "mul(self=%6, other=%3) -> %7:int64[2,3]"] => "matches"; "and")]
    #[test_case(&["logical_or(self=%3, other=%4) -> %6:bool[2,3]", "add(self=%3, other=%4, alpha=1) -> %8:int64[2,3]", "_to_copy(self=%6, dtype=?dtype) -> %5:int64[2,3]", "sub(self=%8, other=%5, alpha=1) -> %7:int64[2,3]"] => "matches"; "or")]
    #[test_case(&["logical_and(self=%3, other=%4) -> %6:bool[2,3]", "add(self=%3, other=%4, alpha=1) -> %8:int64[2,3]", "_to_copy(self=%6, dtype=?dtype) -> %5:int64[2,3]", "sub(self=%8, other=%5, alpha=1) -> %7:int64[2,3]"] => "different"; "and for or")]
    #[test_case(&["bitwise_and(self=%3, other=%4) -> %7:int64[2,3]"] => "unclear"; "the bits of whole numbers")]
    fn both_of_two(run: &[&str]) -> &'static str {
        said(&[&ONES[..], run, &["_to_copy(self=%7, dtype=?dtype) -> %9:float32[2,3]"]].concat())
    }

    /// `a · (1 / q) - a / q` is 0 for all cells in f64, and not in f32 if q is 13. If it is 5, that is the other way round.
    #[test_case(13, "logical_not(self=%4) -> %5:bool[2,3]" => "unclear"; "not of 13")]
    #[test_case(5, "logical_not(self=%4) -> %5:bool[2,3]" => "unclear"; "not of 5")]
    #[test_case(13, "_to_copy(self=%4, dtype=?dtype) -> %5:bool[2,3]" => "unclear"; "a mask of 13")]
    fn what_rounding_decides(q: usize, truth: &str) -> &'static str {
        let own = [FLOATS.to_string(), "view(self=%1, size=[2, 3]) -> %8:float32[2,3]".into(), format!("mul(self=%8, other={}) -> %2:float32[2,3]", 1.0 / q as f64), format!("div(self=%8, other={q}, rounding_mode=none) -> %3:float32[2,3]"), "sub(self=%2, other=%3, alpha=1) -> %4:float32[2,3]".into()];
        let not = if truth.starts_with("log") { "mul(self=%8, other=%5) -> %9:float32[2,3]" } else { "masked_fill(self=%8, mask=%5, value=0.0) -> %9:float32[2,3]" };
        said(&own.iter().map(|l| l.as_str()).chain([truth, not]).collect::<Vec<_>>())
    }

    #[test_case(&[0.0, f64::NEG_INFINITY] => Some(vec![0.0, 1.0]); "a mask")]
    #[test_case(&[0.0, -1e9] => None; "a large number is no mask")]
    #[test_case(&[1.0, f64::NEG_INFINITY] => None; "a mask that also adds")]
    fn masks(cells: &[f64]) -> Option<Vec<f64>> {
        let cells: Vec<Cell> = cells.iter().map(|c| (*c, 0.0)).collect();
        made(&[2], &cells).hides().map(|m| m.cells.iter().map(|c| c.0).collect())
    }

    /// `y = softmax(f(x, numbers))` with 5 tokens, or its sum over them, on two ranks with 3 and 2, and on four, of which the last one has none.
    /// `s[tok, k]` is `tok · 2 + k`. `«N»`: how many rows a rank has; `«A»`: the first one, and `«B»` the one after them; `«M»`: how many are missing to `«P»`.
    fn rows(line: &str, sum: bool, run: &[&str]) -> [&'static str; 2] {
        [2, 4].map(|ranks: usize| {
            let one = 5usize.div_ceil(ranks);
            let (tok, list) = (format!("tok:5▹{}/chip", one * ranks), |by: &str| (0..ranks).map(|r| r.to_string()).collect::<Vec<_>>().join(by));
            let end = if sum {
                format!("chip:e7: sum a[tok/chip, k] over=tok → y.p : {{k:5}} f32 +chip  after(chip:e6)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[{}] → y : {{k:5}} f32 ^  after(chip:e7)", list(" "))
            } else {
                format!("chip:e7: softmax a[tok/chip, k] over=k → y : {{{tok}, k:5}} f32  after(chip:e6)")
            };
            let system = format!("topology\n  level chip device\n  level node = chip × {ranks}  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:5, k:5}} f32 ^\n  chip:pd1: pad x axis=tok 5→{all} → x.s : {{{tok}, k:5}} f32  after(chip:ld1)\n  \
                chip:e1: position axis=tok → p : {{{tok}}} i32\n  chip:e2: position axis=k → q : {{k:5}} i32 ^\n  chip:e3: scale p[tok/chip] by=2 → r : {{{tok}}} i32  after(chip:e1)\n  chip:e4: add r[tok/chip], q[k] → s : {{{tok}, k:5}} i32  after(chip:e3, chip:e2)\n  \
                chip:e5: convert s[tok/chip, k] → n : {{{tok}, k:5}} f32  after(chip:e4)\n  chip:e6: {line} → a : {{{tok}, k:5}} f32  after(chip:pd1, chip:e5, chip:e1, chip:e2)\n  {end}\n  return y\n", all = one * ranks);
            let log = |r: usize| {
                let (from, to) = ((r * one).min(5), ((r + 1) * one).min(5));
                let n = to - from;
                let lines: String = run.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
                let lines = lines.replace("«N»", &n.to_string()).replace("«A»", &from.to_string()).replace("«B»", &to.to_string()).replace("«P»", &one.to_string()).replace("«M»", &(one - n).to_string());
                let end = if sum {
                    format!("aten::sum(self=%9, dim=[0], keepdim=false, dtype=none) -> %10:float32[5]&99 @ f.py:2\nbegin 0 c10d::allreduce_(tensors=[%10]) group 0 [{}] reduce sum @ f.py:2\nwaited 0\n", list(","))
                } else {
                    format!("aten::_softmax(self=%9, dim=-1, half_to_float=false) -> %10:float32[{n},5]&99 @ f.py:2\n")
                };
                (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of {ranks}\ninput x %0:float32[5,5]&0 at [0,0]\naten::slice(self=%0, dim=0, start={from}, end={to}, step=1) -> %1:float32[{n},5]&0 @ f.py:1\n{lines}{end}result %10 @ f.py:3\nfinished\n"))
            };
            match crate::follow(&moonlet::System::parse("s", &system).unwrap(), &(0..ranks).map(log).collect::<Vec<_>>(), &moonlet::ops::known()).unwrap() {
                crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
                crate::Answer::Different(_) => "different",
                crate::Answer::LooksEqual(_) => "looks equal",
                crate::Answer::Unclear(_) => "unclear",
            }
        })
    }

    const OWN: [&str; 4] = ["arange(end=«N», dtype=none) -> %2:int64[«N»]&2", "add(self=%2, other=«A», alpha=1) -> %3:int64[«N»]&3", "unsqueeze(self=%3, dim=1) -> %4:int64[«N»,1]&3", "arange(end=5, dtype=none) -> %5:int64[5]&5"];
    const TABLE: [&str; 3] = ["mul(self=%4, other=2) -> %6:int64[«N»,1]&6", "add(self=%6, other=%5, alpha=1) -> %7:int64[«N»,5]&7", "_to_copy(self=%7, dtype=?dtype) -> %8:float32[«N»,5]&8"];
    const MUL: &str = "mul(self=%1, other=%8) -> %9:float32[«N»,5]&9";
    const GT: &str = "gt(self=%5, other=%4) -> %6:bool[«N»,5]&6";
    const SEES: &str = "le(self=%5, other=%4) -> %6:bool[«N»,5]&6";
    const HIDE: &str = "masked_fill(self=%1, mask=%7, value=-inf) -> %9:float32[«N»,5]&9";
    const NOT: &str = "bitwise_not(self=%6) -> %7:bool[«N»,5]&7";
    const LOW: [&str; 2] = ["zeros(size=[«N», 5], dtype=?dtype) -> %7:float32[«N»,5]&7", "masked_fill(self=%7, mask=%6, value=-inf) -> %8:float32[«N»,5]&8"];

    #[test_case(&[&OWN[..], &TABLE, &[MUL]] => ["matches"; 2]; "own rows of a table")]
    #[test_case(&[&OWN[..1], &["add(self=%2, other=0, alpha=1) -> %3:int64[«N»]&3"], &OWN[2..], &TABLE, &[MUL]] => ["different"; 2]; "each rank from 0 on")]
    #[test_case(&[&OWN[..], &["mul(self=%4, other=3) -> %6:int64[«N»,1]&6"], &TABLE[1..], &[MUL]] => ["different"; 2]; "another table")]
    fn numbers_of_some_rows(run: &[&[&str]]) -> [&'static str; 2] {
        rows("mul x.s[tok/chip, k], n[tok/chip, k]", false, &run.concat())
    }

    /// The numbers go on in the padding, or they are 0 there. Then a sum has them too.
    #[test_case(&[] => ["different"; 2]; "numbers that go on")]
    #[test_case(&["slice(self=%9, dim=0, start=0, end=«N», step=1) -> %11:float32[«N»,5]&9", "constant_pad_nd(self=%11, pad=[0, 0, 0, «M»], value=0.0) -> %9:float32[«P»,5]&12"] => ["matches"; 2]; "rows that are taken before the sum")]
    fn numbers_in_the_padding(end: &[&str]) -> [&'static str; 2] {
        let all = ["constant_pad_nd(self=%1, pad=[0, 0, 0, «M»], value=0.0) -> %12:float32[«P»,5]&11"].iter().chain(&OWN).chain(&TABLE).map(|l| l.replace("«N»", "«P»")).collect::<Vec<_>>();
        let add = ["add(self=%12, other=%8, alpha=1) -> %9:float32[«P»,5]&9"];
        rows("add x.s[tok/chip, k], n[tok/chip, k]", true, &all.iter().map(|l| l.as_str()).chain(add).chain(end.iter().copied()).collect::<Vec<_>>())
    }

    /// A mask can be written in several ways, and a rank makes only the rows of its tokens.
    #[test_case(&[&OWN[..], &[GT, "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "what is hidden")]
    #[test_case(&[&OWN[..], &[GT], &LOW, &["add(self=%1, other=%8, alpha=1) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "minus infinity")]
    #[test_case(&[&OWN[..], &[GT, NOT, "lift_fresh(self=%8:float32[]&8, value=-inf) -> %8", "where(condition=%7, self=%1, other=%8) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "what is seen")]
    #[test_case(&[&OWN[..], &[SEES, "eq(self=%6, other=false) -> %7:bool[«N»,5]&7", HIDE]] => ["matches"; 2]; "seen is False")]
    #[test_case(&[&OWN[..], &[SEES, "ne(self=%6, other=true) -> %7:bool[«N»,5]&7", HIDE]] => ["matches"; 2]; "seen is not True")]
    #[test_case(&[&OWN[..], &[SEES, "eq(self=%6, other=true) -> %7:bool[«N»,5]&7", HIDE]] => ["different"; 2]; "seen is True")]
    #[test_case(&[&OWN[..], &[GT, "bitwise_and(self=%6, other=true) -> %7:bool[«N»,5]&7", HIDE]] => ["matches"; 2]; "later and True")]
    #[test_case(&[&OWN[..], &[GT, "bitwise_or(self=%6, other=false) -> %7:bool[«N»,5]&7", HIDE]] => ["matches"; 2]; "later or False")]
    #[test_case(&[&OWN[..], &[SEES, "ones(size=[«N», 5], dtype=?dtype) -> %8:bool[«N»,5]&8", "masked_fill(self=%8, mask=%6, value=false) -> %7:bool[«N»,5]&7", HIDE]] => ["matches"; 2]; "False where it is seen")]
    #[test_case(&[&["full(size=[5, 5], fill_value=true, dtype=none) -> %2:bool[5,5]&2", "triu(self=%2, diagonal=1) -> %3:bool[5,5]&3", "slice(self=%3, dim=0, start=«A», end=«B», step=1) -> %7:bool[«N»,5]&3", HIDE]] => ["matches"; 2]; "rows of True")]
    #[test_case(&[&OWN[..], &[SEES, "scalar_tensor(s=true, dtype=?dtype) -> %8:bool[]&8", "scalar_tensor(s=false, dtype=?dtype) -> %10:bool[]&10", "where(condition=%6, self=%10, other=%8) -> %7:bool[«N»,5]&7", HIDE]] => ["matches"; 2]; "one of True and False")]
    #[test_case(&[&OWN[..], &[GT, "ge(self=%5, other=5) -> %7:bool[5]&7", "bitwise_or(self=%6, other=%7) -> %8:bool[«N»,5]&8", "masked_fill(self=%1, mask=%8, value=-inf) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "later or padding")]
    #[test_case(&[&OWN[..], &["le(self=%5, other=%4) -> %6:bool[«N»,5]&6", "lt(self=%5, other=4) -> %8:bool[5]&8", "bitwise_and(self=%6, other=%8) -> %10:bool[«N»,5]&10", "bitwise_not(self=%10) -> %7:bool[«N»,5]&7", "masked_fill(self=%1, mask=%7, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "the last token is not seen")]
    #[test_case(&[&OWN[..], &[GT, "ge(self=%5, other=5) -> %7:bool[5]&7", "bitwise_or_(self=!%6, other=%7) -> %6", "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "later or padding in place")]
    #[test_case(&[&OWN[..], &[GT, "ge(self=%5, other=5) -> %7:bool[5]&7", "bitwise_and(self=%6, other=%7) -> %8:bool[«N»,5]&8", "masked_fill(self=%1, mask=%8, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "later and padding")]
    #[test_case(&[&OWN[..], &[GT, "ge(self=%5, other=4) -> %7:bool[5]&7", "logical_or(self=%6, other=%7) -> %8:bool[«N»,5]&8", "masked_fill(self=%1, mask=%8, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "a token is taken for padding")]
    #[test_case(&[&["ones(size=[5, 5], dtype=?dtype) -> %2:bool[5,5]&2", "triu(self=%2, diagonal=1) -> %3:bool[5,5]&3", "slice(self=%3, dim=0, start=«A», end=«B», step=1) -> %6:bool[«N»,5]&3", "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "rows of triu")]
    #[test_case(&[&["ones(size=[5, 5], dtype=none) -> %2:float32[5,5]&2", "tril(self=%2, diagonal=0) -> %3:float32[5,5]&3", "slice(self=%3, dim=0, start=«A», end=«B», step=1) -> %4:float32[«N»,5]&3", "eq(self=%4, other=0) -> %6:bool[«N»,5]&6", "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["matches"; 2]; "rows of tril")]
    #[test_case(&[&["ones(size=[5, 5], dtype=?dtype) -> %2:bool[5,5]&2", "triu(self=%2, diagonal=0) -> %3:bool[5,5]&3", "slice(self=%3, dim=0, start=«A», end=«B», step=1) -> %6:bool[«N»,5]&3", "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "triu from the diagonal on")]
    #[test_case(&[&OWN[..], &[GT, NOT, "masked_fill(self=%1, mask=%7, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "the other cells")]
    #[test_case(&[&OWN[..], &["ge(self=%5, other=%4) -> %6:bool[«N»,5]&6", "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "the token itself is hidden")]
    #[test_case(&[&OWN[..], &["unsqueeze(self=%2, dim=1) -> %7:int64[«N»,1]&2", "gt(self=%5, other=%7) -> %6:bool[«N»,5]&6", "masked_fill(self=%1, mask=%6, value=-inf) -> %9:float32[«N»,5]&9"]] => ["different"; 2]; "each rank from the first row on")]
    #[test_case(&[&OWN[..], &[GT, "masked_fill(self=%1, mask=%6, value=-1e9) -> %9:float32[«N»,5]&9"]] => ["looks equal", "unclear"]; "a large number, which is the same behind a softmax")]
    fn a_mask_for_some_rows(run: &[&[&str]]) -> [&'static str; 2] {
        rows("causal_inf x.s[tok/chip, k], p[tok/chip], q[k]", false, &run.concat())
    }

    /// Of a mask over one cell nothing is hidden, and a program can leave it out. Over two cells the system has infinite numbers, which are not compared.
    #[test_case(1 => "looks equal"; "one cell")]
    #[test_case(2 => "unclear"; "two cells")]
    fn no_mask(n: usize) -> &'static str {
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {{tok:3, t:{n}}} f32 ^\n  chip:e1: position axis=tok → p : {{tok:3}} i32 ^\n  chip:e2: position axis=t → q : {{t:{n}}} i32 ^
  chip:e3: causal_inf x[tok, t], p[tok], q[t] → m : {{tok:3, t:{n}}} f32 ^  after(chip:ld1, chip:e1, chip:e2)
  chip:e4: silu m[tok, t] → y : {{tok:3, t:{n}}} f32 ^  after(chip:e3)\n  return y\n");
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,{n}]&0\naten::silu(self=%0) -> %1:float32[3,{n}]&1 @ f.py:1\nresult %1 @ f.py:2\nfinished\n");
        match crate::follow(&moonlet::System::parse("s", &system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }

    /// Tables that a program can make before the run, or in other shapes: what the system does after it loads `x`, `f` and `w`, and what the run does.
    fn table(lines: &[&str], y: &str, run: &[&str]) -> &'static str {
        let mut system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:3, hd:4} f32 ^\n  chip:ld2: load f ← ext → f : {j:2} f32 ^\n  chip:ld3: load w ← ext → w : {pos:5, hd:4} f32 ^\n".to_string();
        for (k, l) in lines.iter().enumerate() {
            system += &format!("  chip:e{k}: {l}  after(chip:ld1, chip:ld2, chip:ld3{})\n", (0..k).map(|k| format!(", chip:e{k}")).collect::<String>());
        }
        let ops: String = run.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,4]&0\ninput f %1:float32[2]&1\ninput w %2:float32[5,4]&2\n{ops}result %9 @ f.py:3\nfinished\n");
        match crate::follow(&moonlet::System::parse("s", &format!("{system}  return {y}\n")).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }

    const POSITIONS: [&str; 2] = ["position axis=t → p : {t:3} i32 ^", "convert p[t] → q : {t:3} f32 ^"];

    /// `q ⊗ f`, as a product of a column and a row.
    #[test_case("arange(end=3, dtype=none)", "[1, 2, 1]", "[1, 1, 3]" => "matches"; "a column and a row")]
    #[test_case("arange(start=1, end=4, step=1, dtype=none)", "[1, 2, 1]", "[1, 1, 3]" => "different"; "other positions")]
    fn outer(positions: &str, column: &str, row: &str) -> &'static str {
        let system = [&POSITIONS[..], &["mul q[t], f[j] → y : {t:3, j:2} f32 ^"]].concat();
        let run = [&format!("{positions} -> %3:float32[3]&3"), &format!("view(self=%1, size={column}) -> %4:float32[1,2,1]&1"), &format!("view(self=%3, size={row}) -> %5:float32[1,1,3]&3"),
            "bmm(self=%4, mat2=%5) -> %6:float32[1,2,3]&6", "transpose(self=%6, dim0=1, dim1=2) -> %7:float32[1,3,2]&6", "view(self=%7, size=[3, 2]) -> %9:float32[3,2]&6"];
        table(&system, "y", &run)
    }

    /// `w[pos=p]`, as the first rows of `w`.
    #[test_case("start=0, end=3, step=1" => "matches"; "the first rows")]
    #[test_case("start=1, end=4, step=1" => "different"; "the rows after the first")]
    #[test_case("start=2, end=5, step=1" => "different"; "the last rows")]
    #[test_case("start=0, end=5, step=2" => "different"; "every second row")]
    fn rows_of_a_table(rows: &str) -> &'static str {
        let system = [&POSITIONS[..], &["lookup w[pos, hd], p[t] axis=pos → r : {t:3, hd:4} f32 ^", "mul x[t, hd], r[t, hd] → y : {t:3, hd:4} f32 ^"]].concat();
        table(&system, "y", &[&format!("slice(self=%2, dim=0, {rows}) -> %3:float32[3,4]&2"), "mul(self=%0, other=%3) -> %9:float32[3,4]&9"])
    }

    /// 0 and 1 for both halves of `hd`, from a table that is longer than the one of the system.
    #[test_case("r:2,j:2", "r,j", "stack(tensors=[%3, %3], dim=0) -> %4:float32[2,3]&4", "slice(self=%4, dim=1, start=0, end=2, step=1)" => "matches"; "one half after the other")]
    #[test_case("j:2,r:2", "j,r", "stack(tensors=[%3, %3], dim=0) -> %4:float32[2,3]&4", "slice(self=%4, dim=1, start=0, end=2, step=1)" => "different"; "halves where the system has neighbours")]
    #[test_case("j:2,r:2", "j,r", "stack(tensors=[%3, %3], dim=1) -> %4:float32[3,2]&4", "slice(self=%4, dim=0, start=0, end=2, step=1)" => "matches"; "each next to itself")]
    #[test_case("r:2,j:2", "r,j", "stack(tensors=[%3, %3], dim=1) -> %4:float32[3,2]&4", "slice(self=%4, dim=0, start=0, end=2, step=1)" => "different"; "neighbours where the system has halves")]
    #[test_case("r:2,j:2", "r,j", "stack(tensors=[%3, %3], dim=0) -> %4:float32[2,3]&4", "slice(self=%4, dim=1, start=1, end=3, step=1)" => "different"; "other numbers")]
    fn twice(cut: &str, both: &str, joined: &str, part: &str) -> &'static str {
        let sizes = cut.replace(',', ", ");
        let axes = both.replace(',', ", ");
        let system = ["position axis=j → p : {j:2} i32 ^", "convert p[j] → q : {j:2} f32 ^", &format!("unflatten x[t, hd] hd→{cut} → a : {{t:3, {sizes}}} f32 ^"),
            &format!("mul a[t, {axes}], q[j] → b : {{t:3, {sizes}}} f32 ^"), &format!("flatten b[t, {axes}] {both}→hd → y : {{t:3, hd:4}} f32 ^")];
        let run = ["arange(end=3, dtype=none) -> %3:float32[3]&3", joined, &format!("{part} -> %5:float32[2,2]&4"), "clone(self=%5, memory_format=none) -> %6:float32[2,2]&6", "view(self=%6, size=[4]) -> %7:float32[4]&6", "mul(self=%0, other=%7) -> %9:float32[3,4]&9"];
        table(&system, "y", &run)
    }
}
