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

use crate::compute::{elem, is_whole, Computer, Step};
use crate::ir::{full, Program};
use crate::log::{Arg, Tensor};
use crate::piece::{Digit, Piece};
use crate::point::NEAR;
use moonlet_same::{Expr, Id};
use std::collections::HashMap;
use std::rc::Rc;

/// Larger tensors are not computed: 4096 tokens with 64 cells each, or a mask of 512 × 512.
const CELLS: usize = 1 << 18;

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
        "i64" | "i32" | "bool" => 0.0,
        _ => return None,
    })
}

/// How far a type puts this number from where it is. Whole numbers and such as 0.5 stay, and infinity.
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

/// Whether a number can be 0, or far off next to its size.
pub(crate) fn is_loose((v, e): Cell) -> bool {
    e >= v.abs() / 2.0 && e > 0.0
}

/// All indices of a shape, the last dimension first.
fn indices(shape: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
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

    /// The number, if it is only one.
    pub(crate) fn number(&self) -> Option<f64> {
        if let ([], [(n, _)]) = (&self.shape[..], &self.cells[..]) { Some(*n) } else { None }
    }

    /// The last cell, if it is known well enough to say that another number is another one.
    pub(crate) fn last(&self) -> Option<f64> {
        self.cells.last().filter(|(v, e)| *e <= NEAR / 2.0 * v.abs()).map(|c| c.0)
    }

    /// A number in the text of a program. A type may not have it: 100000003 is 100000000 in f32. It gets the
    /// next one that it has, which is half a digit away at most.
    pub(crate) fn text(n: f64, digit: f64) -> Cells {
        Cells::of(vec![], vec![(n, rounded(n, digit) / 2.0)])
    }

    pub(crate) fn is_known(&self, whole: bool) -> bool {
        self.cells.iter().all(|(v, e)| !v.is_nan() && !e.is_nan() && (!whole || v.abs() < 2f64.powi(31)))
    }

    /// Whether both are the same but for what rounding does, and this one was not rounded much more than the other.
    fn is(&self, other: &Cells, elem: &str) -> bool {
        let digit = rounding(elem).unwrap_or(0.0);
        self.shape == other.shape && self.cells.iter().zip(&*other.cells).all(|((a, ea), (b, eb))| {
            // infinity is not close to anything
            a == b && ea <= eb || (a - b).is_finite() && (a - b).abs() <= 1e-6 * a.abs().max(b.abs()) + 1e-12 && *ea <= 16.0 * eb.max(digit * b.abs()) && !is_whole(elem)
        })
    }
}

/// What both sides compute cell by cell. Another number of operands than the operation has gives `None`.
pub(crate) fn cell(op: &str, digit: f64, x: Cell, y: Cell) -> Option<Cell> {
    let ((a, ea), (b, eb)) = (x, y);
    let (v, e) = match op {
        "convert" => (a, ea),
        "add" => (a + b, ea + eb),
        "sub" => (a - b, ea + eb),
        "mul" => (a * b, a.abs() * eb + b.abs() * ea),
        "div" => (a / b, (ea + (a / b).abs() * eb) / b.abs()),
        "exp" => (a.exp(), a.exp() * ea),
        "log" => (a.ln(), if ea == 0.0 { 0.0 } else { ea / a.abs() }),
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
    let (v, e) = if finite && !exact { fitted((v, e), digit) } else { (v, e) };
    // smaller than f64 has
    let e = if op == "exp" && v == 0.0 && finite { 1e-300 } else { e };
    // 0 and −∞ are what they are
    Some((v, if v == 0.0 && e.is_nan() || v.is_infinite() && (a.is_infinite() || op == "log" && ea == 0.0) {
        0.0
    } else {
        // these are not computed exactly, whatever comes out
        e + if matches!(op, "exp" | "log" | "cos" | "sin" | "pow") { digit * v.abs() } else { rounded(v, digit) }
    }))
}

/// A value of the system with its axes.
pub(crate) struct Table {
    pub(crate) axes: Vec<(String, usize)>,
    pub(crate) cells: Cells,
}

/// What a system computes without inputs.
pub(crate) struct Tables {
    values: HashMap<Id, Table>,
    /// For each `causal_inf` that sees numbers from here, which cells it hides.
    masks: HashMap<Id, Table>,
    /// Whether every mask is here and hides something. One that hides nothing is right to leave out.
    pub(crate) complete: bool,
}

impl Tables {
    pub(crate) fn none() -> Tables {
        Tables { values: HashMap::new(), masks: HashMap::new(), complete: true }
    }

    pub(crate) fn of(program: &Program) -> Tables {
        let mut all = Tables::none();
        for (id, e) in program.whole.all().iter().enumerate() {
            if e.op == "causal_inf" {
                let hidden = all.hidden(e);
                all.complete &= hidden.as_ref().is_some_and(|t| t.cells.cells.iter().any(|c| c.0 != 0.0));
                hidden.and_then(|t| all.masks.insert(id, t));
            } else if e.op != "input" && e.reads.iter().all(|r| all.values.contains_key(r)) {
                let axes: Vec<(String, usize)> = program.axes(id).into_iter().map(|(a, n)| (a.to_string(), n)).collect();
                let table = all.value(program, id, e, &axes).filter(|c| c.is_known(is_whole(&e.elem)));
                table.and_then(|cells| all.values.insert(id, Table { axes, cells }));
            }
        }
        all
    }

    fn value(&self, program: &Program, id: Id, e: &Expr, axes: &[(String, usize)]) -> Option<Cells> {
        let digit = rounding(&e.elem)?;
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let own = Piece { of: id, dims: axes.iter().map(|(a, n)| full(a, *n)).collect(), fixed: Default::default(), sums: vec![] };
        let read = |k: usize| Cells::new(&shape, |i| self.values[&e.reads[k]].named(axes, &i));
        let by = || e.attrs.iter().find_map(|a| a.strip_prefix("by=")?.parse::<f64>().ok());
        match (e.op.as_str(), e.reads.len()) {
            ("position", 0) => Cells::new(&shape, |i| (i[0] as f64, 0.0)),
            ("scale", 1) => mapped("mul", digit, &read(0)?, by()?),
            ("offset", 1) => mapped("add", digit, &read(0)?, by()?),
            ("convert" | "exp" | "log" | "cos" | "sin", 1) => mapped(&e.op, digit, &read(0)?, 0.0),
            ("add" | "sub" | "mul" | "div", 2) => both(&e.op, digit, &shape, &read(0)?, &read(1)?),
            // the same cells under other names
            ("rename" | "flatten" | "unflatten" | "select", 1) => program.alike(vec![own]).iter().find(|p| p.of == e.reads[0]).and_then(|p| self.cells(p)),
            _ => None,
        }
    }

    fn hidden(&self, e: &Expr) -> Option<Table> {
        let (pos, t) = (self.values.get(e.reads.get(1)?)?, self.values.get(e.reads.get(2)?)?);
        let mut axes = pos.axes.clone();
        axes.extend(t.axes.iter().filter(|a| !pos.axes.contains(a)).cloned());
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let cells = Cells::new(&shape, |i| (f64::from(t.named(&axes, &i).0 > pos.named(&axes, &i).0), 0.0))?;
        Some(Table { axes, cells })
    }

    /// The cells of a piece of a value.
    pub(crate) fn cells(&self, p: &Piece) -> Option<Cells> {
        if p.sums.is_empty() { self.values.get(&p.of)?.piece(p, &p.shape()) } else { None }
    }

    /// The last cell of a value. It stays the last one in every view.
    pub(crate) fn last(&self, id: Id) -> Option<f64> {
        self.values.get(&id)?.cells.last()
    }

    /// The last cell of the other half, if `half` says which half it is.
    pub(crate) fn last_but(&self, id: Id, half: &Digit) -> Option<f64> {
        let t = self.values.get(&id)?;
        let last: Vec<usize> = t.axes.iter().map(|(a, n)| n - 1 - if *a == half.axis { half.inner } else { 0 }).collect();
        Some(t.cells.at(&last).0)
    }

    /// Every value that has these cells, and every half of a table for an axis that is rotated.
    pub(crate) fn find(&self, program: &Program, cells: &Cells, elem: &str) -> Vec<Piece> {
        let mut found = vec![];
        for (id, t) in &self.values {
            let own = &program.whole.all()[*id].elem;
            if own != elem && !(is_whole(own) && is_whole(elem)) || t.cells.cells.len() != cells.cells.len() {
                continue;
            }
            let long: Vec<Digit> = t.axes.iter().filter(|a| a.1 > 1).map(|(a, n)| Digit::new(a, 1, *n)).collect();
            for order in orders(long) {
                let row = Piece { of: *id, dims: vec![order], fixed: Default::default(), sums: vec![] };
                let Some(p) = row.viewed(&cells.shape) else { continue };
                if self.cells(&p).is_some_and(|own| cells.is(&own, elem)) {
                    found.push(p);
                }
            }
        }
        for (id, t) in &self.values {
            let own = &program.whole.all()[*id].elem;
            let Some((half, n)) = t.axes.iter().find_map(|(a, n)| Some((program.halves.get(a)?, *n))) else { continue };
            if own != elem || t.cells.cells.len() != 2 * cells.cells.len() {
                continue;
            }
            // the cells before and after the digit that says which half
            let rest = [Digit::new(&half.axis, 2 * half.inner, n / (2 * half.inner)), Digit::new(&half.axis, 1, half.inner)];
            let others = t.axes.iter().filter(|(a, n)| *a != half.axis && *n > 1).map(|(a, n)| Digit::new(a, 1, *n));
            for order in orders(others.chain(rest).filter(|d| d.count > 1).collect()) {
                for k in 0..2 {
                    let row = Piece { of: *id, dims: vec![order.clone()], fixed: [(half.clone(), k)].into(), sums: vec![] };
                    let Some(p) = row.viewed(&cells.shape) else { continue };
                    if self.cells(&p).is_some_and(|own| cells.is(&own, elem)) {
                        found.push(p);
                    }
                }
            }
        }
        // the order of a map is another one each time
        found.sort_by(|a, b| a.of.cmp(&b.of).then_with(|| a.dims.cmp(&b.dims)).then_with(|| a.fixed.cmp(&b.fixed)));
        found
    }

    /// Whether a mask that hides these cells of `x` is that of this line.
    fn hides(&self, id: Id, x: &Piece, hidden: &Cells) -> Option<bool> {
        let mask = self.masks.get(&id)?;
        let shape = x.shape();
        let new = shape.len().checked_sub(hidden.shape.len())?;
        // where neither of them has several cells, one says it all
        let varies = |k: usize| k >= new && hidden.shape[k - new] > 1 || x.dims[k].iter().any(|d| mask.axes.iter().any(|(a, _)| *a == d.axis));
        let few: Vec<usize> = shape.iter().enumerate().map(|(k, n)| if varies(k) { *n } else { 1 }).collect();
        let own = mask.piece(x, &few)?;
        Some(indices(&few).zip(&*own.cells).all(|(i, c)| hidden.at(&i).0 == c.0))
    }
}

fn orders(all: Vec<Digit>) -> Vec<Vec<Digit>> {
    if all.len() <= 1 || all.len() > 4 {
        return vec![all];
    }
    (0..all.len()).flat_map(|k| {
        let mut rest = all.clone();
        let first = rest.remove(k);
        orders(rest).into_iter().map(move |o| [vec![first.clone()], o].concat())
    }).collect()
}

impl Table {
    /// The cell where the axes in `axes` have these numbers.
    pub(crate) fn named(&self, axes: &[(String, usize)], index: &[usize]) -> Cell {
        let own: Vec<usize> = self.axes.iter().map(|(a, _)| axes.iter().position(|(b, _)| a == b).map_or(0, |k| index[k])).collect();
        self.cells.at(&own)
    }

    /// The first cells of a piece, as many as `shape` says. It can have more axes than this table, and longer ones: these are padded, with 0.
    pub(crate) fn piece(&self, p: &Piece, shape: &[usize]) -> Option<Cells> {
        let place = |d: &Digit, k: usize| self.axes.iter().position(|(a, _)| *a == d.axis).map(|x| (x, d.inner * k));
        let mut start = vec![0; self.axes.len()];
        p.fixed.iter().filter_map(|(d, k)| place(d, *k)).for_each(|(x, k)| start[x] += k);
        Cells::new(shape, |index| {
            let mut own = start.clone();
            for (dim, k) in p.dims.iter().zip(index) {
                let mut k = k;
                for d in dim.iter().rev() {
                    place(d, k % d.count).into_iter().for_each(|(x, n)| own[x] += n);
                    k /= d.count;
                }
            }
            let there = own.iter().zip(&self.axes).all(|(k, (_, n))| k < n);
            if there { self.cells.at(&own) } else { (0.0, 0.0) }
        })
    }
}

fn mapped(op: &str, digit: f64, x: &Cells, n: f64) -> Option<Cells> {
    both(op, digit, &x.shape, x, &Cells::text(n, digit))
}

fn both(op: &str, digit: f64, shape: &[usize], x: &Cells, y: &Cells) -> Option<Cells> {
    cell(op, digit, (1.0, 0.0), (1.0, 0.0))?;
    Cells::new(shape, |i| cell(op, digit, x.at(&i), y.at(&i)).expect("the operation is known"))
}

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

    #[test_case(0.5 => true; "a half")]
    #[test_case(0.1 => false; "a tenth")]
    #[test_case(16777217.0 => false; "a digit more than f32 has")]
    #[test_case(f64::NEG_INFINITY => true; "minus infinity")]
    fn numbers_that_stay(n: f64) -> bool {
        rounded(n, f64::from(f32::EPSILON)) == 0.0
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

    fn made(shape: &[usize], cells: &[Cell]) -> Cells {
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
    #[test_case("exp", (0.0, 0.5), (0.0, 0.0) => (1.0, 0.5); "exp")]
    #[test_case("exp", (f64::NEG_INFINITY, 0.0), (0.0, 0.0) => (0.0, 0.0); "exp of minus infinity")]
    #[test_case("log", (1.0, 0.5), (0.0, 0.0) => (0.0, 0.5); "log")]
    #[test_case("log", (0.0, 0.0), (0.0, 0.0) => (f64::NEG_INFINITY, 0.0); "log of 0")]
    #[test_case("pow", (2.0, 0.0), (3.0, 0.0) => (8.0, 0.0); "a power")]
    fn errors(op: &str, x: Cell, y: Cell) -> Cell {
        cell(op, 0.0, x, y).unwrap()
    }

    #[test_case(3.0, "f32" => 0.0; "a whole number")]
    #[test_case(0.375, "bf16" => 0.0; "a short fraction")]
    #[test_case(257.0, "bf16" => 2f64.powi(-7) * 257.0; "a whole number that is too long")]
    #[test_case(16_777_217.0, "f32" => f64::from(f32::EPSILON) * 16_777_217.0; "one that is too long for f32")]
    #[test_case(0.0, "f32" => 0.0; "zero")]
    fn exact(v: f64, elem: &str) -> f64 {
        rounded(v, rounding(elem).unwrap())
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
