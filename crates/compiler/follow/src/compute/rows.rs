//! A `lookup` in a table whose rows are divided over the ranks.
//!
//! The system has one line on each rank, `lookup table[vocab/chip, hidden], ids[tok] axis=vocab`, and then an `all_reduce`. A rank with rows
//! 32 to 64 of the table does this in PyTorch:
//!
//! ```text
//! no = (ids < 32) | (ids >= 64)          Outside: tokens whose rows are on another rank
//! at = (ids - 32).masked_fill(no, 0)     Shifted, then Local: a row in this piece, or any row for those
//! rows = F.embedding(at, piece)          Rows, of which some are wrong
//! rows.masked_fill(no[:, None], 0)       a part of the sum
//! ```
//!
//! It can also say which tokens are its own, `own = (ids >= 32) & (ids < 64)`, and have `own * (ids - 32)` or `(ids - 32).clamp(0, 31)`, and then
//! `rows * own[:, None]`.
//!
//! A library whose tables have more rows after those of the model takes the start off for its own tokens only. Here there are no more rows, so
//! `more` is false for any numbers:
//!
//! ```text
//! more = (ids >= 128) & (ids < 128)      Side with an empty range, which changes nothing in `own | more`
//! start = own * 32 + more * 7            Start, and none of the second
//! (own | more) * (ids - start)           ShiftedOwn, then Local
//! ```
//!
//! Only the last one is a value of the system, and only if every number is right: a rank whose rows end at 64 and that takes tokens up to 65
//! would add a row twice.

use moonlet_same::Expr;
use std::ops::Range;
use crate::cells::Cells;
use crate::cells::number::{elem, is_whole};
use crate::compute::{Computer, Known, Step};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Fixed, size};
use crate::system::{Moves, Program};

/// What a tensor is on the way from token numbers to their rows.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Rows {
    ids: Vec<Piece>,
    stage: Stage,
}

#[derive(Debug, Clone, PartialEq)]
enum Stage {
    /// `ids < n`
    Below(i64),
    /// `ids >= n`
    From(i64),
    /// Whether they are in this range, or not `inside`. Also as the numbers 1 and 0. `row` if it has one more axis, with one cell.
    Side { range: Range<i64>, inside: bool, row: bool },
    /// `ids - n`
    Shifted(i64),
    /// `by` for those in the range, and 0 for all others.
    Start { range: Range<i64>, by: i64 },
    /// `ids - by` for those in the range, and `ids` for all others.
    ShiftedOwn { range: Range<i64>, by: i64 },
    /// `ids - range.start`, and some row for those that are not in the range.
    Local(Range<i64>),
    /// Their rows, which are wrong for those that are not in the range.
    Looked { range: Range<i64>, tables: Vec<Piece> },
}

impl Rows {
    pub(crate) fn what(&self) -> &'static str {
        match self.stage {
            Stage::Looked { .. } => "rows of a table, with some row for each token whose row is on another rank",
            _ => "a part of a lookup that is used for something else",
        }
    }

    /// Whether the system adds up the parts of this lookup, and `no[..., None]` is a mask for its rows, which have one axis then.
    /// The rows of the other ranks have to be 0 in each part.
    pub(crate) fn is_added_up(&self, program: &Program, dtype: &str) -> bool {
        let Stage::Looked { tables, .. } = &self.stage else { return false };
        let sums = |of: usize| program.exchanges.iter().any(|x| x.moves == Moves::Reduce && x.of == of);
        tables.iter().filter(|t| t.dims.len() == 2).any(|t| self.ids.iter().any(|n| {
            let e = Expr { op: "lookup".into(), attrs: vec![t.dims[0][0].axis.clone()], reads: vec![t.of, n.of], result: 0, elem: elem(dtype).into() };
            program.lines(e).into_iter().any(sums)
        }))
    }

    /// The cells of `ids < n`, `ids >= n` and `ids - n`, if the ids are numbers that no input is in.
    pub(super) fn cells(&self, program: &Program) -> Option<Cells> {
        let ids = self.ids.iter().find_map(|p| program.tables.cells(p))?;
        let cell = |v: f64| match self.stage {
            Stage::Below(n) => Some(f64::from(v < n as f64)),
            Stage::From(n) => Some(f64::from(v >= n as f64)),
            // a larger number would not fit into each type
            Stage::Shifted(n) => Some(v - n as f64).filter(|v| v.abs() < f64::from(i32::MAX)),
            _ => None,
        };
        let cells = ids.cells.iter().map(|c| Some((cell(c.0)?, 0.0))).collect::<Option<Vec<_>>>()?;
        Some(Cells { shape: ids.shape, cells: cells.into() })
    }
}

impl Computer<'_> {
    pub(crate) fn rows_step(&self, out: &Tensor) -> Option<Rows> {
        let call = self.call;
        let op = self.op().trim_end_matches('_');
        let rows = |a: &str| if let Some(Step::Rows(r)) = (self.step)(call.arg(a).tensor()?) { Some(r) } else { None };
        if let Some((table, ids)) = match op {
            "embedding" => Some(("weight", "indices")),
            "index_select" if call.arg("dim").whole() == Some(0) => Some(("self", "index")),
            _ => None,
        } {
            let Rows { ids, stage: Stage::Local(range) } = rows(ids)? else { return None };
            let mut tables = self.known(call.arg(table).tensor()?).ok()?;
            tables.retain(|t| t.sums.is_empty() && t.some_rows() == Some(range.clone()));
            return (!tables.is_empty()).then_some(Rows { ids, stage: Stage::Looked { range, tables } });
        }
        if let Some(r) = rows("self").filter(|r| matches!(r.stage, Stage::Looked { .. })) {
            return self.on_tables(r, rows("other"), out);
        }
        if let Some(own) = self.rows_of_this_rank() {
            return Some(own);
        }
        if let Some(start) = self.start_of_own(out) {
            return Some(start);
        }
        let x = call.arg("self").tensor()?;
        let other = call.arg("other").whole();
        let after = || other?.checked_add(1);
        let ids = self.known(x).ok().map(|ids| ids.into_iter().filter(|p| p.sums.is_empty()).collect::<Vec<_>>());
        if let Some(ids) = ids.clone().filter(|_| op != "masked_fill") {
            let stage = match op {
                _ if ids.is_empty() || !is_whole(elem(&x.dtype)) => return None,
                "lt" => Stage::Below(other?),
                "le" => Stage::Below(after()?),
                "ge" => Stage::From(other?),
                "gt" => Stage::From(after()?),
                // the numbers have to fit
                "sub" if *call.arg("alpha") == Arg::Number(1.0) && out.dtype == x.dtype => Stage::Shifted(other?),
                _ => return None,
            };
            return Some(Rows { ids, stage });
        }
        let mut of = rows("self")?;
        of.stage = match (op, of.stage) {
            ("bitwise_or" | "logical_or" | "bitwise_and" | "logical_and", stage) if x.dtype == "bool" => {
                let more = rows("other")?;
                let and = op.ends_with("and");
                let side = match (stage, more.stage) {
                    (Stage::Below(end), Stage::From(start)) | (Stage::From(start), Stage::Below(end)) if and => Stage::Side { range: start..end, inside: true, row: false },
                    (Stage::Below(start), Stage::From(end)) | (Stage::From(end), Stage::Below(start)) if !and => Stage::Side { range: start..end, inside: false, row: false },
                    // `own | none`, and `~own & ~none`
                    (side, Stage::Side { range, inside, row: false }) | (Stage::Side { range, inside, row: false }, side) if range.is_empty() && inside != and && matches!(side, Stage::Side { inside, row: false, .. } if inside != and) => side,
                    _ => return None,
                };
                both(&mut of.ids, &more.ids)?;
                side
            }
            ("bitwise_not" | "logical_not", stage) if x.dtype == "bool" => match stage {
                Stage::Below(n) => Stage::From(n),
                Stage::From(n) => Stage::Below(n),
                Stage::Side { range, inside, row } => Stage::Side { range, inside: !inside, row },
                _ => return None,
            },
            // ids - 32 < 0 is ids < 32
            ("lt", Stage::Shifted(start)) => Stage::Below(start.checked_add(other?)?),
            ("le", Stage::Shifted(start)) => Stage::Below(start.checked_add(after()?)?),
            ("ge", Stage::Shifted(start)) => Stage::From(start.checked_add(other?)?),
            ("gt", Stage::Shifted(start)) => Stage::From(start.checked_add(after()?)?),
            ("_to_copy", side @ Stage::Side { .. }) if x.dtype == "bool" => side,
            ("unsqueeze" | "view" | "_unsafe_view" | "reshape", Stage::Side { range, inside, row: false }) if out.dtype == x.dtype && out.shape.split_last() == Some((&1, &x.shape)) => Stage::Side { range, inside, row: true },
            _ => return None,
        };
        Some(of)
    }

    /// The start of this rank's rows for its own tokens only, and the numbers without it.
    fn start_of_own(&self, out: &Tensor) -> Option<Rows> {
        let rows = |a: &str| if let Some(Step::Rows(r)) = (self.step)(self.call.arg(a).tensor()?) { Some(r) } else { None };
        let op = self.op().trim_end_matches('_');
        // a small type has no place for the number of a row
        if !matches!(elem(&out.dtype), "i32" | "i64") || matches!(op, "add" | "sub") && *self.call.arg("alpha") != Arg::Number(1.0) {
            return None;
        }
        match op {
            "mul" => {
                let Rows { ids, stage: Stage::Side { range, inside: true, row: false } } = rows("self")? else { return None };
                let by = self.call.arg("other").whole()?;
                Some(Rows { ids, stage: Stage::Start { range, by } })
            }
            "add" => {
                let (Rows { mut ids, stage: a @ Stage::Start { .. } }, Rows { ids: more, stage: b @ Stage::Start { .. } }) = (rows("self")?, rows("other")?) else { return None };
                both(&mut ids, &more)?;
                let nothing = |s: &Stage| matches!(s, Stage::Start { range, .. } if range.is_empty());
                let stage = if nothing(&b) { a } else if nothing(&a) { b } else { return None };
                Some(Rows { ids, stage })
            }
            "sub" => {
                let Rows { ids: more, stage: Stage::Start { range, by } } = rows("other")? else { return None };
                let mut ids = self.known(self.call.arg("self").tensor()?).ok()?;
                ids.retain(|p| p.sums.is_empty());
                both(&mut ids, &more)?;
                Some(Rows { ids, stage: Stage::ShiftedOwn { range, by } })
            }
            _ => None,
        }
    }

    /// `ids - start` for the tokens whose rows are on this rank, and the number of some row that is there for the others.
    fn rows_of_this_rank(&self) -> Option<Rows> {
        let arg = |a: &str| self.call.arg(a).tensor();
        // without a step these are the ids themselves, as on the first rank, where `start` is 0
        let shifted = |t: &Tensor| match (self.step)(t) {
            Some(Step::Rows(Rows { ids, stage: Stage::Shifted(start) })) => Some((ids, start)),
            Some(_) => None,
            None => Some((self.known(t).ok()?.into_iter().filter(|p| p.sums.is_empty()).collect(), 0)),
        }.filter(|(ids, _)| !ids.is_empty() && is_whole(elem(&t.dtype)) && t.dtype != "bool");
        // the mask, the numbers, what the others get, and whether the mask says which tokens are this rank's
        let (mask, x, value, inside) = match self.op().trim_end_matches('_') {
            "masked_fill" => (arg("mask")?, arg("self")?, self.number("value")?, false),
            "mul" if matches!((self.step)(arg("self")?), Some(Step::Rows(Rows { stage: Stage::Side { .. }, .. }))) => (arg("self")?, arg("other")?, 0.0, true),
            "mul" => (arg("other")?, arg("self")?, 0.0, true),
            "where" if let Some(n) = self.number("other") => (arg("condition")?, arg("self")?, n, true),
            "where" => (arg("condition")?, arg("other")?, self.number("self")?, false),
            "clamp" if self.number("min") == Some(0.0) => {
                let (ids, start) = shifted(arg("self")?)?;
                let cells = Arg::Number(self.number("max")?).whole()?.checked_add(1).filter(|n| *n > 0)?;
                // if no lookup in a divided table reads the numbers, this is only a clamp
                let divided = |table: usize, axis: &str| self.program.axes(table).iter().any(|(a, n)| *a == axis && *n as i64 > cells);
                let looks_up = self.program.whole.all().iter().any(|e| e.op == "lookup" && ids.iter().any(|p| p.of == e.reads[1]) && divided(e.reads[0], &e.attrs[0]));
                return looks_up.then_some(Rows { ids, stage: Stage::Local(start..start.checked_add(cells)?) });
            }
            _ => return None,
        };
        let (shifted_for, (mut ids, start)) = match (self.step)(x) {
            Some(Step::Rows(Rows { ids, stage: Stage::ShiftedOwn { range, by } })) => (Some(range), (ids, by)),
            _ => (None, shifted(x)?),
        };
        let value = Arg::Number(value).whole()?;
        let range = self.side(&mut ids, mask, inside, false)?;
        // the row has to be there
        (shifted_for.is_none_or(|own| own == range) && range.start == start && value >= 0 && range.end.checked_sub(start)? > value).then_some(Rows { ids, stage: Stage::Local(range) })
    }

    /// `f(table[ids])` is `f(table)[ids]` for everything that computes cell by cell. So the system can have the first or the second.
    fn on_tables(&self, rows: Rows, other: Option<Rows>, out: &Tensor) -> Option<Rows> {
        let Rows { mut ids, stage: Stage::Looked { range, tables } } = rows else { return None };
        let call = self.call;
        let (x, n) = (call.arg("self").tensor()?, ids[0].dims.len());
        if out.shape.get(..n)? != &x.shape[..n] {
            return None;
        }
        // the same with the rows of the table, and not of the tokens
        let shape: Vec<usize> = [&[(range.end - range.start) as usize], &out.shape[n..]].concat();
        let whole = Tensor { shape: shape.clone(), ..out.clone() };
        let op = self.op().trim_end_matches('_');
        let made: Vec<Piece> = match op {
            "view" | "_unsafe_view" | "reshape" | "unsqueeze" | "squeeze" | "clone" | "contiguous" | "detach" | "alias" if x.dtype == out.dtype => tables.iter().filter_map(|t| t.viewed(&shape)).collect(),
            "_to_copy" if x.dtype == out.dtype => tables,
            "_to_copy" => self.unary_of("convert", &tables, &whole, None).ok()?,
            "silu" | "exp" | "log" | "erf" | "cos" | "sin" => self.unary_of(op, &tables, &whole, None).ok()?,
            "mul" | "add" | "sub" => {
                let Rows { ids: more, stage: Stage::Looked { tables: others, .. } } = other? else { return None };
                both(&mut ids, &more)?;
                let plain = op == "mul" || *call.arg("alpha") == Arg::Number(1.0);
                if !plain || call.arg("other").tensor()?.shape.len() != x.shape.len() {
                    return None;
                }
                self.elementwise(op, tables, others, &whole).ok()?
            }
            _ => return None,
        };
        let mut tables = self.program.alike(made);
        tables.retain(|t| t.shape() == shape && t.some_rows() == Some(range.clone()));
        (!tables.is_empty()).then_some(Rows { ids, stage: Stage::Looked { range, tables } })
    }

    /// Rows that are 0 for all tokens whose rows are on another rank.
    pub(crate) fn rows_end(&self, out: &Tensor) -> Option<Known> {
        // torch.where(no, 0, rows) is rows.masked_fill(no, 0)
        // before PyTorch 2.16, rows[no] = 0 is index_put_, and its mask has no axis for the columns
        if let (Arg::List(at), "index_put") = (self.call.arg("indices"), self.op().trim_end_matches('_'))
            && let ([Arg::Tensor { tensor: no, .. }], Some(Step::Constant(0.0)), Arg::Bool(false)) = (&at[..], (self.step)(self.call.arg("values").tensor()?), self.call.arg("accumulate"))
        {
            return self.rows_kept(out, self.call.arg("self").tensor()?, no, false, false);
        }
        let arg = |a: &str| self.call.arg(a).tensor();
        let zero = |a: &str| arg(a).is_some_and(|t| matches!((self.step)(t), Some(Step::Constant(0.0))));
        let (rows, mask, inside) = match self.op().trim_end_matches('_') {
            "masked_fill" if self.number("value") == Some(0.0) => ("self", "mask", false),
            "where" if zero("self") => ("other", "condition", false),
            "where" if zero("other") => ("self", "condition", true),
            "mul" if matches!((self.step)(arg("self")?), Some(Step::Rows(Rows { stage: Stage::Looked { .. }, .. }))) => ("self", "other", true),
            "mul" => ("other", "self", true),
            _ => return None,
        };
        self.rows_kept(out, arg(rows)?, arg(mask)?, inside, true)
    }

    /// `inside`: whether the mask says which rows stay. `row`: whether it has an axis for the columns.
    fn rows_kept(&self, out: &Tensor, rows: &Tensor, mask: &Tensor, inside: bool, row: bool) -> Option<Known> {
        let Some(Step::Rows(Rows { mut ids, stage: Stage::Looked { range, tables } })) = (self.step)(rows) else { return None };
        // a zero of a larger type or shape would change that of the result
        if out.dtype != rows.dtype || out.shape != rows.shape || self.side(&mut ids, mask, inside, row)? != range {
            return None;
        }
        let mut found = vec![];
        for t in &tables {
            let axis = &t.dims[0][0].axis;
            let (which, fixed): (Fixed, Fixed) = t.fixed.clone().into_iter().partition(|(d, _)| d.axis == *axis);
            for n in ids.iter().filter(|n| n.fixed.keys().chain(n.dims.iter().flatten()).all(|d| t.fixed.keys().chain(t.dims.iter().flatten()).all(|e| e.axis != d.axis))) {
                let e = Expr { op: "lookup".into(), attrs: vec![axis.clone()], reads: vec![t.of, n.of], result: 0, elem: elem(&out.dtype).into() };
                let dims: Vec<_> = n.dims.iter().chain(&t.dims[1..]).cloned().collect();
                let fixed: Fixed = fixed.iter().chain(&n.fixed).map(|(d, k)| (d.clone(), *k)).collect();
                found.extend(self.program.lines(e).into_iter().map(|of| Piece { of, dims: dims.clone(), fixed: fixed.clone(), sums: vec![which.clone()] }));
            }
        }
        (!found.is_empty()).then_some(Ok(found))
    }

    /// The range of this mask, if it is made from the same numbers, and is of this side.
    fn side(&self, ids: &mut Vec<Piece>, mask: &Tensor, of_inside: bool, of_row: bool) -> Option<Range<i64>> {
        let Some(Step::Rows(Rows { ids: of, stage: Stage::Side { range, inside, row } })) = (self.step)(mask) else { return None };
        both(ids, &of)?;
        ((inside, row) == (of_inside, of_row)).then_some(range)
    }
}

/// Only what is in both. `None` if nothing is.
fn both(a: &mut Vec<Piece>, b: &[Piece]) -> Option<()> {
    a.retain(|p| b.contains(p));
    (!a.is_empty()).then_some(())
}

impl Piece {
    /// The rows that a piece of a table has, if they are some and not all.
    pub(crate) fn some_rows(&self) -> Option<Range<i64>> {
        let [d] = &self.dims.first()?[..] else { return None };
        let which: Vec<(&Digit, &usize)> = self.fixed.iter().filter(|(f, _)| f.axis == d.axis).collect();
        let [(which, k)] = which[..] else { return None };
        let cells = size(&self.dims[0]);
        (d.inner == 1 && which.inner == cells).then(|| (k * cells) as i64..((k + 1) * cells) as i64)
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer};
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load ids ← ext → ids : {tok:4} i64 ^
  chip:ld3: load u ← ext → u : {tok:4} i64 ^
  chip:ld2: load t ← ext → t : {v:8/chip, h:4} f32
  chip:e1: lookup t[v/chip, h], ids[tok] axis=v → y.p : {tok:4, h:4} f32 +chip  after(chip:ld2, chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, h:4} f32 ^  after(chip:e1)
  return y
";

    /// The steps of rank 1 as they have to be, once `from` in them is `to`. There are as many tokens as columns, so that a mask fits in two ways.
    #[test_case("", "" => "matches"; "as it has to be")]
    #[test_case("self=%2, other=%3", "self=%3, other=%2" => "matches"; "the mask the other way round")]
    #[test_case("value=0) -> %6", "value=3) -> %6" => "matches"; "another row of the piece")]
    #[test_case("value=0) -> %6", "value=4) -> %6" => "unclear"; "a row that is not there")]
    #[test_case("value=0) -> %6", "value=-1) -> %6" => "unclear"; "a row before the first")]
    #[test_case("value=0) -> %9", "value=1) -> %9" => "different"; "ones and not zeros")]
    #[test_case("other=4) -> %2", "other=3) -> %2" => "unclear"; "a token too many at the start")]
    #[test_case("other=8) -> %3", "other=7) -> %3" => "different"; "a token less at the end")]
    #[test_case("other=4, alpha=1", "other=3, alpha=1" => "different"; "another start")]
    #[test_case("other=4, alpha=1", "other=4, alpha=2" => "unclear"; "twice the start")]
    #[test_case("aten::ge", "aten::gt" => "looks equal"; "a comparison that is not known")]
    #[test_case("aten::bitwise_or", "aten::bitwise_and" => "unclear"; "tokens on both sides")]
    #[test_case("dim=-1) -> %8:bool[4,1]", "dim=0) -> %8:bool[1,4]" => "different"; "columns and not rows")]
    #[test_case("mask=%8", "mask=%4" => "different"; "a mask without the axis for columns")]
    #[test_case("%1:float32[4,4]&1 at [4,0]", "%1:float32[4,4]&1 at [0,0]" => "different"; "the rows of the other rank")]
    #[test_case("aten::unsqueeze(self=%4", "aten::ge(self=%0, other=7) -> %11:bool[4]&11 @ f.py:5\naten::bitwise_or(self=%2, other=%11) -> %12:bool[4]&12 @ f.py:5\naten::unsqueeze(self=%12" => "different"; "another end for the zeros")]
    #[test_case("aten::ge(self=%0", "aten::ge(self=%10" => "looks equal"; "the end of other tokens")]
    #[test_case("aten::sub(self=%0", "aten::sub(self=%10" => "unclear"; "the start of other tokens")]
    #[test_case("aten::masked_fill(self=%7, mask=%8, value=0) -> %9:float32[4,4]&9", "aten::lift_fresh(self=%11:float32[]&11, value=0.0) -> %11 @ f.py:5\naten::index_put_(self=!%7, indices=[%4], values=%11, accumulate=false) -> %7 @ f.py:5\naten::clone(self=%7) -> %9:float32[4,4]&9" => "matches"; "zeros in an earlier version of PyTorch")]
    #[test_case("aten::masked_fill(self=%7, mask=%8, value=0) -> %9:float32[4,4]&9", "aten::lift_fresh(self=%11:float32[]&11, value=1.0) -> %11 @ f.py:5\naten::index_put_(self=!%7, indices=[%4], values=%11, accumulate=false) -> %7 @ f.py:5\naten::clone(self=%7) -> %9:float32[4,4]&9" => "unclear"; "ones in an earlier version")]
    #[test_case("aten::masked_fill(self=%7, mask=%8, value=0) -> %9:float32[4,4]&9", "aten::lift_fresh(self=%11:float32[]&11, value=0.0) -> %11 @ f.py:5\naten::index_put_(self=!%7, indices=[%2], values=%11, accumulate=false) -> %7 @ f.py:5\naten::clone(self=%7) -> %9:float32[4,4]&9" => "unclear"; "zeros at one end only, in an earlier version")]
    fn steps(from: &str, to: &str) -> &'static str {
        let run = |r: usize| {
            let (lo, hi) = (4 * r, 4 * r + 4);
            format!("moonlet recording 1\ntorch 2.16.0\nrank {r} of 2\ninput ids %0:int64[4]&0\ninput t %1:float32[4,4]&1 at [{lo},0]\ninput u %10:int64[4]&10\n\
aten::lt(self=%0, other={lo}) -> %2:bool[4]&2 @ f.py:1\naten::ge(self=%0, other={hi}) -> %3:bool[4]&3 @ f.py:1\n\
aten::bitwise_or(self=%2, other=%3) -> %4:bool[4]&4 @ f.py:1\naten::sub(self=%0, other={lo}, alpha=1) -> %5:int64[4]&5 @ f.py:2\n\
aten::masked_fill(self=%5, mask=%4, value=0) -> %6:int64[4]&6 @ f.py:3\naten::embedding(weight=%1, indices=%6) -> %7:float32[4,4]&7 @ f.py:4\n\
aten::unsqueeze(self=%4, dim=-1) -> %8:bool[4,1]&4 @ f.py:5\naten::masked_fill(self=%7, mask=%8, value=0) -> %9:float32[4,4]&9 @ f.py:5\n\
begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:6\nwaited 0\nresult %9 @ f.py:7\nfinished\n")
        };
        assert!(run(1).contains(from));
        let logs = [("rank0.rec".to_string(), run(0)), ("rank1.rec".to_string(), run(1).replace(from, to))];
        match follow(&moonlet::System::parse("s", SYSTEM).unwrap(), &logs, &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// `own = (ids >= LO) & (ids < HI)`, a row for each token in `%6`, and the rows of the others as 0 in `%9`.
    const OWN: &str = "ge(self=%0, other=LO) -> %2:bool[4]&2; lt(self=%0, other=HI) -> %3:bool[4]&3; bitwise_and(self=%2, other=%3) -> %4:bool[4]&4; sub(self=%0, other=LO, alpha=1) -> %5:int64[4]&5";
    const NOT: &str = "bitwise_not(self=%4) -> %14:bool[4]&14";
    const FILLED: &str = "masked_fill(self=%5, mask=%14, value=0) -> %6:int64[4]&6";
    const TIMES: &str = "mul(self=%4, other=%5) -> %6:int64[4]&6";
    const CLAMP: &str = "clamp(self=%5, min=0, max=3) -> %6:int64[4]&6";
    const LOOKED: &str = "embedding(weight=%1, indices=%6) -> %7:float32[4,4]&7";
    const ZEROED: &str = "unsqueeze(self=%14, dim=1) -> %8:bool[4,1]&14; masked_fill(self=%7, mask=%8, value=0) -> %9:float32[4,4]&9";
    const KEPT: &str = "unsqueeze(self=%4, dim=1) -> %8:bool[4,1]&4; mul(self=%7, other=%8) -> %9:float32[4,4]&9";

    /// Tokens after those of the table, of which there are none, and the numbers of its own rows with a start that the others do not lose.
    const NONE: &str = "ge(self=%0, other=8) -> %18:bool[4]&18; lt(self=%0, other=8) -> %19:bool[4]&19; bitwise_and(self=%18, other=%19) -> %20:bool[4]&20";
    const OFFSET: &str = "mul(self=%4, other=LO) -> %21:int64[4]&21; mul(self=%20, other=7) -> %22:int64[4]&22; add(self=%21, other=%22, alpha=1) -> %23:int64[4]&23; bitwise_or(self=%4, other=%20) -> %24:bool[4]&24; sub(self=%0, other=%23, alpha=1) -> %25:int64[4]&25; mul(self=%24, other=%25) -> %6:int64[4]&6";

    /// `to` for `from` is only on rank 1, whose rows are 4 to 8.
    #[test_case(&[OWN, NOT, FILLED, LOOKED, ZEROED], "", "" => "matches"; "not its own, filled twice")]
    #[test_case(&[OWN, NOT, TIMES, LOOKED, ZEROED], "", "" => "matches"; "times the mask, then filled")]
    #[test_case(&[OWN, NOT, CLAMP, LOOKED, ZEROED], "", "" => "matches"; "clamped, then filled")]
    #[test_case(&[OWN, NOT, FILLED, LOOKED, KEPT], "", "" => "matches"; "filled, then times the mask")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "", "" => "matches"; "times the mask twice")]
    #[test_case(&[OWN, CLAMP, LOOKED, KEPT], "", "" => "matches"; "clamped, then times the mask")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "mul(self=%4, other=%5)", "mul(self=%5, other=%4)" => "matches"; "the numbers times the mask")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "mul(self=%7, other=%8)", "mul(self=%8, other=%7)" => "matches"; "the mask times the rows")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "ge(self=%0, other=4)", "gt(self=%0, other=3)" => "matches"; "after the one before")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "ge(self=%0, other=4) -> %2:bool[4]&2", "lt(self=%0, other=4) -> %12:bool[4]&12; bitwise_not(self=%12) -> %2:bool[4]&2" => "matches"; "not before the first")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "mul(self=%7, other=%8)", "lift_fresh(self=%11:float32[]&11, value=0.0) -> %11; where(condition=%8, self=%7, other=%11)" => "matches"; "where the rows are its own")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "bitwise_and(self=%2, other=%3)", "ge(self=%10, other=4) -> %12:bool[4]&12; lt(self=%10, other=8) -> %13:bool[4]&13; bitwise_and(self=%12, other=%13)" => "different"; "the mask of other tokens")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "lt(self=%0, other=8)", "le(self=%0, other=7)" => "matches"; "up to the last one")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "mul(self=%4, other=%5)", "_to_copy(self=%4, dtype=?dtype) -> %11:int64[4]&11; mul(self=%11, other=%5)" => "matches"; "the mask as numbers")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "mul(self=%7, other=%8)", "_to_copy(self=%8, dtype=?dtype) -> %11:float32[4,1]&11; mul(self=%7, other=%11)" => "matches"; "the mask as numbers of the rows")]
    #[test_case(&[OWN, NOT, TIMES, LOOKED, ZEROED], "mul(self=%4, other=%5) -> %6:int64[4]&6", "lift_fresh(self=%11:int64[]&11, value=0) -> %11; where(condition=%4, self=%5, other=%11) -> %6:int64[4]&6" => "matches"; "where the tokens are its own")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "ge(self=%0, other=4)", "ge(self=%0, other=3)" => "unclear"; "a mask that starts too early, with a row before the first")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "ge(self=%0, other=4)", "gt(self=%0, other=4)" => "different"; "without the first one")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "lt(self=%0, other=8)", "lt(self=%0, other=7)" => "different"; "without the last one")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "lt(self=%0, other=8)", "lt(self=%10, other=8)" => "looks equal"; "the end of other tokens")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "sub(self=%0, other=4", "sub(self=%0, other=5" => "different"; "another start")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "sub(self=%0", "sub(self=%10" => "unclear"; "the start of other tokens, whose rows can be elsewhere")]
    #[test_case(&[OWN, NOT, TIMES, LOOKED, KEPT], "mul(self=%4, other=%5)", "mul(self=%14, other=%5)" => "unclear"; "the numbers of the others, which are not in this piece")]
    #[test_case(&[OWN, NOT, TIMES, LOOKED, KEPT], "unsqueeze(self=%4", "unsqueeze(self=%14" => "different"; "the rows of the others")]
    #[test_case(&[OWN, NOT, TIMES, LOOKED, ZEROED], "unsqueeze(self=%14", "unsqueeze(self=%4" => "different"; "zeros for its own")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "dim=1) -> %8:bool[4,1]&4", "dim=0) -> %8:bool[1,4]&4" => "different"; "columns and not rows")]
    #[test_case(&[OWN, TIMES, LOOKED, KEPT], "mul(self=%7, other=%8)", "alias(self=%7)" => "different"; "without zeros")]
    #[test_case(&[OWN, CLAMP, LOOKED, KEPT], "max=3", "max=2" => "different"; "clamped to a row less")]
    #[test_case(&[OWN, CLAMP, LOOKED, KEPT], "min=0", "min=1" => "different"; "clamped to the second row")]
    #[test_case(&[OWN, CLAMP, LOOKED, KEPT], "clamp(self=%5", "clamp(self=%0" => "different"; "clamped without the start")]
    #[test_case(&[OWN, CLAMP, LOOKED, KEPT], "lt(self=%0, other=8)", "lt(self=%0, other=7)" => "different"; "clamped, and without the last one")]
    #[test_case(&[OWN, CLAMP, LOOKED, KEPT], "&1 at [4,0]", "&1 at [0,0]" => "different"; "the rows of the other rank")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "", "" => "matches"; "the start for its own tokens only")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "sub(self=%0, other=%23, alpha=1)", "sub(self=%0, other=%21, alpha=1)" => "matches"; "without the start of the tokens that nobody has")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "add(self=%21, other=%22", "add(self=%22, other=%21" => "matches"; "the starts the other way round")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "bitwise_or(self=%4, other=%20)", "bitwise_or(self=%20, other=%4)" => "matches"; "nobody's tokens first")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "mul(self=%24, other=%25)", "mul(self=%4, other=%25)" => "matches"; "without the mask of nobody's tokens")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "ge(self=%0, other=8) -> %18", "ge(self=%0, other=7) -> %18" => "unclear"; "a second start for one of its tokens, which is before the first row")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "lt(self=%0, other=8) -> %19", "lt(self=%0, other=9) -> %19" => "looks equal"; "a token after the table, which no numbers have")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "bitwise_or(self=%4, other=%20)", "bitwise_and(self=%4, other=%20)" => "different"; "no tokens")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "mul(self=%4, other=4)", "mul(self=%4, other=3)" => "different"; "another start for its own tokens")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "mul(self=%4, other=4)", "mul(self=%2, other=4)" => "looks equal"; "the start for all tokens from the first on")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "add(self=%21, other=%22, alpha=1)", "add(self=%21, other=%22, alpha=2)" => "looks equal"; "twice nothing")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "add(self=%21, other=%22", "add(self=%21, other=%21" => "unclear"; "the start twice, which is before the first row")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "sub(self=%0, other=%23, alpha=1)", "sub(self=%0, other=%23, alpha=2)" => "unclear"; "the start taken off twice")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "sub(self=%0", "sub(self=%10" => "unclear"; "the start for its own taken off other tokens")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "lt(self=%0, other=8) -> %3", "lt(self=%0, other=7) -> %3" => "different"; "the start for its own, without the last one")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "mul(self=%4, other=4)", "lt(self=%0, other=7) -> %26:bool[4]&26; bitwise_and(self=%2, other=%26) -> %27:bool[4]&27; mul(self=%27, other=4)" => "unclear"; "no start for its last token")]
    #[test_case(&[OWN, NOT, NONE, OFFSET, LOOKED, KEPT], "mul(self=%4, other=4)", "mul(self=%14, other=4)" => "unclear"; "the start for the tokens of the others")]
    #[test_case(&[OWN, NONE, OFFSET, LOOKED, KEPT], "mul(self=%4, other=4) -> %21:int64", "_to_copy(self=%4, dtype=?dtype) -> %26:int8[4]&26; mul(self=%26, other=4) -> %21:int8" => "looks equal"; "the start in a type that has no place for most rows")]
    fn own_rows(run: &[&str], from: &str, to: &str) -> &'static str {
        let logs = [0, 1].map(|r| {
            let run = format!("input ids %0:int64[4]&0; input t %1:float32[4,4]&1 at [LO,0]; input u %10:int64[4]&10; {}", run.join("; ")).replace("LO", &(4 * r).to_string()).replace("HI", &(4 * r + 4).to_string());
            assert!(r == 0 || run.contains(from), "{run}");
            let run = if r == 1 { run.replace(from, to) } else { run };
            let run: String = run.split("; ").map(|l| if l.starts_with("input") { format!("{l}\n") } else { format!("aten::{l} @ f.py:1\n") }).collect();
            (format!("rank{r}.rec"), format!("moonlet recording 1\ntorch 2.16.0\nrank {r} of 2\n{run}begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:6\nwaited 0\nresult %9 @ f.py:7\nfinished\n"))
        });
        match follow(&moonlet::System::parse("s", SYSTEM).unwrap(), &logs, &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// Rows of `t ⊙ s`, looked up in both tables. The numbers of the second table are of `ids`, and end where the piece does.
    #[test_case(0, 8 => "matches"; "the same rows")]
    #[test_case(10, 8 => "different"; "rows for other tokens")]
    #[test_case(0, 7 => "different"; "another end")]
    fn products(ids: usize, end: usize) -> &'static str {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram
  chip:ld1: load ids ← ext → ids : {tok:4} i64 ^\n  chip:ld2: load u ← ext → u : {tok:4} i64 ^
  chip:ld3: load t ← ext → t : {v:8/chip, h:4} f32\n  chip:ld4: load s ← ext → s : {v:8/chip, h:4} f32
  chip:e1: mul t[v/chip, h], s[v/chip, h] → m : {v:8/chip, h:4} f32  after(chip:ld3, chip:ld4)
  chip:e2: lookup m[v/chip, h], ids[tok] axis=v → y.p : {tok:4, h:4} f32 +chip  after(chip:e1, chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, h:4} f32 ^  after(chip:e2)\n  return y\n";
        let logs = [0, 1].map(|r| {
            let at = |ids: usize, end: usize, n: usize| format!("\
aten::lt(self=%{ids}, other={}) -> %{}:bool[4]&{} @ f.py:1\naten::ge(self=%{ids}, other={end}) -> %{}:bool[4]&{} @ f.py:1\n\
aten::bitwise_or(self=%{}, other=%{}) -> %{}:bool[4]&{} @ f.py:1\naten::sub(self=%{ids}, other={}, alpha=1) -> %{}:int64[4]&{} @ f.py:2\n\
aten::masked_fill(self=%{}, mask=%{}, value=0) -> %{}:int64[4]&{} @ f.py:3\n", 4 * r, n, n, n + 1, n + 1, n, n + 1, n + 2, n + 2, 4 * r, n + 3, n + 3, n + 3, n + 2, n + 4, n + 4);
            let end = if r == 1 { end } else { 4 };
            let log = format!("moonlet recording 1\ntorch 2.16.0\nrank {r} of 2\ninput ids %0:int64[4]&0\ninput u %10:int64[4]&10\ninput t %1:float32[4,4]&1 at [{start},0]\ninput s %2:float32[4,4]&2 at [{start},0]\n{}{}\
aten::embedding(weight=%1, indices=%24) -> %3:float32[4,4]&3 @ f.py:4\naten::embedding(weight=%2, indices=%34) -> %4:float32[4,4]&4 @ f.py:4\n\
aten::mul(self=%3, other=%4) -> %5:float32[4,4]&5 @ f.py:4\naten::unsqueeze(self=%22, dim=-1) -> %6:bool[4,1]&22 @ f.py:5\n\
aten::masked_fill(self=%5, mask=%6, value=0) -> %7:float32[4,4]&7 @ f.py:5\n\
begin 0 c10d::allreduce_(tensors=[%7]) group 0 [0,1] reduce sum @ f.py:6\nwaited 0\nresult %7 @ f.py:7\nfinished\n", at(0, 4 * r + 4, 20), at(ids, end, 30), start = 4 * r);
            (format!("rank{r}.rec"), log)
        });
        match follow(&moonlet::System::parse("s", system).unwrap(), &logs, &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// The ids are positions, which the program makes by itself. Their comparisons are numbers, and still steps of a lookup.
    #[test_case(8 => "matches"; "as it has to be")]
    #[test_case(7 => "different"; "another end")]
    fn positions(end: usize) -> &'static str {
        let system = SYSTEM.replace("load ids ← ext → ids : {tok:4} i64 ^", "load w ← ext → w : {tok:4} i64 ^").replace("  chip:e1: lookup", "  chip:e2: position axis=tok → ids : {tok:4} i32 ^\n  chip:e1: lookup").replace("chip:ld2, chip:ld1", "chip:ld2, chip:e2")
            .replace("chip:e1", "chip:e9").replace("chip:e2", "chip:e1").replace("chip:e9", "chip:e2").replace("v:8", "v:6").replace("tok:4", "tok:6");
        let logs = [0, 1].map(|r| {
            let (lo, hi) = (3 * r, if r == 1 { end - 2 } else { 3 });
            (format!("rank{r}.rec"), format!("moonlet recording 1\nrank {r} of 2\ninput w %10:int64[6]&10\ninput u %11:int64[6]&11\ninput t %1:float32[3,4]&1 at [{lo},0]\naten::arange(end=6, dtype=none) -> %0:int64[6]&0 @ f.py:1\n\
                aten::lt(self=%0, other={lo}) -> %2:bool[6]&2 @ f.py:1\naten::ge(self=%0, other={hi}) -> %3:bool[6]&3 @ f.py:1\naten::bitwise_or(self=%2, other=%3) -> %4:bool[6]&4 @ f.py:1\n\
                aten::sub(self=%0, other={lo}, alpha=1) -> %5:int64[6]&5 @ f.py:2\naten::masked_fill(self=%5, mask=%4, value=0) -> %6:int64[6]&6 @ f.py:3\naten::embedding(weight=%1, indices=%6) -> %7:float32[6,4]&7 @ f.py:4\n\
                aten::unsqueeze(self=%4, dim=-1) -> %8:bool[6,1]&4 @ f.py:5\naten::masked_fill(self=%7, mask=%8, value=0) -> %9:float32[6,4]&9 @ f.py:5\nbegin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:6\nwaited 0\nresult %9 @ f.py:7\nfinished\n"))
        });
        match follow(&moonlet::System::parse("s", &system).unwrap(), &logs, &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }
}
