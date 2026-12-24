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
use crate::system::Program;

/// What a tensor is on the way from token numbers to their rows.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Rows {
    /// Each piece that the token numbers are.
    ids: Vec<Piece>,
    stage: Stage,
}

#[derive(Debug, Clone, PartialEq)]
enum Stage {
    /// `ids < n`
    Below(i64),
    /// `ids >= n`
    From(i64),
    /// Whether they are not in this range. `row` if it has one more axis, with one cell.
    Outside { range: Range<i64>, row: bool },
    /// `ids - n`
    Shifted(i64),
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

    /// The cells of `ids < n` and `ids >= n`, if the ids are numbers that no input is in.
    pub(super) fn compared(&self, program: &Program) -> Option<Cells> {
        let ids = self.ids.iter().find_map(|p| program.tables.cells(p))?;
        let holds = |v: f64| match self.stage {
            Stage::Below(n) => Some(v < n as f64),
            Stage::From(n) => Some(v >= n as f64),
            _ => None,
        };
        let cells = ids.cells.iter().map(|c| Some((f64::from(holds(c.0)?), 0.0))).collect::<Option<Vec<_>>>()?;
        Some(Cells { shape: ids.shape, cells: cells.into() })
    }
}

impl Computer<'_> {
    /// The step that this operation makes, if it is one.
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
        let x = call.arg("self").tensor()?;
        let other = call.arg("other").whole();
        let ids = self.known(x).ok().map(|ids| ids.into_iter().filter(|p| p.sums.is_empty()).collect::<Vec<_>>());
        if let Some(ids) = ids.clone().filter(|_| op != "masked_fill") {
            let stage = match op {
                _ if ids.is_empty() || !is_whole(elem(&x.dtype)) => return None,
                "lt" => Stage::Below(other?),
                "ge" => Stage::From(other?),
                // the numbers have to fit
                "sub" if *call.arg("alpha") == Arg::Number(1.0) && out.dtype == x.dtype => Stage::Shifted(other?),
                _ => return None,
            };
            return Some(Rows { ids, stage });
        }
        // the first rank takes 0 off
        let mut of = rows("self").or_else(|| Some(Rows { ids: ids.filter(|_| is_whole(elem(&x.dtype)))?, stage: Stage::Shifted(0) }))?;
        of.stage = match (op, of.stage) {
            ("bitwise_or" | "logical_or", stage) => {
                let more = rows("other")?;
                let (Stage::Below(a), Stage::From(b)) = (match (stage, more.stage) {
                    (a @ Stage::Below(_), b) => (a, b),
                    (b, a) => (a, b),
                }) else { return None };
                both(&mut of.ids, &more.ids)?;
                Stage::Outside { range: a..b, row: false }
            }
            // ids - 32 < 0 is ids < 32
            ("lt", Stage::Shifted(start)) => Stage::Below(start.checked_add(other?)?),
            ("ge", Stage::Shifted(start)) => Stage::From(start.checked_add(other?)?),
            ("unsqueeze", Stage::Outside { range, row: false }) if out.shape[..out.shape.len() - 1] == x.shape => Stage::Outside { range, row: true },
            ("masked_fill", Stage::Shifted(start)) => {
                let (range, value) = (self.outside(&mut of.ids, call.arg("mask").tensor()?, false)?, Arg::Number(self.number("value")?).whole()?);
                // the row has to be there
                (range.start == start && (0..range.end - range.start).contains(&value)).then_some(Stage::Local(range))?
            }
            _ => return None,
        };
        Some(of)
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
            "silu" | "exp" | "log" | "cos" | "sin" => self.unary_of(op, &tables, &whole, None).ok()?,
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

    /// The last operation, if it is one: rows that are 0 for all tokens whose rows are on another rank.
    pub(crate) fn rows_end(&self, out: &Tensor) -> Option<Known> {
        // torch.where(no, 0, rows) is rows.masked_fill(no, 0)
        // before PyTorch 2.16, rows[no] = 0 is index_put_, and its mask has no axis for the columns
        if let (Arg::List(at), "index_put") = (self.call.arg("indices"), self.op().trim_end_matches('_'))
            && let ([Arg::Tensor { tensor: no, .. }], Some(Step::Constant(0.0)), Arg::Bool(false)) = (&at[..], (self.step)(self.call.arg("values").tensor()?), self.call.arg("accumulate"))
        {
            return self.rows_kept(out, self.call.arg("self").tensor()?, no, false);
        }
        let (rows, mask) = match self.op().trim_end_matches('_') {
            "masked_fill" if self.number("value") == Some(0.0) => ("self", "mask"),
            "where" if matches!((self.step)(self.call.arg("self").tensor()?), Some(Step::Constant(0.0))) => ("other", "condition"),
            _ => return None,
        };
        self.rows_kept(out, self.call.arg(rows).tensor()?, self.call.arg(mask).tensor()?, true)
    }

    /// `rows` with 0 where `mask` says so. `row`: whether the mask has an axis for the columns.
    fn rows_kept(&self, out: &Tensor, rows: &Tensor, mask: &Tensor, row: bool) -> Option<Known> {
        let Some(Step::Rows(Rows { mut ids, stage: Stage::Looked { range, tables } })) = (self.step)(rows) else { return None };
        // a zero of a larger type or shape would change that of the result
        if out.dtype != rows.dtype || out.shape != rows.shape || self.outside(&mut ids, mask, row)? != range {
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

    /// The range of this mask, if it is made from the same numbers.
    fn outside(&self, ids: &mut Vec<Piece>, mask: &Tensor, needs_row: bool) -> Option<Range<i64>> {
        let Some(Step::Rows(Rows { ids: of, stage: Stage::Outside { range, row } })) = (self.step)(mask) else { return None };
        both(ids, &of)?;
        (row == needs_row).then_some(range)
    }
}

/// Only what is in both. `None` if nothing is.
fn both(a: &mut Vec<Piece>, b: &[Piece]) -> Option<()> {
    a.retain(|p| b.contains(p));
    (!a.is_empty()).then_some(())
}

impl Piece {
    /// The rows that a piece of a table has, if they are some and not all.
    fn some_rows(&self) -> Option<Range<i64>> {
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
            format!("moonlet log 1\ntorch 2.16.0\nrank {r} of 2\ninput ids %0:int64[4]&0\ninput t %1:float32[4,4]&1 at [{lo},0]\ninput u %10:int64[4]&10\n\
aten::lt(self=%0, other={lo}) -> %2:bool[4]&2 @ f.py:1\naten::ge(self=%0, other={hi}) -> %3:bool[4]&3 @ f.py:1\n\
aten::bitwise_or(self=%2, other=%3) -> %4:bool[4]&4 @ f.py:1\naten::sub(self=%0, other={lo}, alpha=1) -> %5:int64[4]&5 @ f.py:2\n\
aten::masked_fill(self=%5, mask=%4, value=0) -> %6:int64[4]&6 @ f.py:3\naten::embedding(weight=%1, indices=%6) -> %7:float32[4,4]&7 @ f.py:4\n\
aten::unsqueeze(self=%4, dim=-1) -> %8:bool[4,1]&4 @ f.py:5\naten::masked_fill(self=%7, mask=%8, value=0) -> %9:float32[4,4]&9 @ f.py:5\n\
begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce sum @ f.py:6\nwaited 0\nresult %9 @ f.py:7\nfinished\n")
        };
        assert!(run(1).contains(from));
        let logs = [("rank0.log".to_string(), run(0)), ("rank1.log".to_string(), run(1).replace(from, to))];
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
            let log = format!("moonlet log 1\ntorch 2.16.0\nrank {r} of 2\ninput ids %0:int64[4]&0\ninput u %10:int64[4]&10\ninput t %1:float32[4,4]&1 at [{start},0]\ninput s %2:float32[4,4]&2 at [{start},0]\n{}{}\
aten::embedding(weight=%1, indices=%24) -> %3:float32[4,4]&3 @ f.py:4\naten::embedding(weight=%2, indices=%34) -> %4:float32[4,4]&4 @ f.py:4\n\
aten::mul(self=%3, other=%4) -> %5:float32[4,4]&5 @ f.py:4\naten::unsqueeze(self=%22, dim=-1) -> %6:bool[4,1]&22 @ f.py:5\n\
aten::masked_fill(self=%5, mask=%6, value=0) -> %7:float32[4,4]&7 @ f.py:5\n\
begin 0 c10d::allreduce_(tensors=[%7]) group 0 [0,1] reduce sum @ f.py:6\nwaited 0\nresult %7 @ f.py:7\nfinished\n", at(0, 4 * r + 4, 20), at(ids, end, 30), start = 4 * r);
            (format!("rank{r}.log"), log)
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
            (format!("rank{r}.log"), format!("moonlet log 1\nrank {r} of 2\ninput w %10:int64[6]&10\ninput u %11:int64[6]&11\ninput t %1:float32[3,4]&1 at [{lo},0]\naten::arange(end=6, dtype=none) -> %0:int64[6]&0 @ f.py:1\n\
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
