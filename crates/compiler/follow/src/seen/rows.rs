//! Rows of a table that is divided over the ranks, looked up without a plan.
//!
//! ```text
//! no = (ids < 32) | (ids >= 64)          Outside
//! at = ids - 32;  at[no] = 0             Shifted, then Local
//! rows = F.embedding(at, piece)          Looked: wrong for the ids of other ranks
//! rows[no] = 0                           a part of the sum F.embedding(ids, table)
//! ```
//!
//! `compute::rows` knows the same steps, and there the plan has the numbers of the values. If one of the numbers does not fit the rows that the
//! piece has, the last line is nothing but what this rank computed.

use std::ops::Range;
use moonlet_same::Id;
use crate::cells::number::{elem, is_whole};
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{merged_fixed, Digit};
use crate::seen::value::Values;

/// What is known of a value besides how it was computed. Its axes are those of the ids, but for `Looked`.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Fact {
    /// This number in every cell.
    Number(f64),
    Below(Id, i64),
    From(Id, i64),
    Outside(Id, Range<i64>),
    Shifted(Id, i64),
    /// `ids - range.start`, and some row of the piece for the ids that are not in the range.
    Local(Id, Range<i64>),
    /// `kept` is what it becomes once the rows of the ids outside of the range are 0.
    Looked { ids: Piece, range: Range<i64>, kept: Piece },
}

fn same_cells(a: &Piece, b: &Piece) -> bool {
    a.dims == b.dims && a.fixed == b.fixed && a.sums.is_empty() && b.sums.is_empty()
}

impl Values {
    fn number(&self, a: &Arg, read: &dyn Fn(&Tensor) -> Option<Piece>) -> Option<f64> {
        let Some(t) = a.tensor() else { return a.number() };
        if let Fact::Number(n) = self.fact(read(t)?.of)? { Some(*n) } else { None }
    }

    /// The ids that these are, less a number.
    fn shifted(&self, x: &Piece) -> (Id, i64) {
        if let Some(Fact::Shifted(ids, start)) = self.fact(x.of) { (*ids, *start) } else { (x.of, 0) }
    }

    /// Keeps what the result `made` of an operation is for a lookup, if it is a step of one.
    pub(super) fn step_of_rows(&mut self, call: &Call, out: &Tensor, made: &Piece, read: &dyn Fn(&Tensor) -> Option<Piece>) {
        if let Some(fact) = self.rows_step(call, out, read) {
            self.know(made.of, fact);
        }
    }

    fn rows_step(&self, call: &Call, out: &Tensor, read: &dyn Fn(&Tensor) -> Option<Piece>) -> Option<Fact> {
        let op = call.plain().trim_end_matches('_');
        match op {
            "lift_fresh" => return call.arg("value").number().map(Fact::Number),
            "zeros" | "zeros_like" | "new_zeros" | "zero" => return Some(Fact::Number(0.0)),
            _ => {}
        }
        let t = call.arg("self").tensor()?;
        let x = read(t)?;
        if op == "bitwise_or" || op == "logical_or" {
            let y = read(call.arg("other").tensor()?)?;
            let (a, b) = (self.fact(x.of)?, self.fact(y.of)?);
            let ((Fact::Below(ids, lo), Fact::From(more, hi)) | (Fact::From(more, hi), Fact::Below(ids, lo))) = (a, b) else { return None };
            return (ids == more && same_cells(&x, &y)).then_some(Fact::Outside(*ids, *lo..*hi));
        }
        if !is_whole(elem(&t.dtype)) {
            return None;
        }
        let (ids, start) = self.shifted(&x);
        let other = || start.checked_add(call.arg("other").whole()?);
        match op {
            "lt" => Some(Fact::Below(ids, other()?)),
            "ge" => Some(Fact::From(ids, other()?)),
            "sub" if *call.arg("alpha") == Arg::Number(1.0) && out.dtype == t.dtype => Some(Fact::Shifted(ids, other()?)),
            "masked_fill" => {
                let mask = read(call.arg("mask").tensor()?)?;
                let Fact::Outside(of, range) = self.fact(mask.of)? else { return None };
                let row = Arg::Number(self.number(call.arg("value"), read)?).whole()?;
                // the row has to be there
                let fits = *of == ids && same_cells(&x, &mask) && range.start == start && row >= 0 && range.end.checked_sub(start)? > row;
                fits.then(|| Fact::Local(ids, range.clone()))
            }
            _ => None,
        }
    }

    /// `F.embedding(ids, table)`. `None` if it is not known which row of the whole table a number asks for.
    ///
    /// It is a product with a value that has one cell for each id and each row, so that ranks with some of the rows have parts of a sum.
    pub(super) fn looked_up(&mut self, how: &str, ids: &Piece, table: &Piece) -> Option<Piece> {
        let row = table.dims.first()?;
        let own = |d: &Digit| row.iter().any(|r| r.axis == d.axis);
        let which: Vec<(Digit, usize)> = table.fixed.iter().filter(|(d, _)| own(d)).map(|(d, n)| (d.clone(), *n)).collect();
        let all: Vec<Digit> = merged_fixed(row.iter().map(|d| (d.clone(), 0)).chain(which.iter().cloned())).into_keys().collect();
        let [Digit { axis, inner: 1, count }] = &all[..] else { return None };
        if !ids.sums.is_empty() || self.get(table.of).axes.iter().all(|a| a.name != *axis || a.size != *count) {
            return None;
        }
        let mut hot = self.one_hot(ids, *count);
        let to = hot.dims.pop()?.pop()?.axis;
        let named = |d: &Digit| Digit::new(&to, d.inner, d.count);
        hot.dims.push(row.iter().map(named).collect());
        hot.fixed.extend(which.iter().map(|(d, n)| (named(d), *n)));
        let all: String = ('a'..='z').take(hot.dims.len() + table.dims.len() - 1).collect();
        let (n, letters) = (ids.dims.len(), |s: &str, t: &str| s.to_string() + t);
        self.pair("embedding", how, &hot, table, [&all[..=n], &all[n..], &letters(&all[..n], &all[n + 1..])])
    }

    /// The same with the numbers of the rows within the piece, and not in the whole table: the ids, their range, and what the rows become.
    pub(super) fn looked_up_here(&mut self, how: &str, local: &Piece, table: &Piece) -> Option<Fact> {
        let Fact::Local(ids, range) = self.fact(local.of)?.clone() else { return None };
        let ids = Piece { of: ids, ..local.clone() };
        if table.some_rows()? != range {
            return None;
        }
        let kept = self.looked_up(how, &ids, table)?;
        Some(Fact::Looked { ids, range, kept })
    }

    /// `rows` with 0 for the ids of other ranks. The dimensions of the mask are those of the ids, and then `more` with one cell.
    pub(super) fn rows_kept(&self, rows: &Piece, mask: &Piece, more: bool, value: &Arg, read: &dyn Fn(&Tensor) -> Option<Piece>) -> Option<Piece> {
        let Fact::Looked { ids, range, kept } = self.fact(rows.of)? else { return None };
        let Fact::Outside(of, outside) = self.fact(mask.of)? else { return None };
        let n = ids.dims.len();
        let long = mask.dims.len() == if more { rows.dims.len() } else { n };
        if !long || mask.dims[n..].iter().any(|d| !d.is_empty()) || *rows != self.whole(rows.of, &rows.shape()) || self.number(value, read) != Some(0.0) {
            return None;
        }
        let flat = Piece { dims: mask.dims[..n].to_vec(), ..mask.clone() };
        (*of == ids.of && outside == range && same_cells(&flat, ids)).then(|| kept.clone())
    }
}

#[cfg(test)]
mod tests {
    use crate::seen::tests::{both, found, nobody, run};
    use test_case::test_case;

    /// What a `DTensor` does on two ranks with two rows of four each, and the same lookup in the whole table. There are as many ids as columns, so
    /// that a mask fits in two ways.
    const LOOKUP: &str = "input ids %0:int64[3,3]&0 at [0,0]
input other %30:int64[3,3]&30 at [0,0]
input whole %1:float32[4,3]&1 at [0,0]
aten::slice(self=%1, dim=0, start=FROM, end=FROM+2, step=1) -> %2:float32[2,3]&1 @ f.py:1
aten::lt(self=%0, other=FROM) -> %3:bool[3,3]&3 @ f.py:2
aten::ge(self=%0, other=FROM+2) -> %4:bool[3,3]&4 @ f.py:2
aten::__or__(self=%3, other=%4) -> %5:bool[3,3]&5 @ f.py:2
aten::sub(self=%0, other=FROM, alpha=1) -> %6:int64[3,3]&6 @ f.py:3
aten::lift_fresh(self=%7:int64[]&7, value=0) -> %7 @ f.py:3
aten::index_put_(self=!%6, indices=[%5], values=%7, accumulate=false) -> %6 @ f.py:3
aten::embedding(weight=%2, indices=%6, padding_idx=-1, scale_grad_by_freq=false, sparse=false) -> %8:float32[3,3,3]&8 @ f.py:4
aten::lift_fresh(self=%9:float32[]&9, value=0.0) -> %9 @ f.py:5
aten::index_put_(self=!%8, indices=[%5], values=%9, accumulate=false) -> %8 @ f.py:5
";
    const REDUCE: &str = "begin 0 c10d::allreduce_(tensors=[%8], sparse_indices=none, async_op=false, config=none) group 0 [0,1] reduce sum @ f.py:6\nbegan 0 -> [[%8], ?Work]\nwaited 0\n";
    const END: &str = "aten::embedding(weight=%1, indices=%0, padding_idx=-1, scale_grad_by_freq=false, sparse=false) -> %10:float32[3,3,3]&10 @ f.py:8\nresult %8 @ f.py:9\nresult %10 @ f.py:9\nfinished\n";

    /// Whether the result is known to be the lookup in the whole table, once `from` is `to` on both ranks.
    #[test_case("", "" => true; "as it has to be")]
    #[test_case("self=%3, other=%4", "self=%4, other=%3" => true; "the mask the other way round")]
    #[test_case("value=0)", "value=1)" => true; "another row of the piece")]
    #[test_case("value=0)", "value=2)" => false; "a row that is not there")]
    #[test_case("value=0)", "value=-1)" => false; "a row before the first")]
    #[test_case("value=0.0)", "value=1.0)" => false; "ones and not zeros")]
    #[test_case("lt(self=%0, other=FROM)", "lt(self=%0, other=1)" => false; "another start of the mask")]
    #[test_case("ge(self=%0, other=FROM+2)", "ge(self=%0, other=3)" => false; "another end of the mask")]
    #[test_case("sub(self=%0, other=FROM,", "sub(self=%0, other=1," => false; "numbers less another start")]
    #[test_case("alpha=1", "alpha=2" => false; "numbers less twice the start")]
    #[test_case("aten::ge(self=%0", "aten::ge(self=%30" => false; "the end of other ids")]
    #[test_case("aten::sub(self=%0", "aten::sub(self=%30" => false; "the start of other ids")]
    #[test_case("aten::ge(self=%0", "aten::t(self=%0) -> %31:int64[3,3]&0 @ f.py:2\naten::ge(self=%31" => false; "the end of the same ids in another order")]
    #[test_case("aten::ge(self=%0", "aten::add(self=%0, other=1, alpha=1) -> %31:int64[3,3]&31 @ f.py:2\naten::ge(self=%31" => false; "the end of the ids after them")]
    #[test_case("aten::sub(self=%0", "aten::add(self=%0, other=1, alpha=1) -> %31:int64[3,3]&31 @ f.py:3\naten::sub(self=%31" => false; "the start of the ids after them")]
    #[test_case("aten::lift_fresh(self=%9", "aten::ge(self=%0, other=3) -> %31:bool[3,3]&31 @ f.py:5\naten::bitwise_or(self=%3, other=%31) -> %5 @ f.py:5\naten::lift_fresh(self=%9" => false; "another end of the zeros")]
    #[test_case("aten::__or__", "aten::__and__" => false; "ids on both sides")]
    #[test_case("start=FROM, end=FROM+2", "start=OTHER, end=OTHER+2" => false; "the rows of the other rank")]
    #[test_case("aten::index_put_(self=!%8, indices=[%5], values=%9, accumulate=false) -> %8", "aten::masked_fill_(self=!%8, mask=%5, value=0) -> %8" => false; "columns and not rows")]
    #[test_case("aten::index_put_(self=!%8, indices=[%5], values=%9, accumulate=false) -> %8", "aten::unsqueeze(self=%5, dim=-1) -> %11:bool[3,3,1]&5 @ f.py:5\naten::masked_fill_(self=!%8, mask=%11, value=0) -> %8" => true; "zeros in a later version of PyTorch")]
    #[test_case("aten::index_put_(self=!%8, indices=[%5]", "aten::index_put_(self=!%8, indices=[%3]" => false; "zeros at one end only")]
    #[test_case("aten::index_put_(self=!%8", "aten::silu_(self=!%8) -> %8 @ f.py:5\naten::index_put_(self=!%8" => false; "something else before the zeros")]
    fn the_whole_lookup(from: &str, to: &str) -> bool {
        assert!(LOOKUP.contains(from));
        let s = run(both(&(LOOKUP.replace(from, to) + REDUCE + END)), &nobody);
        assert_eq!(found(&s), Vec::<String>::new());
        s.steps.iter().all(|steps| matches!(steps.last_chunk(), Some([a, b]) if a.makes[0].cells.is_ok() && a.makes[0].cells == b.makes[0].cells))
    }

    const ZEROS: &str = "aten::index_put_(self=!%8, indices=[%5], values=%9, accumulate=false) -> %8 @ f.py:5\n";

    #[test_case("", "" => with |f: Vec<String>| assert!(f.len() == 1 && f[0].starts_with("the results are the parts of one sum, and nothing adds them up"), "{f:?}"); "not added up")]
    #[test_case(ZEROS, "" => Vec::<String>::new(); "no zeros, which is not understood")]
    fn without_the_sum(from: &str, to: &str) -> Vec<String> {
        found(&run(both(&(LOOKUP.replace(from, to) + END)), &nobody))
    }

    /// Numbers that are not less the start of the piece ask for other rows on each rank.
    #[test]
    fn a_piece_as_if_it_were_the_whole_table() {
        let s = run(both("input ids %0:int64[3]&0 at [0]\ninput t %1:float32[2,3]&1 at [FROM,0]\naten::embedding(weight=%1, indices=%0) -> %2:float32[3,3]&2 @ f.py:1\nresult %2 @ f.py:2\nfinished\n"), &nobody);
        assert_eq!(found(&s), Vec::<String>::new());
        assert!(s.steps.iter().all(|steps| !steps[2].makes[0].cells.as_ref().unwrap().is_part));
    }

    #[test]
    fn added_up_twice() {
        let again = REDUCE.replace("begin 0", "begin 1").replace("began 0", "began 1").replace("waited 0", "waited 1").replace("f.py:6", "f.py:7");
        let f = found(&run(both(&(LOOKUP.to_string() + REDUCE + &again + END)), &nobody));
        assert!(f.len() == 1 && f[0].starts_with("f.py:7: all_reduce adds 2 copies of the same cells"), "{f:?}");
    }

    #[test]
    fn both_ranks_with_the_first_rows() {
        let f = found(&run(both(&(LOOKUP.replace("FROM+2", "2").replace("FROM", "0") + REDUCE + END)), &nobody));
        assert!(f.len() == 1 && f[0].starts_with("f.py:6: all_reduce adds 2 copies of the same part of a sum"), "{f:?}");
    }

    /// `x[mask] = 0` of the rows that a rank has, and of other ones than the mask is of.
    #[test_case("FROM" => true; "its rows")]
    #[test_case("OTHER" => false; "the rows of the other rank")]
    fn zeros_in_rows(of: &str) -> bool {
        let text = format!("input m %0:bool[4]&0 at [0]\ninput x %1:float32[2,4]&1 at [FROM,0] of [4,4]\naten::slice(self=%0, dim=0, start={of}, end={of}+2, step=1) -> %2:bool[2]&0 @ f.py:1
aten::lift_fresh(self=%3:float32[]&3, value=0.0) -> %3 @ f.py:2\naten::index_put_(self=!%1, indices=[%2], values=%3, accumulate=false) -> %1 @ f.py:2\nfinished\n");
        let s = run(both(&text), &nobody);
        let [a, b] = [0, 1].map(|r| s.steps[r].last().unwrap().makes[0].cells.clone().unwrap());
        a.value == b.value && a.unplaced.is_none() && a.at.is_empty() && a.along != b.along
    }
}
