//! Cells that depend on the numbers of an input, such as the mask of the places of a cache that are not used yet.
//!
//! ```text
//! causal_inf s[tok, t], slot[tok], position(t)
//!
//! hide = torch.arange(4) > slot[:, None]      if slot is 0: F T T T,  if it is 1: F F T T,  if it is 2: F F F T,  …
//! s.masked_fill(hide, -math.inf)              hides t > slot for each of these numbers, so it is the line of the system
//! ```
//!
//! The cells are computed for every number that the input can have. A mask with `>=` differs for each of them, and one that is only wrong for the
//! last place differs for one.

use moonlet_same::Id;
use crate::cells::{CELLS, Cells, indices};
use crate::cells::number::{elem, is_whole};
use crate::compute::uneven::CELLWISE;
use crate::compute::{Computer, Known, Lost, Step};
use crate::log::Tensor;
use crate::log::views::VIEWS;
use crate::piece::Piece;
use crate::piece::digit::{Digit, merged};

const COMPARES: [&str; 6] = ["lt", "le", "gt", "ge", "eq", "ne"];
const LOGICAL: [&str; 6] = ["logical_and", "logical_or", "logical_not", "bitwise_and", "bitwise_or", "bitwise_not"];

/// A tensor of which each cell depends on one number of `at`.
#[derive(Debug, Clone)]
pub(crate) struct Given {
    /// The number for each cell, with copies along the dimensions where it is the same one.
    at: Vec<Piece>,
    from: i64,
    /// All cells as if every number was `from`, then as if it was `from + 1`, and so on.
    each: Vec<Cells>,
    /// Whether a number outside of these gives the same cells as the nearest one of them. Otherwise the input has no such number.
    open: bool,
    /// What to say if this is no value of the system.
    pub(super) why: Lost,
}

impl Given {
    fn last(&self) -> i64 {
        self.from + self.each.len() as i64 - 1
    }

    fn cells(&self, n: i64) -> Option<&Cells> {
        let n = if self.open { n.clamp(self.from, self.last()) } else { n };
        self.each.get(usize::try_from(n - self.from).ok()?)
    }
}

impl Piece {
    /// The same cells for a larger shape, as PyTorch repeats them.
    fn spread(&self, shape: &[usize]) -> Option<Piece> {
        let new = shape.len().checked_sub(self.dims.len())?;
        let dims = shape.iter().enumerate().map(|(k, n)| match k.checked_sub(new).map(|k| &self.dims[k]) {
            Some(d) if !d.is_empty() => d.clone(),
            _ => merged([Digit::copies(*n)]),
        }).collect();
        Some(Piece { dims, ..self.clone() }).filter(|p| p.shape() == shape)
    }
}

impl Computer<'_> {
    /// What `out` is, if only numbers of an input and those that the run makes are in it.
    pub(super) fn given_step(&self, out: &Tensor, why: &Lost) -> Option<Given> {
        let op = self.op().trim_end_matches('_');
        if VIEWS.contains(&self.op()) || matches!(op, "expand" | "slice" | "select") {
            let Some(Step::Given(x)) = (self.step)(self.call.args.first()?.1.tensor()?) else { return None };
            let moved = Computer { get: &|_| Ok(x.at.clone()), step: &|_| None, ..*self }.found(&[out]).ok()?.pop()?.ok()?;
            let at = moved.into_iter().filter(|p| p.shape() == out.shape).map(|mut p| {
                p.fixed.retain(|d, _| !d.is_copy());
                p
            }).collect();
            let each = x.each.iter().map(|c| Computer { step: &|_| Some(Step::Made(c.clone())), ..*self }.made(out)).collect::<Option<_>>()?;
            return Some(Given { at, each, why: why.clone(), ..x }).filter(|g| !g.at.is_empty());
        }
        if let Some(rows) = self.rows_of_a_mask(out, why) {
            return Some(rows);
        }
        let goes_on = LOGICAL.contains(&op) || CELLWISE.contains(&op);
        let begun = || self.call.args.iter().filter_map(|(_, a)| a.tensor()).any(|t| matches!((self.step)(t), Some(Step::Given(_))));
        // `slot + 1` is a step of a mask too
        let starts = COMPARES.contains(&op) || goes_on && (is_whole(elem(&out.dtype)) || begun());
        let made = starts.then(|| self.for_each_number(&|c| c.made(out))).flatten()?;
        Some(Given { why: why.clone(), ..made })
    }

    /// `table[slot]`, where the run made the table.
    fn rows_of_a_mask(&self, out: &Tensor, why: &Lost) -> Option<Given> {
        let (table, dim, ids) = match self.op() {
            "embedding" => ("weight", 0, self.call.arg("indices")),
            "index_select" => ("self", self.call.arg("dim").whole()?, self.call.arg("index")),
            "index" => self.only_index().map(|(k, at)| ("self", k as i64, at))?,
            _ => return None,
        };
        let (table, ids) = (self.cells_of(table)?, ids.tensor()?);
        let (dim, n) = (dim.rem_euclid(table.shape.len().max(1) as i64) as usize, ids.shape.len());
        let at = self.numbers_of(ids)?;
        // `table[-1]` is the last row, and a row of a table in the system is never counted from the end
        let rows = *table.shape.get(dim)?;
        let rows = if self.op() == "index" { self.rows_that(&at)?.min(rows) } else { self.rows_that(&at).unwrap_or(rows).min(rows) };
        if rows * out.shape.iter().product::<usize>() > CELLS {
            return None;
        }
        let row = |k: usize| Cells::new(&out.shape, |mut i| {
            i.splice(dim..dim + n, [k]);
            table.at(&i)
        });
        let around = |p: &Piece| {
            let mut dims: Vec<_> = out.shape.iter().map(|n| merged([Digit::copies(*n)])).collect();
            dims.splice(dim..dim + n, p.dims.iter().cloned());
            Piece { dims, ..p.clone() }
        };
        Some(Given { at: at.iter().map(around).collect(), from: 0, each: (0..rows).map(row).collect::<Option<_>>()?, open: false, why: why.clone() })
    }

    /// The input that this tensor is, if its numbers are whole.
    fn numbers_of(&self, t: &Tensor) -> Option<Vec<Piece>> {
        let all = self.known(t).ok().filter(|_| is_whole(elem(&t.dtype)))?;
        Some(all.into_iter().filter(|p| p.sums.is_empty()).collect::<Vec<_>>()).filter(|all| !all.is_empty())
    }

    /// How many numbers one of these can have, because it says the row of a table somewhere in the system.
    fn rows_that(&self, at: &[Piece]) -> Option<usize> {
        let rows = self.program.whole.all().iter().filter(|e| matches!(e.op.as_str(), "lookup" | "update") && at.iter().any(|p| p.of == e.reads[1]));
        rows.filter_map(|e| self.program.axes(e.reads[0]).into_iter().find(|a| *a.0 == e.attrs[0]).map(|a| a.1)).min()
    }

    /// An operand, for each number that the input in it can have.
    fn given(&self, t: &Tensor) -> Option<Given> {
        match (self.step)(t) {
            Some(Step::Given(g)) => return Some(g),
            None if self.cells(t).is_none() => {}
            _ => return None,
        }
        let at = self.numbers_of(t)?;
        let every = |n: i64| Cells::new(&t.shape, |_| (n as f64, 0.0));
        let why = self.lost(false, "numbers of an input");
        if let Some(rows) = self.rows_that(&at) {
            return Some(Given { each: (0..rows as i64).map(every).collect::<Option<_>>()?, at, from: 0, open: false, why });
        }
        // where nothing says how large the numbers are, those before and after all others of a comparison stand for the rest
        let op = self.op().trim_end_matches('_');
        let others = COMPARES.contains(&op).then(|| ["self", "other"].into_iter().filter_map(|a| self.call.arg(a).tensor()).find(|o| o.id != t.id))??;
        let others = self.cells(others)?;
        let whole = others.cells.iter().all(|c| c.1 == 0.0 && c.0.fract() == 0.0 && c.0.abs() < CELLS as f64);
        let ends = |f: fn(f64, f64) -> f64| others.cells.iter().map(|c| c.0).reduce(f).map(|n| n as i64);
        let (first, last) = (ends(f64::min)? - 1, ends(f64::max)? + 1);
        whole.then(|| Some(Given { each: (first..=last).map(every).collect::<Option<_>>()?, at, from: first, open: true, why }))?
    }

    /// `f` computes each cell from the same cell of the operands.
    fn for_each_number(&self, f: &dyn Fn(&Computer) -> Option<Cells>) -> Option<Given> {
        let all: Vec<(usize, &Tensor, Given)> = self.call.args.iter().filter_map(|(_, a)| a.tensor()).filter_map(|t| Some((t.id, &**t, self.given(t)?))).collect();
        let (_, _, first) = all.first()?;
        let closed: Vec<&Given> = all.iter().map(|g| &g.2).filter(|g| !g.open).collect();
        let (from, last) = if closed.is_empty() {
            all.iter().fold((first.from, first.last()), |(a, b), g| (a.min(g.2.from), b.max(g.2.last())))
        } else {
            (closed.iter().map(|g| g.from).max()?, closed.iter().map(|g| g.last()).min()?)
        };
        let (mut each, mut cells) = (vec![], 0);
        for n in from..=last {
            let step = |t: &Tensor| match all.iter().find(|g| g.0 == t.id) {
                Some(g) => g.2.cells(n).map(|c| Step::Made(c.clone())),
                None => (self.step)(t),
            };
            let made = f(&Computer { step: &step, ..*self })?;
            cells += made.cells.len();
            if cells > CELLS {
                return None;
            }
            each.push(made);
        }
        let shape = each.first()?.shape.clone();
        let mut ways = all.iter().map(|(_, _, g)| g.at.iter().filter_map(|p| p.spread(&shape)).collect::<Vec<_>>());
        let mut at = ways.next()?;
        // two inputs in one mask are not followed
        ways.for_each(|more| at.retain(|p| more.contains(p)));
        (!at.is_empty()).then_some(Given { at, from, each, open: closed.is_empty(), why: first.why.clone() })
    }

    /// `x + mask`, `x.masked_fill(hidden, -inf)` and `torch.where(seen, x, -inf)`, if the system has it as `causal_inf` of the same numbers.
    pub(super) fn hidden_by_an_input(&self, out: &Tensor) -> Option<Vec<Piece>> {
        let mask = self.for_each_number(&|c| Some(c.masking()?.1))?;
        let x = self.call.args.iter().filter_map(|a| a.1.tensor()).filter(|t| t.dtype == out.dtype && t.shape == out.shape).find_map(|t| self.known(t).ok())?;
        Some(self.masked_by(&x, &mask, elem(&out.dtype))).filter(|found| !found.is_empty())
    }

    /// The scores behind the mask of an attention in one call.
    pub(super) fn scores_by_an_input(&self, scores: &[Piece], elem: &str) -> Known {
        let mask = self.for_each_number(&|c| c.attention_mask("attn_mask")).ok_or_else(|| self.unknown(" with this mask"))?;
        Ok(self.masked_by(scores, &mask, elem))
    }

    fn masked_by(&self, all: &[Piece], mask: &Given, elem: &str) -> Vec<Piece> {
        let lines: Vec<Id> = self.program.whole.all().iter().enumerate().filter(|(_, e)| e.op == "causal_inf" && e.elem == elem).map(|l| l.0).collect();
        let hidden = |p: &Piece| lines.iter().filter(|id| p.sums.is_empty() && self.hides_after(**id, p, mask)).map(|id| Piece { of: *id, ..p.clone() }).collect::<Vec<_>>();
        all.iter().flat_map(hidden).collect()
    }

    /// Whether the mask hides from `x` what this line does: `t > pos`.
    fn hides_after(&self, line: Id, x: &Piece, mask: &Given) -> bool {
        let [of, pos, t] = self.program.whole.all()[line].reads[..] else { return false };
        let shape = x.shape();
        let Some(new) = shape.len().checked_sub(mask.each[0].shape.len()).filter(|_| of == x.of) else { return false };
        let axes = self.program.axes(pos);
        let is = |d: &Digit| axes.iter().any(|(a, _)| *a == d.axis);
        // each cell of x is compared with the number of its own token
        let same = |p: &Piece| {
            let own = |k: usize| k.checked_sub(new).map_or(&[][..], |k| &p.dims[k]);
            let dims = x.dims.iter().enumerate().all(|(k, d)| if d.iter().any(is) { own(k) == &d[..] } else { own(k).iter().all(Digit::is_copy) });
            p.of == pos && dims && p.fixed.iter().eq(x.fixed.iter().filter(|(d, _)| is(d)))
        };
        if !mask.at.iter().any(same) {
            return false;
        }
        let Some(t) = self.program.tables.cells_along(t, x) else { return false };
        let few: Vec<usize> = (0..shape.len()).map(|k| if t.shape[k] > 1 || k >= new && mask.each[0].shape[k - new] > 1 { shape[k] } else { 1 }).collect();
        let ends = |f: fn(f64, f64) -> f64| t.cells.iter().map(|c| c.0).reduce(f).map_or(0, |n| n as i64);
        let (from, last) = if mask.open { (mask.from.min(ends(f64::min) - 1), mask.last().max(ends(f64::max))) } else { (mask.from, mask.last()) };
        (from..=last).all(|n| mask.cells(n).is_some_and(|c| indices(&few).all(|i| (c.at(&i).0 != 0.0) == (t.at(&i).0 > n as f64))))
    }
}

#[cfg(test)]
mod tests {
    use test_case::test_case;
    use crate::compute::tests::said;

    fn lines(run: &str) -> String {
        run.lines().filter(|l| !l.trim().is_empty()).map(|l| format!("aten::{} @ f.py:1\n", l.trim())).collect()
    }

    /// The scores `s` of 2 tokens for 5 places behind a mask of `slot`, and a softmax. `cache`: the system also writes a cache of 5 places at `slot`.
    /// `run` makes %9, the hidden scores.
    fn masked(cache: bool, run: &str) -> String {
        let (load, write, result) = if cache { ("  chip:ld3: load c ← ext → c : {ctx:5} f32 ^\n  chip:ld4: load k ← ext → k : {tok:2} f32 ^\n",
            "  chip:e4: update c[ctx], slot[tok], k[tok] axis=ctx → z : {ctx:5} f32 ^  after(chip:ld2, chip:ld3, chip:ld4)\n", ", z") } else { Default::default() };
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load s ← ext → s : {{tok:2, t:5}} f32 ^
  chip:ld2: load slot ← ext → slot : {{tok:2}} i32 ^\n{load}  chip:e1: position axis=t → q : {{t:5}} i32 ^
  chip:e2: causal_inf s[tok, t], slot[tok], q[t] → m : {{tok:2, t:5}} f32 ^  after(chip:ld1, chip:ld2, chip:e1)
  chip:e3: softmax m[tok, t] over=t → y : {{tok:2, t:5}} f32 ^  after(chip:e2)\n{write}  return y{result}\n");
        let lines = lines(run);
        let (inputs, write, result) = if cache { ("input c %20:float32[5]&20\ninput k %21:float32[2]&21\n", "aten::index_copy(self=%20, dim=0, index=%1, source=%21) -> %22:float32[5]&22 @ f.py:1\n", "result %22 @ f.py:2\n") } else { Default::default() };
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput s %0:float32[2,5]&0\ninput slot %1:int64[2]&1\n{inputs}{write}{lines}aten::softmax(self=%9, dim=-1, dtype=none) -> %10:float32[2,5]&10 @ f.py:1\nresult %10 @ f.py:2\n{result}finished\n");
        said(&system, &[("rank0.rec".into(), log)]).split(':').next().unwrap().to_string()
    }

    const PLACES: &str = "arange(end=5, dtype=none) -> %2:int64[5]&2\nunsqueeze(self=%1, dim=1) -> %3:int64[2,1]&1\n";
    const HIDE: &str = "\nmasked_fill(self=%0, mask=%8, value=-inf) -> %9:float32[2,5]&9";

    #[test_case("gt(self=%2, other=%3) -> %8:bool[2,5]&8" => "matches"; "later places")]
    #[test_case("lt(self=%3, other=%2) -> %8:bool[2,5]&8" => "matches"; "the other way round")]
    #[test_case("le(self=%2, other=%3) -> %7:bool[2,5]&7\nbitwise_not(self=%7) -> %8:bool[2,5]&8" => "matches"; "not the seen ones")]
    #[test_case("ge(self=%2, other=%3) -> %8:bool[2,5]&8" => "different"; "its own place too")]
    #[test_case("lt(self=%2, other=%3) -> %8:bool[2,5]&8" => "different"; "earlier places")]
    #[test_case("le(self=%2, other=%3) -> %8:bool[2,5]&8" => "different"; "the seen places")]
    #[test_case("add(self=%3, other=1, alpha=1) -> %4:int64[2,1]&4\ngt(self=%2, other=%4) -> %8:bool[2,5]&8" => "different"; "one place late")]
    #[test_case("flip(self=%3, dims=[0]) -> %4:int64[2,1]&4\ngt(self=%2, other=%4) -> %8:bool[2,5]&8" => "different"; "the mask of the other token")]
    #[test_case("slice(self=%3, dim=0, start=0, end=1, step=1) -> %4:int64[1,1]&1\ngt(self=%2, other=%4) -> %7:bool[1,5]&7\nexpand(self=%7, size=[2, 5], implicit=false) -> %8:bool[2,5]&7" => "different"; "the mask of the first token for both")]
    #[test_case("gt(self=%2, other=%3) -> %6:bool[2,5]&6\nne(self=%2, other=4) -> %7:bool[5]&7\nbitwise_and(self=%6, other=%7) -> %8:bool[2,5]&8" => "different"; "only the last place is wrong")]
    #[test_case("sub(self=%2, other=1, alpha=1) -> %4:int64[5]&4\nge(self=%4, other=%3) -> %8:bool[2,5]&8" => "matches"; "one less than the place")]
    #[test_case("gt(self=%2, other=%3) -> %4:bool[2,5]&4\nadd(self=%2, other=1, alpha=1) -> %5:int64[5]&5\ngt(self=%5, other=%3) -> %6:bool[2,5]&6\nbitwise_and(self=%4, other=%6) -> %8:bool[2,5]&8" => "matches"; "two comparisons with other numbers")]
    #[test_case("gt(self=%2, other=%3) -> %4:bool[2,5]&4\nunsqueeze(self=%4, dim=0) -> %5:bool[1,2,5]&4\nexpand(self=%5, size=[3, 2, 5], implicit=false) -> %6:bool[3,2,5]&4\nselect(self=%6, dim=0, index=1) -> %8:bool[2,5]&4" => "matches"; "one of several copies")]
    #[test_case("mul(self=%2, other=1000000000) -> %4:int64[5]&4\ngt(self=%4, other=%3) -> %8:bool[2,5]&8" => "unclear"; "numbers too far apart to try all")]
    fn a_mask_of_slot(run: &str) -> String {
        let both = [false, true].map(|cache| masked(cache, &format!("{PLACES}{run}{HIDE}")));
        assert_eq!(both[0], both[1]);
        both[0].clone()
    }

    /// Only a comparison says which numbers are enough to try, if nothing says how many rows there are.
    #[test_case(true => "matches"; "as many as the cache has rows")]
    #[test_case(false => "looks equal"; "any number")]
    fn from_the_next_place_on(cache: bool) -> String {
        masked(cache, &format!("{PLACES}add(self=%3, other=1, alpha=1) -> %4:int64[2,1]&4\nge(self=%2, other=%4) -> %8:bool[2,5]&8{HIDE}"))
    }

    const TABLE: &str = "ones(size=[5, 5], dtype=?dtype) -> %4:bool[5,5]&4\n";

    /// A table has no row for a number that is too large, so its rows say something only if a line of the system says how many rows there are.
    #[test_case(true, "triu(self=%4, diagonal=1) -> %5:bool[5,5]&5\nindex(self=%5, indices=[%1]) -> %8:bool[2,5]&8" => "matches"; "brackets")]
    #[test_case(true, "triu(self=%4, diagonal=1) -> %5:bool[5,5]&5\nindex_select(self=%5, dim=0, index=%1) -> %8:bool[2,5]&8" => "matches"; "index_select")]
    #[test_case(true, "tril(self=%4, diagonal=-1) -> %5:bool[5,5]&5\nindex_select(self=%5, dim=1, index=%1) -> %6:bool[5,2]&6\ntranspose(self=%6, dim0=0, dim1=1) -> %8:bool[2,5]&6" => "matches"; "columns")]
    #[test_case(true, "triu(self=%4, diagonal=0) -> %5:bool[5,5]&5\nindex(self=%5, indices=[%1]) -> %8:bool[2,5]&8" => "different"; "from the diagonal on")]
    #[test_case(true, "tril(self=%4, diagonal=-1) -> %5:bool[5,5]&5\nindex(self=%5, indices=[%1]) -> %8:bool[2,5]&8" => "different"; "the wrong side")]
    #[test_case(true, "triu(self=%4, diagonal=1) -> %5:bool[5,5]&5\nflip(self=%1, dims=[0]) -> %6:int64[2]&6\nindex(self=%5, indices=[%6]) -> %8:bool[2,5]&8" => "different"; "the row of the other token")]
    #[test_case(true, "triu(self=%4, diagonal=1) -> %5:bool[5,5]&5\ntril(self=%4, diagonal=-4) -> %6:bool[5,5]&6\nbitwise_or(self=%5, other=%6) -> %7:bool[5,5]&7\nindex(self=%7, indices=[%1]) -> %8:bool[2,5]&8" => "different"; "only the last row is wrong")]
    #[test_case(true, "triu(self=%4, diagonal=1) -> %5:bool[5,5]&5\ntril(self=%4, diagonal=3) -> %6:bool[5,5]&6\nbitwise_and(self=%5, other=%6) -> %7:bool[5,5]&7\nindex(self=%7, indices=[%1]) -> %8:bool[2,5]&8" => "different"; "only the first row is wrong")]
    #[test_case(false, "triu(self=%4, diagonal=1) -> %5:bool[5,5]&5\nindex(self=%5, indices=[%1]) -> %8:bool[2,5]&8" => "looks equal"; "nothing says that it is a row")]
    fn a_row_of_a_table(cache: bool, run: &str) -> String {
        masked(cache, &format!("{TABLE}{run}{HIDE}"))
    }

    #[test_case("masked_fill(self=%0, mask=%8, value=-1e9) -> %9:float32[2,5]&9"; "a large number")]
    #[test_case("masked_fill(self=%0, mask=%8, value=0.0) -> %9:float32[2,5]&9"; "zero")]
    fn another_number_never_matches(fill: &str) {
        let run = format!("{PLACES}gt(self=%2, other=%3) -> %8:bool[2,5]&8\n{fill}");
        for cache in [false, true] {
            assert!(!masked(cache, &run).starts_with("matches"));
        }
    }

    /// Right for every number but 4, the last place, which the comparison itself does not try.
    #[test]
    fn numbers_after_those_of_a_comparison() {
        let run = format!("{PLACES}add(self=%2, other=-1, alpha=1) -> %4:int64[5]&4\nclamp(self=%4, min=none, max=2) -> %5:int64[5]&5\nge(self=%5, other=%3) -> %6:bool[2,5]&6
            eq(self=%2, other=4) -> %7:bool[5]&7\nbitwise_or(self=%6, other=%7) -> %8:bool[2,5]&8{HIDE}");
        assert_eq!(masked(true, &run), "different");
        assert!(!masked(false, &run).starts_with("matches"));
    }

    /// The system hides cells of `s` by `slot`. There are scores `r` and numbers `other` of the same shape.
    #[test_case("gt(self=%2, other=%3) -> %8:bool[2,5]&8\nmasked_fill(self=%0, mask=%8, value=-inf) -> %9:float32[2,5]&9" => "matches"; "right")]
    #[test_case("gt(self=%2, other=%4) -> %8:bool[2,5]&8\nmasked_fill(self=%0, mask=%8, value=-inf) -> %9:float32[2,5]&9" => "different"; "by the other numbers")]
    #[test_case("gt(self=%2, other=%3) -> %8:bool[2,5]&8\nmasked_fill(self=%20, mask=%8, value=-inf) -> %9:float32[2,5]&9" => "different"; "the other scores")]
    #[test_case("gt(self=%2, other=%3) -> %5:bool[2,5]&5\ngt(self=%2, other=%4) -> %6:bool[2,5]&6\nbitwise_and(self=%5, other=%6) -> %8:bool[2,5]&8\nmasked_fill(self=%0, mask=%8, value=-inf) -> %9:float32[2,5]&9" => "different"; "by both")]
    fn another_input(run: &str) -> String {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load s ← ext → s : {tok:2, t:5} f32 ^\n  chip:ld2: load slot ← ext → slot : {tok:2} i32 ^
  chip:ld3: load r ← ext → r : {tok:2, t:5} f32 ^\n  chip:ld4: load other ← ext → other : {tok:2} i32 ^\n  chip:e1: position axis=t → q : {t:5} i32 ^
  chip:e2: causal_inf s[tok, t], slot[tok], q[t] → m : {tok:2, t:5} f32 ^  after(chip:ld1, chip:ld2, chip:e1)
  chip:e3: softmax m[tok, t] over=t → y : {tok:2, t:5} f32 ^  after(chip:e2)\n  return y, r, other\n";
        let run = lines(&format!("{PLACES}unsqueeze(self=%21, dim=1) -> %4:int64[2,1]&21\n{run}\nsoftmax(self=%9, dim=-1, dtype=none) -> %10:float32[2,5]&10"));
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput s %0:float32[2,5]&0\ninput slot %1:int64[2]&1\ninput r %20:float32[2,5]&20\ninput other %21:int64[2]&21\n{run}result %10 @ f.py:2\nresult %20 @ f.py:2\nresult %21 @ f.py:2\nfinished\n");
        said(system, &[("rank0.rec".into(), log)]).split(':').next().unwrap().to_string()
    }

    /// Each of two ranks has 4 of 8 tokens. `of`: whose numbers it uses, which the ranks give each other.
    #[test_case([0, 1], "slice(self=%4, dim=0, start=0, end=4, step=1) -> %5:int64[4]&4" => "matches"; "its own tokens")]
    #[test_case([1, 0], "slice(self=%4, dim=0, start=0, end=4, step=1) -> %5:int64[4]&4" => "different"; "the tokens of the other rank")]
    #[test_case([0, 1], "view(self=%1, size=[2, 2]) -> %6:int64[2,2]&1\ntranspose(self=%6, dim0=0, dim1=1) -> %7:int64[2,2]&1\nclone(self=%7, memory_format=none) -> %12:int64[2,2]&12\nview(self=%12, size=[4]) -> %5:int64[4]&12" => "different"; "its tokens in another order")]
    fn tokens(of: [usize; 2], own: &str) -> String {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load s ← ext → s : {tok:8/chip, t:5} f32\n  chip:ld2: load slot ← ext → slot : {tok:8/chip} i32
  nvswitch:ag1: all_gather slot group=chip axis=tok order=[0 1] → all : {tok:8} i32 ^  after(chip:ld2)\n  chip:e1: position axis=t → q : {t:5} i32 ^\n  chip:e2: causal_inf s[tok/chip, t], slot[tok/chip], q[t] → m : {tok:8/chip, t:5} f32  after(chip:ld1, chip:ld2, chip:e1)
  chip:e3: softmax m[tok/chip, t] over=t → y : {tok:8/chip, t:5} f32  after(chip:e2)\n  return y, all\n";
        let logs = [0, 1].map(|r| {
            let own = own.replace("start=0, end=4", &format!("start={}, end={}", 4 * of[r], 4 * of[r] + 4));
            let run = lines(&format!("{own}\narange(end=5, dtype=none) -> %2:int64[5]&2\nunsqueeze(self=%5, dim=1) -> %3:int64[4,1]&{}\ngt(self=%2, other=%3) -> %8:bool[4,5]&8
                masked_fill(self=%0, mask=%8, value=-inf) -> %9:float32[4,5]&9\nsoftmax(self=%9, dim=-1, dtype=none) -> %10:float32[4,5]&10", if own.starts_with("slice") { 4 } else { 12 }));
            (format!("rank{r}.rec"), format!("moonlet recording 1\ntorch 2.16.0\nrank {r} of 2\ninput s %0:float32[4,5]&0 at [{},0]\ninput slot %1:int64[4]&1 at [{}]
begin 0 c10d::_allgather_base_(output_tensor=%4:int64[8]&4, input_tensor=%1) group 0 [0,1] @ f.py:1\nwaited 0\n{run}result %10 @ f.py:2\nresult %4 @ f.py:2\nfinished\n", 4 * r, 4 * r))
        });
        said(system, &logs).split(':').next().unwrap().to_string()
    }
}
