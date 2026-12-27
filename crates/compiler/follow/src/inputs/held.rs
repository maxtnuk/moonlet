//! Which piece of an input a rank has, if the size does not divide.
//!
//! ```text
//! chip:ld1: load kc ← ext → kc : {ctx:5▹6/chip, h:3} f32
//! ```
//!
//! A program that keeps a cache from one step to the next has only the 3 rows of its own, of which the last one of the second rank is 0, or not
//! there. A tensor of 3 × 3 cells is taken for this piece here, and on the second rank also one of 2 × 3. Another program loads all 5 rows and takes
//! its own later, as a system does that has a `load` of 5 rows and a `pad` after it.

use moonlet::Type;
use moonlet_same::Id;
use crate::Error;
use crate::compute::Lost;
use crate::compute::uneven::{Span, Uneven};
use crate::inputs::fit::{self, Misfit, Order, Said};
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::system::Program;
use std::ops::Range;

pub(crate) struct Held {
    pub(crate) ty: Type,
    pub(crate) order: Order,
    /// Where the system lets this piece begin.
    pub(crate) start: Vec<usize>,
    /// Its cells along each axis of the type, with the padding if the run has it.
    pub(crate) sizes: Vec<usize>,
}

/// A piece that is larger or smaller than the one of the system. See [`Program::other_share`].
pub(crate) struct Share {
    pub(crate) piece: Piece,
    pub(crate) order: Order,
    /// Along each axis of the type.
    pub(crate) block: Vec<Range<usize>>,
}

impl Program {
    /// The whole type of an input, or the one with padding if only that fits. What does not fit is said of the whole one.
    pub(crate) fn held(&self, said: Said, id: Id, ty: &Type, device: usize) -> Result<Result<Held, Misfit>, Error> {
        let of = |ty: &Type, sizes: Vec<usize>| -> Result<Result<Held, Misfit>, Error> {
            let all: Vec<usize> = ty.axes.iter().map(|a| a.size.actual().expect("all sizes were looked at")).collect();
            // a rank of which all rows are padding begins after the last one
            let starts: Vec<usize> = self.start(ty, device)?.into_iter().zip(all.iter().zip(&sizes)).map(|(s, (all, n))| if *n == 0 { s.min(*all) } else { s }).collect();
            let order = said.order(ty, &sizes);
            Ok(order.map(|order| Held { ty: ty.clone(), start: fit::start(&order, &starts, &all), order, sizes }))
        };
        let first = of(ty, self.machine.local_shape(ty)?)?;
        let here = |h: &Held| said.start.is_none_or(|s| *s == h.start);
        if first.as_ref().is_ok_and(here) {
            return Ok(first);
        }
        for padded in self.padded.get(&id).into_iter().flatten().filter(|ty| self.holds(ty, device)) {
            let (all, kept) = (self.machine.local_shape(padded)?, self.kept(padded, device)?);
            // the padding is no part of a tensor whose whole shape the log has
            let with_padding = (said.whole.is_none() && all != kept).then_some(all);
            for sizes in with_padding.into_iter().chain([kept]) {
                match of(padded, sizes)? {
                    Ok(held) if here(&held) => return Ok(Ok(held)),
                    // the tensor fits the type with padding, and the log has to say which axis is which
                    Err(open @ Misfit::Open { .. }) if first.is_err() => return Ok(Err(open)),
                    _ => {}
                }
            }
        }
        Ok(first)
    }

    /// All of an input that the system divides, if the tensor has these cells: a program can load a whole weight and take its own piece later.
    pub(crate) fn whole_input(&self, said: Said, id: Id, ty: &Type) -> Result<Option<Result<Piece, Misfit>>, Error> {
        let dim = |axes: &Vec<usize>| axes.iter().flat_map(|k| Digit::all(ty.axes[*k].name.as_str(), ty.axes[*k].size.actual().expect("all sizes were looked at"))).collect();
        Ok(self.whole_order(said, ty)?.map(|order| Ok(Piece { of: id, dims: order?.iter().map(dim).collect(), fixed: Default::default(), sums: vec![] })))
    }

    /// A piece that is larger or smaller than the one of the system, because the program computes with the input before an `all_gather` and the system
    /// after it, or the other way round: one axis is whole in only one of the two, or the program has everything.
    pub(crate) fn other_share(&self, said: Said, id: Id, ty: &Type, device: usize) -> Result<Option<Share>, Error> {
        let all: Option<Vec<usize>> = ty.axes.iter().map(|a| a.size.actual()).collect();
        let Some(all) = all.filter(|_| !ty.is_padded()) else { return Ok(None) };
        let own: Vec<(usize, usize)> = self.start(ty, device)?.into_iter().zip(self.machine.local_shape(ty)?).collect();
        let mut each = vec![];
        for (k, a) in ty.axes.iter().enumerate() {
            let with = |block| own.iter().enumerate().map(|(j, x)| if j == k { block } else { *x }).collect::<Vec<_>>();
            if own[k].1 < all[k] {
                each.push(with((0, all[k])));
            } else {
                let digits = self.own[device].iter().filter(|(d, _)| d.axis == a.name.as_str() && d.count > 1 && d.inner * d.count == all[k]);
                each.extend(digits.map(|(d, n)| with((n * d.inner, d.inner))));
            }
        }
        each.push(all.iter().map(|n| (0, *n)).collect());
        for blocks in each.into_iter().filter(|b| *b != own) {
            let (starts, sizes): (Vec<usize>, Vec<usize>) = blocks.iter().copied().unzip();
            let Ok(order) = said.order(ty, &sizes) else { continue };
            if said.start.is_some_and(|s| *s != fit::start(&order, &starts, &all)) {
                continue;
            }
            let digit = |k: usize| Digit::new(ty.axes[k].name.as_str(), 1, sizes[k]);
            let dims = order.iter().map(|axes| axes.iter().filter(|k| sizes[**k] > 1).map(|k| digit(*k)).collect()).collect();
            let fixed = (0..all.len()).filter(|k| sizes[*k] < all[*k]).map(|k| (Digit::new(ty.axes[k].name.as_str(), sizes[k], all[k] / sizes[k]), starts[k] / sizes[k])).collect();
            let block = blocks.iter().map(|(start, n)| *start..start + n).collect();
            return Ok(Some(Share { piece: Piece { of: id, dims, fixed, sums: vec![] }, order, block }));
        }
        Ok(None)
    }

    pub(crate) fn whole_order(&self, said: Said, ty: &Type) -> Result<Option<Result<Order, Misfit>>, Error> {
        let all: Option<Vec<usize>> = ty.axes.iter().map(|a| a.size.actual()).collect();
        let Some(all) = all.filter(|_| !ty.is_padded() && said.whole.is_none() && said.start.is_none_or(|s| s.iter().all(|k| *k == 0))) else { return Ok(None) };
        if all == self.machine.local_shape(ty)? {
            return Ok(None);
        }
        Ok(match said.order(ty, &all) {
            Ok(order) => Some(Ok(order)),
            Err(open @ Misfit::Open { .. }) => Some(Err(open)),
            Err(_) => None,
        })
    }
}

impl Held {
    /// The rows of the whole input, with zeros after the last one if the run has the padding. `None` without padding, and an error if the padding is not known in this order.
    pub(crate) fn rows(&self, program: &Program, piece: &Piece, name: &str) -> Option<Result<Uneven, Lost>> {
        let padded: Vec<usize> = (0..self.ty.axes.len()).filter(|k| self.ty.axes[*k].size.is_padded()).collect();
        let [axis] = padded[..] else {
            return (!padded.is_empty()).then(|| Err(Lost::new(false, format!("the input `{name}` with padding along two axes"), "")));
        };
        let Some(dim) = self.order.iter().position(|axes| axes[..] == [axis]) else {
            return Some(Err(Lost::new(false, format!("the input `{name}` with padding along an axis that is no dimension of its own"), "")));
        };
        let (a, mut whole) = (&self.ty.axes[axis], piece.clone());
        let size = a.size.actual().expect("all sizes were looked at");
        whole.fixed.retain(|d, _| d.axis != a.name.as_str());
        whole.dims[dim] = Digit::all(a.name.as_str(), size);
        let how = if self.start[dim] + self.sizes[axis] > size { "with padding" } else { "in pieces of several sizes" };
        let why = Lost::new(false, format!("the input `{name}` {how}"), "");
        Some(Ok(Uneven { whole: Ok(program.alike(vec![whole])), dim, span: Span::new(self.start[dim], self.sizes[axis], size, true), why }))
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, inputs, Answer};
    use crate::message::tests::in_a_line;
    use moonlet::System;
    use test_case::test_case;

    fn system(load: &str, lines: &[&str]) -> System {
        let lines: String = lines.iter().enumerate().map(|(k, l)| format!("  chip:e{k}: {l} f32{}  after(chip:ld1{})\n", if l.ends_with("/chip, h:4}") || l.ends_with("/chip, h:3}") { "" } else { " ^" }, if k > 0 { format!(", chip:e{}", k - 1) } else { String::new() })).collect();
        System::parse("f", &format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {load} f32 ^
{lines}  return y
"#)).unwrap()
    }

    /// `input`: what the log says of `x`, with the first row of the rank for START. `run`: what makes %9 of it.
    fn said(system: &System, input: &str, run: &str) -> String {
        let log = |r: usize| (String::new(), format!(r#"moonlet recording 1
rank {r} of 2
input x {}
aten::{run} @ f.py:1
result %9 @ f.py:2
finished
"#, input.replace("START", &(3 * r).to_string())));
        answer(system, &[0, 1].map(log))
    }

    fn answer(system: &System, logs: &[(String, String)]) -> String {
        match follow(system, logs, &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::LooksEqual(_) => "looks equal".into(),
            Answer::Different(found) => format!("different: {}", in_a_line(&found[0].text, &found[0].shapes)),
            Answer::Unclear(found) => format!("unclear: {}", in_a_line(&found[0].text, &found[0].shapes)),
        }
    }

    const HALF: &str = "mul(self=%0, other=0.5) -> %9:float32[3,4]&9";

    /// 3 of 5 rows, of which the last one of the second rank is padding.
    #[test_case("%0:float32[3,4]&0", HALF => "matches"; "own rows")]
    #[test_case("%0:float32[4,3]&0", "mul(self=%0, other=0.5) -> %1:float32[4,3]&1 @ f.py:1\naten::t(self=%1) -> %9:float32[3,4]&1" => "matches"; "the axes the other way round")]
    #[test_case("%0:float32[3,4]&0 at [START,0]", HALF => "matches"; "where they begin")]
    #[test_case("%0:float32[3,4]&0 at [0,0]", HALF => "different: the input `x` has another shape than in the plan; run 3^ 4; plan 5^ 4"; "both ranks from the first row on")]
    #[test_case("%0:float32[2,4]&0", "mul(self=%0, other=0.5) -> %9:float32[2,4]&9" => "different: the input `x` has another shape than in the plan; run 2^ 4; plan 5^ 4"; "too few rows")]
    #[test_case("%0:float32[3,4]&0", "mul(self=%0, other=0.25) -> %9:float32[3,4]&9" => "different: `scale` of `x` `by=0.25`, and `by=0.5` in the plan. The result `y` at f.py:2 comes from this"; "another number")]
    #[test_case("%0:float32[3,4]&0", "add(self=%0, other=0.5, alpha=1) -> %9:float32[3,4]&9" => "different: `x · 1.0 + 0.5`, and `x · 0.5` in the plan. The result `y` at f.py:2 comes from this"; "a number that the padding gets too")]
    fn rows_with_padding(input: &str, run: &str) -> String {
        said(&system("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:4}"]), input, run)
    }

    /// 3 and 2 of 5 rows. ROWS: how many the rank has.
    #[test_case("%0:float32[ROWS,4]&0" => "matches"; "own rows")]
    #[test_case("%0:float32[ROWS,4]&0 at [START,0]" => "matches"; "where they begin")]
    #[test_case("%0:float32[ROWS,4]&0 at [START,0] of [5,4]" => "matches"; "with the whole shape")]
    #[test_case("%0:float32[ROWS,4]&0 at [START,0] of [6,4]" => "different: the input `x` has another shape than in the plan; run 6^ 4; plan 5^ 4"; "of a larger tensor")]
    fn rows_without_padding(input: &str) -> String {
        rows(input, "mul(self=%0, other=0.5) -> %9:float32[ROWS,4]&9", [3, 2])
    }

    /// Rows that are not those of the plan: of the last rank, with the padding or without, or the last row that nobody has.
    #[test_case("%0:float32[ROWS,4]&0 at [0,0]", [3, 2]; "the first rows on both")]
    #[test_case("%0:float32[ROWS,4]&0 at [2,0] of [5,4]", [3, 2]; "rows that begin elsewhere")]
    #[test_case("%0:float32[ROWS,4]&0 at [START,0] of [5,4]", [3, 3]; "padding that the whole tensor does not have")]
    #[test_case("%0:float32[ROWS,4]&0", [2, 2]; "a row that nobody has")]
    #[test_case("%0:float32[ROWS,4]&0", [2, 3]; "the shorter piece first")]
    #[test_case("%0:float32[ROWS,4]&0", [3, 1]; "a row too few at the end")]
    fn other_rows(input: &str, each: [usize; 2]) {
        let said = rows(input, "mul(self=%0, other=0.5) -> %9:float32[ROWS,4]&9", each);
        assert!(said.starts_with("different: the input `x` has another shape than in the plan; "), "{said}");
    }

    fn rows(input: &str, run: &str, each: [usize; 2]) -> String {
        let system = system("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:4}"]);
        let log = |r: usize| (String::new(), format!(r#"moonlet recording 1
rank {r} of 2
input x {input}
aten::{run} @ f.py:1
result %9 @ f.py:2
finished
"#).replace("START", &(3 * r).to_string()).replace("ROWS", &each[r].to_string()));
        answer(&system, &[0, 1].map(log))
    }

    /// Both operands of a product over 5 cells are divided, and the ranks add up. `begins`: where the second rank says that its pieces begin.
    #[test_case([3, 3], true => "matches"; "own cells")]
    #[test_case([3, 2], true => "different: the input `w` has another shape than in the plan; run 2^ 2; plan 5^ 2"; "other cells of one operand")]
    #[test_case([3, 3], false => with |s: String| assert!(s.starts_with("different: "), "{s}"); "not added up")]
    fn a_product_over_the_rows(begins: [usize; 2], reduce: bool) -> String {
        let system = System::parse("f", r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:4, h:5} f32 ^
  chip:ld2: load w ← ext → w : {h:5, c:2} f32 ^
  chip:pd1: pad x axis=h 5→6 → x.s : {t:4, h:5▹6/chip} f32  after(chip:ld1)
  chip:pd2: pad w axis=h 5→6 → w.s : {h:5▹6/chip, c:2} f32  after(chip:ld2)
  chip:m1: matmul x.s[t, h/chip], w.s[h/chip, c] contract=h → y.p : {t:4, c:2} f32 +chip  after(chip:pd1, chip:pd2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:4, c:2} f32 ^  after(chip:m1)
  return y
"#).unwrap();
        let log = |r: usize| {
            let (n, [x, w]) = (3 - r, begins.map(|b| b * r));
            let sum = if reduce { "begin 0 c10d::allreduce_(tensors=[%2]) group 0 [0,1] reduce sum @ f.py:2\nwaited 0\n" } else { "" };
            (String::new(), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[4,{n}]&0 at [0,{x}]
input w %1:float32[{n},2]&1 at [{w},0]
aten::mm(self=%0, mat2=%1) -> %2:float32[4,2]&2 @ f.py:1
{sum}result %2 @ f.py:3
finished
"#))
        };
        answer(&system, &[0, 1].map(log))
    }

    /// Of 5 rows on four ranks, the last one has none, and PyTorch lets its piece begin after the last row.
    #[test_case("" => "matches"; "not said")]
    #[test_case(" at [START,0]" => "matches"; "where they begin")]
    fn a_rank_without_rows(at: &str) -> String {
        let system = System::parse("f", r#"topology
  level chip device
  level node = chip × 4  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:5, h:4} f32 ^
  chip:pd1: pad x axis=t 5→8 → p : {t:5▹8/chip, h:4} f32  after(chip:ld1)
  chip:e1: scale p[t/chip, h] by=0.5 → y : {t:5▹8/chip, h:4} f32  after(chip:pd1)
  return y
"#).unwrap();
        let log = |r: usize| {
            let (from, n) = ([0, 2, 4, 5][r], [2, 2, 1, 0][r]);
            (String::new(), format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[{n},4]&0{}
aten::mul(self=%0, other=0.5) -> %9:float32[{n},4]&9 @ f.py:1
result %9 @ f.py:2
finished
"#, at.replace("START", &from.to_string())))
        };
        answer(&system, &[0, 1, 2, 3].map(log))
    }

    /// Only a `pad` of the input itself lets a rank have a piece with padding. Its axes can be as unclear as those of a `load`.
    #[test_case("{t:5, h:4}", &["scale x[t, h] by=0.5 → a : {t:5, h:4}", "pad a axis=t 5→6 → y : {t:5▹6/chip, h:4}"], "%0:float32[3,4]&0", HALF => "different: the input `x` has another shape than in the plan; run 3^ 4; plan 5^ 4"; "a pad of something else")]
    #[test_case("{t:5, h:3}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:3}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:3}"], "%0:float32[3,3]&0", "mul(self=%0, other=0.5) -> %9:float32[3,3]&9"
        => "unclear: the input `x` has two axes of 3 cells, `t` and `h` (5 and 3 in the whole input), and the recording does not say which is which"; "two axes of 3 cells")]
    #[test_case("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:4}"], "%0:float32[12]&0 axes t·h", "mul(self=%0, other=0.5) -> %9:float32[12]&9"
        => "unclear: the result is not `y`: the input `x` with padding along an axis that is no dimension of its own"; "two axes in one dimension")]
    fn others(load: &str, lines: &[&str], input: &str, run: &str) -> String {
        said(&system(load, lines), input, run)
    }

    /// Every rank has all four rows, and the system gives it two of them.
    #[test_case("%0:float32[4,3]&0", "2 * RANK", "0.5" => "matches"; "its own rows")]
    #[test_case("%0:float32[4,3]&0 at [0,0]", "2 * RANK", "0.5" => "matches"; "its own rows, and the recording says where the whole begins")]
    #[test_case("%0:float32[4,3]&0", "0", "0.5" => "different: the result at f.py:2 is another piece of `y` than in the plan"; "both ranks the first rows")]
    #[test_case("%0:float32[4,3]&0", "2 * RANK", "0.25" => with |s: String| assert!(s.starts_with("different: "), "{s}"); "another number")]
    #[test_case("%0:float32[4,3]&0 at [2,0]", "2 * RANK", "0.5" => "different: the input `x` has another shape than in the plan; run 4^ 3; plan 2^ 3"; "a tensor that begins elsewhere")]
    #[test_case("%0:float32[5,3]&0", "2 * RANK", "0.5" => "different: the input `x` has another shape than in the plan; run 5^ 3; plan 2^ 3"; "neither the whole nor a piece")]
    fn the_whole_input(input: &str, from: &str, by: &str) -> String {
        let system = System::parse("f", r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:4/chip, h:3} f32
  chip:e1: scale x[t/chip, h] by=0.5 → y : {t:4/chip, h:3} f32  after(chip:ld1)
  return y
"#).unwrap();
        let log = |r: usize| {
            let from = if from == "0" { 0 } else { 2 * r };
            (String::new(), format!(r#"moonlet recording 1
rank {r} of 2
input x {input}
aten::slice(self=%0, dim=0, start={from}, end={}, step=1) -> %1:float32[2,3]&0 @ f.py:1
aten::mul(self=%1, other={by}) -> %9:float32[2,3]&9 @ f.py:1
result %9 @ f.py:2
finished
"#, from + 2))
        };
        answer(&system, &[0, 1].map(log))
    }

    /// If the whole has two axes of one size, it is not known which is which, and the shape alone is no mistake.
    #[test]
    fn a_square_whole_input() {
        let system = System::parse("f", r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:4/chip, h:4} f32
  return x
"#).unwrap();
        let logs = [0, 1].map(|r| (String::new(), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[4,4]&0
aten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %1:float32[2,4]&0 @ f.py:1
result %1 @ f.py:2
finished
"#, 2 * r, 2 * r + 2)));
        assert!(matches!(follow(&system, &logs, &moonlet::ops::known()).unwrap(), Answer::Unclear(found) if found[0].text.contains("two axes of 4 cells")));
    }

    /// `max(x, 0)` as `x + max(-x, 0)`, of which only the cells say that it is the same.
    #[test_case("" => "looks equal"; "the same")]
    #[test_case(" at [0,0]" => "different: the input `x` has another shape than in the plan; run 3^ 4; plan 5^ 4"; "rows of the other rank")]
    fn cell_by_cell(at: &str) -> String {
        let system = system("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "clamp_min p[t/chip, h] by=0 → y : {t:5▹6/chip, h:4}"]);
        let run = "neg(self=%0) -> %1:float32[3,4]&1 @ f.py:1\naten::relu(self=%1) -> %2:float32[3,4]&2 @ f.py:1\naten::add(self=%0, other=%2, alpha=1) -> %9:float32[3,4]&9";
        said(&system, &format!("%0:float32[3,4]&0{at}"), run)
    }

    #[test]
    fn the_cells_of_each_rank() {
        let system = system("{t:5, h:4}", &["pad x axis=t 5→6 → y : {t:5▹6/chip, h:4}"]);
        let logs = [0, 1].map(|r| (String::new(), format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[3,4]&0\n")));
        let found = inputs(&system, &logs, &moonlet::ops::known()).unwrap();
        assert_eq!(found.iter().map(|i| (i.block.clone(), i.said)).collect::<Vec<_>>(), [(vec![0..3, 0..4], false), (vec![3..6, 0..4], false)]);
        let logs = [0, 1].map(|r| (String::new(), format!("moonlet recording 1\nrank {r} of 2\ninput x %0:float32[{},4]&0\n", 3 - r)));
        let found = inputs(&system, &logs, &moonlet::ops::known()).unwrap();
        assert_eq!(found.iter().map(|i| i.block.clone()).collect::<Vec<_>>(), [vec![0..3, 0..4], vec![3..5, 0..4]]);
    }
}
