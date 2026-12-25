//! Which piece of an input a rank has, if the system loads all of it and pads it next.
//!
//! ```text
//! chip:ld1: load kc ← ext → kc : {ctx:5, h:3} f32 ^
//! chip:pd1: pad kc axis=ctx 5→6 → kc.pd : {ctx:5▹6/chip, h:3} f32
//! ```
//!
//! A `load` cannot divide 5 rows by two devices, so the system has two lines for it. A program that keeps a cache from one step to the next has
//! only the 3 rows of its own, of which the last one of the second rank is 0. A tensor of 3 × 3 cells is taken for `kc.pd` here.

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
}

/// See [`Program::other_share`].
pub(crate) struct Share {
    pub(crate) piece: Piece,
    pub(crate) order: Order,
    /// Along each axis of the type.
    pub(crate) block: Vec<Range<usize>>,
}

impl Program {
    /// The type of the `load`, or of the `pad` that reads it if only that one fits. What does not fit is said of the `load`.
    pub(crate) fn held(&self, said: Said, id: Id, ty: &Type, device: usize) -> Result<Result<Held, Misfit>, Error> {
        let of = |ty: &Type| -> Result<Result<Held, Misfit>, Error> {
            let all: Vec<usize> = ty.axes.iter().map(|a| a.size.actual().expect("all sizes were looked at")).collect();
            let starts = self.start(ty, device)?;
            let order = said.order(ty, &self.machine.local_shape(ty)?);
            Ok(order.map(|order| Held { ty: ty.clone(), start: fit::start(&order, &starts, &all), order }))
        };
        let first = of(ty)?;
        let here = |h: &Held| said.start.is_none_or(|s| *s == h.start);
        if first.as_ref().is_ok_and(here) || said.whole.is_some() {
            return Ok(first);
        }
        for padded in self.padded.get(&id).into_iter().flatten().filter(|ty| self.holds(ty, device)) {
            match of(padded)? {
                Ok(held) if here(&held) => return Ok(Ok(held)),
                // it is one of these, and the log can say which
                Err(open @ Misfit::Open { .. }) if first.is_err() => return Ok(Err(open)),
                _ => {}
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
    /// The rows of the whole input with zeros after the last one. `None` without padding, and an error if the padding is not known in this order.
    pub(crate) fn rows(&self, program: &Program, piece: &Piece, name: &str) -> Option<Result<Uneven, Lost>> {
        let padded: Vec<usize> = (0..self.ty.axes.len()).filter(|k| self.ty.axes[*k].size.is_padded()).collect();
        let [axis] = padded[..] else {
            return (!padded.is_empty()).then(|| Err(Lost::new(false, format!("the input {name} with padding along two axes"), "")));
        };
        let Some(dim) = self.order.iter().position(|axes| axes[..] == [axis]) else {
            return Some(Err(Lost::new(false, format!("the input {name} with padding along an axis that is no dimension of its own"), "")));
        };
        let (a, mut whole) = (&self.ty.axes[axis], piece.clone());
        let size = a.size.actual().expect("all sizes were looked at");
        let len = piece.shape()[dim];
        whole.fixed.retain(|d, _| d.axis != a.name.as_str());
        whole.dims[dim] = Digit::all(a.name.as_str(), size);
        let why = Lost::new(false, format!("the input {name} with padding"), "");
        Some(Ok(Uneven { whole: Ok(program.alike(vec![whole])), dim, span: Span::new(self.start[dim], len, size, true), why }))
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, inputs, Answer};
    use moonlet::System;
    use test_case::test_case;

    fn system(load: &str, lines: &[&str]) -> System {
        let lines: String = lines.iter().enumerate().map(|(k, l)| format!("  chip:e{k}: {l} f32{}  after(chip:ld1{})\n", if l.ends_with("/chip, h:4}") || l.ends_with("/chip, h:3}") { "" } else { " ^" }, if k > 0 { format!(", chip:e{}", k - 1) } else { String::new() })).collect();
        System::parse("f", &format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {load} f32 ^\n{lines}  return y\n")).unwrap()
    }

    /// `input`: what the log says of `x`, with the first row of the rank for START. `run`: what makes %9 of it.
    fn said(system: &System, input: &str, run: &str) -> String {
        let log = |r: usize| (String::new(), format!("moonlet log 1\nrank {r} of 2\ninput x {}\naten::{run} @ f.py:1\nresult %9 @ f.py:2\nfinished\n", input.replace("START", &(3 * r).to_string())));
        match follow(system, &[0, 1].map(log), &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::LooksEqual(_) => "looks equal".into(),
            Answer::Different(found) => format!("different: {}", found[0].text),
            Answer::Unclear(found) => format!("unclear: {}", found[0].text),
        }
    }

    const HALF: &str = "mul(self=%0, other=0.5) -> %9:float32[3,4]&9";

    /// 3 of 5 rows, of which the last one of the second rank is padding.
    #[test_case("%0:float32[3,4]&0", HALF => "matches"; "own rows")]
    #[test_case("%0:float32[4,3]&0", "mul(self=%0, other=0.5) -> %1:float32[4,3]&1 @ f.py:1\naten::t(self=%1) -> %9:float32[3,4]&1" => "matches"; "the axes the other way round")]
    #[test_case("%0:float32[3,4]&0 at [START,0]", HALF => "matches"; "where they begin")]
    #[test_case("%0:float32[3,4]&0 at [0,0]", HALF => "different: the input x has the shape [3, 4], and [5, 4] in the plan"; "both ranks from the first row on")]
    #[test_case("%0:float32[2,4]&0", "mul(self=%0, other=0.5) -> %9:float32[2,4]&9" => "different: the input x has the shape [2, 4], and [5, 4] in the plan"; "too few rows")]
    #[test_case("%0:float32[3,4]&0", "mul(self=%0, other=0.25) -> %9:float32[3,4]&9" => with |s: String| assert!(s.starts_with("different: cell ["), "{s}"); "another number")]
    #[test_case("%0:float32[3,4]&0", "add(self=%0, other=0.5, alpha=1) -> %9:float32[3,4]&9" => with |s: String| assert!(s.starts_with("different: cell ["), "{s}"); "a number that the padding gets too")]
    fn rows_with_padding(input: &str, run: &str) -> String {
        said(&system("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:4}"]), input, run)
    }

    /// Only a `pad` of the input itself says so, and its axes can be as open as those of a `load`.
    #[test_case("{t:5, h:4}", &["scale x[t, h] by=0.5 → a : {t:5, h:4}", "pad a axis=t 5→6 → y : {t:5▹6/chip, h:4}"], "%0:float32[3,4]&0", HALF => "different: the input x has the shape [3, 4], and [5, 4] in the plan"; "a pad of something else")]
    #[test_case("{t:5, h:3}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:3}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:3}"], "%0:float32[3,3]&0", "mul(self=%0, other=0.5) -> %9:float32[3,3]&9"
        => "unclear: the input x has two axes of 3 cells, t and h, and the log does not say which is which. If they are in the order of the plan, axes=[\"t\", \"h\"] says it, or [t, h] after the name in the names= of Log"; "two axes of 3 cells")]
    #[test_case("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "scale p[t/chip, h] by=0.5 → y : {t:5▹6/chip, h:4}"], "%0:float32[12]&0 axes t·h", "mul(self=%0, other=0.5) -> %9:float32[12]&9"
        => "unclear: the result is not y: the input x with padding along an axis that is no dimension of its own"; "two axes in one dimension")]
    fn others(load: &str, lines: &[&str], input: &str, run: &str) -> String {
        said(&system(load, lines), input, run)
    }

    /// Every rank has all four rows, and the system gives it two of them.
    #[test_case("%0:float32[4,3]&0", "2 * RANK", "0.5" => "matches"; "its own rows")]
    #[test_case("%0:float32[4,3]&0 at [0,0]", "2 * RANK", "0.5" => "matches"; "its own rows, and the log says where the whole begins")]
    #[test_case("%0:float32[4,3]&0", "0", "0.5" => "different: the result is another piece of y than in the plan"; "both ranks the first rows")]
    #[test_case("%0:float32[4,3]&0", "2 * RANK", "0.25" => with |s: String| assert!(s.starts_with("different: "), "{s}"); "another number")]
    #[test_case("%0:float32[4,3]&0 at [2,0]", "2 * RANK", "0.5" => "different: the input x has the shape [4, 3], and [2, 3] in the plan"; "a tensor that begins elsewhere")]
    #[test_case("%0:float32[5,3]&0", "2 * RANK", "0.5" => "different: the input x has the shape [5, 3], and [2, 3] in the plan"; "neither the whole nor a piece")]
    fn the_whole_input(input: &str, from: &str, by: &str) -> String {
        let system = System::parse("f", "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:4/chip, h:3} f32\n  chip:e1: scale x[t/chip, h] by=0.5 → y : {t:4/chip, h:3} f32  after(chip:ld1)\n  return y\n").unwrap();
        let log = |r: usize| {
            let from = if from == "0" { 0 } else { 2 * r };
            (String::new(), format!("moonlet log 1\nrank {r} of 2\ninput x {input}\naten::slice(self=%0, dim=0, start={from}, end={}, step=1) -> %1:float32[2,3]&0 @ f.py:1\naten::mul(self=%1, other={by}) -> %9:float32[2,3]&9 @ f.py:1\nresult %9 @ f.py:2\nfinished\n", from + 2))
        };
        match follow(&system, &[0, 1].map(log), &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::LooksEqual(_) => "looks equal".into(),
            Answer::Different(found) => format!("different: {}", found[0].text),
            Answer::Unclear(found) => format!("unclear: {}", found[0].text),
        }
    }

    /// If the whole has two axes of one size, it is not known which is which, and the shape alone is no mistake.
    #[test]
    fn a_square_whole_input() {
        let system = System::parse("f", "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:4/chip, h:4} f32\n  return x\n").unwrap();
        let logs = [0, 1].map(|r| (String::new(), format!("moonlet log 1\nrank {r} of 2\ninput x %0:float32[4,4]&0\naten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %1:float32[2,4]&0 @ f.py:1\nresult %1 @ f.py:2\nfinished\n", 2 * r, 2 * r + 2)));
        assert!(matches!(follow(&system, &logs, &moonlet::ops::known()).unwrap(), Answer::Unclear(found) if found[0].text.contains("two axes of 4 cells")));
    }

    /// `max(x, 0)` as `x + max(-x, 0)`, of which only the cells say that it is the same.
    #[test_case("" => "looks equal"; "the same")]
    #[test_case(" at [0,0]" => "different: the input x has the shape [3, 4], and [5, 4] in the plan"; "rows of the other rank")]
    fn cell_by_cell(at: &str) -> String {
        let system = system("{t:5, h:4}", &["pad x axis=t 5→6 → p : {t:5▹6/chip, h:4}", "clamp_min p[t/chip, h] by=0 → y : {t:5▹6/chip, h:4}"]);
        let run = "neg(self=%0) -> %1:float32[3,4]&1 @ f.py:1\naten::relu(self=%1) -> %2:float32[3,4]&2 @ f.py:1\naten::add(self=%0, other=%2, alpha=1) -> %9:float32[3,4]&9";
        said(&system, &format!("%0:float32[3,4]&0{at}"), run)
    }

    #[test]
    fn the_cells_of_each_rank() {
        let system = system("{t:5, h:4}", &["pad x axis=t 5→6 → y : {t:5▹6/chip, h:4}"]);
        let logs = [0, 1].map(|r| (String::new(), format!("moonlet log 1\nrank {r} of 2\ninput x %0:float32[3,4]&0\n")));
        let found = inputs(&system, &logs, &moonlet::ops::known()).unwrap();
        assert_eq!(found.iter().map(|i| (i.block.clone(), i.said)).collect::<Vec<_>>(), [(vec![0..3, 0..4], false), (vec![3..6, 0..4], false)]);
    }
}
