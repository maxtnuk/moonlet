//! Operations that move cells and compute nothing: views, `split`, `cat`, `expand` and `x[i]`.

use moonlet_same::Expr;
use crate::cells::Cells;
use crate::compute::{Computer, Known, Lost, Proof};
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::system::Program;
use crate::system::chains::Linear;

/// Whether an operation changes the shape of its tensor. PyTorch says that it writes to it, but the cells stay.
pub(crate) fn only_shapes(op: &str) -> bool {
    matches!(op, "squeeze_" | "unsqueeze_")
}

/// The cells `from .. from + n` along a dimension, for each result.
pub(crate) struct Ranges {
    pub(crate) dim: usize,
    pub(crate) each: Vec<(usize, usize)>,
}

/// What the arguments of a call say about cells, whatever the values are.
impl Call {
    /// The operand of `t`, `transpose`, `permute` or of an operation that only gives it another shape, as the result has it.
    pub(crate) fn view_of(&self, p: &Piece, out: &Tensor) -> Option<Piece> {
        let (mut p, n) = (p.clone(), p.dims.len());
        let dim = |a: &str| self.arg(a).whole().map(|d| d.rem_euclid(n.max(1) as i64) as usize);
        match self.plain() {
            "t" => p.dims.reverse(),
            "transpose" if n > 0 => p.dims.swap(dim("dim0")?, dim("dim1")?),
            "permute" => {
                let Arg::List(order) = self.arg("dims") else { return None };
                p.dims = order.iter().map(|d| Some(p.dims[d.whole()?.rem_euclid(n as i64) as usize].clone())).collect::<Option<_>>()?;
            }
            _ => p = p.viewed(&out.shape)?,
        }
        Some(p)
    }

    /// The tensor that is taken apart, along which dimension, and where a number begins there, which can count from the end.
    fn sliced(&self) -> Option<(&Tensor, usize, impl Fn(i64) -> usize)> {
        let x = self.arg("self").tensor()?;
        let dim = self.arg("dim").whole()?.rem_euclid(x.shape.len().max(1) as i64) as usize;
        let cells = x.shape[dim] as i64;
        Some((&**x, dim, move |k: i64| (if k < 0 { k + cells } else { k }).clamp(0, cells) as usize))
    }

    /// Which cells each result has, for one after the other. The error is the end of a sentence that begins with the operation.
    pub(crate) fn ranges(&self, op: &str, outs: &[&Tensor]) -> Result<Ranges, &'static str> {
        let whole = |a: &str| self.arg(a).whole();
        let (_, dim, at) = self.sliced().ok_or("")?;
        let mut next = match op {
            "slice" if whole("step") != Some(1) => return Err(" with this step"),
            "slice" => at(whole("start").unwrap_or(0)),
            "narrow" => at(whole("start").ok_or("")?),
            "select" => at(whole("index").ok_or("")?),
            _ => 0,
        };
        let each = outs.iter().map(|o| {
            let n = if matches!(op, "select" | "unbind") { 1 } else { o.shape[dim] };
            next += n;
            (next - n, n)
        });
        Ok(Ranges { dim, each: each.collect() })
    }

    /// `x[start::step]`: only all of them, and not up to an end.
    pub(crate) fn every_of(&self, p: &Piece, out: &Tensor) -> Option<Piece> {
        let (x, dim, at) = self.sliced()?;
        let (start, step) = (at(self.arg("start").whole().unwrap_or(0)), usize::try_from(self.arg("step").whole()?).ok()?);
        (start < step && x.shape[dim] == step * out.shape[dim]).then(|| p.every(dim, start, step))?
    }

    /// The same cells several times: `expand` has a dimension of one cell, or a new one in front, that is now longer, and `repeat` begins
    /// each dimension again as often as it says.
    pub(crate) fn repeats_of(&self, p: &Piece, out: &Tensor) -> Option<Piece> {
        let new = out.shape.len().checked_sub(p.dims.len())?;
        let shape = [vec![1; new], p.shape()].concat();
        let times: Option<Vec<usize>> = match self.arg("repeats") {
            Arg::List(n) if self.plain() == "repeat" => n.iter().map(|n| n.whole().and_then(|n| usize::try_from(n).ok())).collect(),
            _ => shape.iter().zip(&out.shape).map(|(a, b)| if a == b { Some(1) } else { (*a == 1).then_some(*b) }).collect(),
        };
        let times = times.filter(|t| t.len() == shape.len())?;
        let mut p = p.clone();
        p.dims.splice(0..0, vec![vec![]; new]);
        Some(times.iter().enumerate().fold(p, |p, (k, n)| p.repeated(k, *n)))
    }
}

impl Computer<'_> {
    pub(super) fn viewed(&self, x: Vec<Piece>, out: &Tensor) -> Known {
        let all: Vec<Piece> = x.iter().filter_map(|p| self.call.view_of(p, out)).collect();
        if all.is_empty() { Err(self.unknown(&format!(" of {} to {:?}, which cuts an axis", self.program.name(&x[0]), out.shape))) } else { Ok(all) }
    }

    pub(super) fn parts(&self, op: &str, outs: &[&Tensor]) -> Result<Vec<Known>, Lost> {
        let all = self.read("self")?;
        if op == "slice" && self.call.arg("step").whole() != Some(1) {
            return Ok(vec![Ok(self.every(&all, outs[0])?)]);
        }
        let Ranges { dim, each } = self.ranges(op, outs)?;
        let keep = !matches!(op, "select" | "unbind");
        Ok(each.into_iter().map(|(from, n)| {
            // an equal part of an axis is known as a `cut` by its digits
            let part: Vec<Piece> = all.iter().flat_map(|p| p.taken(dim, from, n, keep).map_or_else(|| self.cut(p, dim, from, n, keep), |p| vec![p])).collect();
            let part = if part.is_empty() && keep { self.rows_of(&all, dim, from, n) } else { part };
            if part.is_empty() { Err(self.lost(false, format!("cells {from} to {} of {}, which are no equal part of an axis", from + n, self.program.name(&all[0])))) } else { Ok(part) }
        }).collect())
    }

    /// `x[from : from + n]`, which a system can have as a lookup of the numbers that these cells have: `cos[pos=position(tok)]`.
    fn rows_of(&self, all: &[Piece], dim: usize, from: usize, n: usize) -> Vec<Piece> {
        // a single number does not say of which axis it is
        let Some(numbers) = Cells::new(&[n], |i| ((from + i[0]) as f64, 0.0)).filter(|_| n > 1) else { return vec![] };
        let numbers = self.program.alike(self.program.tables.find(self.program, &numbers, "i64"));
        all.iter().flat_map(|x| numbers.iter().filter_map(move |k| {
            let axis = self.axis(x, dim as i64)?;
            let reads = vec![x.of, k.of];
            let e = Expr { op: "lookup".into(), attrs: vec![axis], elem: self.program.whole.all()[x.of].elem.clone(), reads, result: 0 };
            let mut dims = x.dims.clone();
            dims[dim] = k.dims[0].clone();
            let fixed = x.fixed.iter().chain(&k.fixed).map(|(d, k)| (d.clone(), *k)).collect();
            Some(Piece { of: self.program.whole.find(e)?, dims, fixed, sums: x.sums.clone() })
        })).collect()
    }

    fn every(&self, all: &[Piece], out: &Tensor) -> Known {
        let part: Vec<Piece> = all.iter().filter_map(|p| self.call.every_of(p, out)).collect();
        if part.is_empty() { Err(self.unknown(" with this step")) } else { Ok(part) }
    }

    pub(super) fn ranges(&self, op: &str, outs: &[&Tensor]) -> Result<Ranges, Lost> {
        self.call.ranges(op, outs).map_err(|why| self.unknown(why))
    }

    fn cut(&self, p: &Piece, dim: usize, first: usize, n: usize, keep: bool) -> Vec<Piece> {
        let Some(axis) = self.axis(p, dim as i64).filter(|_| p.sums.is_empty()) else { return vec![] };
        let all = self.program.whole.all().iter().filter(|e| e.op == "cut" && e.reads == [p.of] && e.attrs[0] == axis && e.attrs[2] == format!("from={first}"));
        all.filter_map(|e| {
            let (name, size) = e.attrs[1].split_once(':')?;
            let mut dims = p.dims.clone();
            if keep { dims[dim] = Digit::all(name, n) } else { drop(dims.remove(dim)) }
            (size.parse() == Ok(n)).then_some(Piece { of: self.program.whole.find(e.clone())?, dims, ..p.clone() })
        }).collect()
    }

    fn join(&self, parts: &[Vec<Piece>], dim: usize) -> Vec<Piece> {
        let size = |p: &Piece, axis: &str| self.program.axes(p.of).into_iter().find(|(a, _)| *a == axis).map(|a| a.1);
        let all = self.program.whole.all().iter().filter(|e| e.op == "join" && e.reads.len() == parts.len());
        all.filter_map(|e| {
            let (to, from) = e.attrs.split_last()?;
            let whole = |p: &&Piece, of: usize, axis: &str| p.of == of && p.sums.is_empty() && size(p, axis).is_some_and(|n| p.dims[dim] == Digit::all(axis, n));
            let each = parts.iter().zip(&e.reads).zip(from).map(|((x, of), axis)| x.iter().find(|p| whole(p, *of, axis)));
            let each: Vec<&Piece> = each.collect::<Option<_>>()?;
            // the other axes are the same in all of them
            let rest = |p: &Piece| (p.fixed.clone(), [&p.dims[..dim], &p.dims[dim + 1..]].concat());
            let mut made = each[0].clone();
            (made.of, made.dims[dim]) = (self.program.whole.find(e.clone())?, Digit::all(to, each.iter().zip(from).map(|(p, a)| size(p, a)).sum::<Option<_>>()?));
            each.iter().all(|p| rest(p) == rest(each[0])).then_some(made)
        }).collect()
    }

    pub(super) fn cat(&self, out: &Tensor) -> Known {
        let Arg::List(all) = self.call.arg("tensors") else { return Err(self.unknown("")) };
        let all: Vec<&Tensor> = all.iter().map(|a| a.tensor().map(|t| &**t)).collect::<Option<_>>().ok_or_else(|| self.unknown(""))?;
        let (new, n) = (self.op() == "stack", out.shape.len());
        // `cat([x, x[..., 8:]])` of 8 cells is x
        let all: Vec<&Tensor> = if new { all } else { all.into_iter().filter(|t| !t.shape.contains(&0)).collect() };
        match all[..] {
            [] => return Err(self.unknown(" of no cells")),
            [x] if !new => return self.known(x),
            _ => {}
        }
        let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(n.max(1) as i64) as usize;
        if let (false, Ok(parts)) = (new, all.iter().map(|t| self.known(t)).collect::<Result<Vec<_>, _>>()) {
            let found = self.join(&parts, dim);
            if !found.is_empty() {
                return Ok(found);
            }
        }
        if let (true, Ok(parts)) = (new, all.iter().map(|t| self.known(t)).collect::<Result<Vec<_>, _>>()) {
            let parts: Vec<Vec<Piece>> = parts.iter().map(|x| self.with_one_cell(x, dim)).collect();
            let found = self.join(&parts, dim);
            if !found.is_empty() {
                return Ok(found);
            }
        }
        let turned = self.halves_joined(&all, dim, new, out);
        if let Some(Ok(all)) = &turned {
            let known: Vec<Piece> = all.iter().filter(|(_, l)| *l == Linear::X).map(|(p, _)| p.clone()).collect();
            return if known.is_empty() { Err(self.unknown(" of a rotation with another factor")) } else { Ok(known) };
        }
        let mut parts = all.iter().map(|t| self.known(t)).collect::<Result<Vec<_>, _>>()?;
        if new {
            parts.iter_mut().flatten().for_each(|p| p.dims.insert(dim, vec![]));
        }
        if parts.len() > 1 && parts.iter().all(|p| *p == parts[0]) {
            return Ok(parts[0].iter().map(|p| p.repeated(dim, parts.len())).collect());
        }
        // both halves in their order are the value itself
        self.program.joined(&parts, |p| Some(p.clone()), dim).map_err(|why| turned.and_then(|t| t.err()).unwrap_or_else(|| Lost { place: self.call.place.clone(), ..why }))
    }

    pub(super) fn repeated(&self, out: &Tensor) -> Known {
        self.read("self")?.iter().map(|p| self.call.repeats_of(p, out)).collect::<Option<_>>().ok_or_else(|| self.unknown(""))
    }
}

impl Program {
    /// Joins pieces that are each known in several ways. The error says whether the run does something else, and what, but not where.
    pub(crate) fn joined(&self, parts: &[Vec<Piece>], shape: impl Fn(&Piece) -> Option<Piece>, dim: usize) -> Known {
        use crate::piece::Unjoined;
        let (mut found, mut why) = (vec![], None);
        for first in &parts[0] {
            let fit = |p: &&Piece| p.of == first.of && p.dims == first.dims;
            let Some(all) = parts.iter().map(|x| shape(x.iter().find(fit)?)).collect::<Option<Vec<_>>>() else { continue };
            match Piece::joined(&all.iter().collect::<Vec<_>>(), dim) {
                Ok(p) => found.push(p),
                Err(e) => _ = why.get_or_insert((first, e)),
            }
        }
        if !found.is_empty() {
            return Ok(found);
        }
        // two halves of a table can have the same cells, and then nothing says which one this is
        // and what a system cuts a program can join again, or join first what the system joins later
        let open = self.parted.contains(&true) || parts.iter().any(|x| x.iter().enumerate().any(|(k, p)| x[..k].iter().any(|q| q.of == p.of && q.dims == p.dims)));
        let names: Vec<String> = parts.iter().map(|p| self.name(&p[0])).collect();
        let turned = why.as_ref().filter(|(_, e)| matches!(e, Unjoined::Order(_))).map(|(p, _)| p.of);
        let (proof, why) = match why {
            Some((p, Unjoined::Order(order))) => (Proof::Off.only_if(!open), format!("the pieces of {} are joined in the order {order:?}", self.name(p))),
            Some((p, Unjoined::Same)) => (Proof::Off.only_if(!open), format!("the same piece of {} is joined several times", self.name(p))),
            Some((p, Unjoined::Numbers(n))) => (Proof::Open, format!("the pieces {n:?} of {} are joined, which are no equal part of it", self.name(p))),
            _ => (Proof::Missing.only_if(!open && names.windows(2).any(|n| n[0] != n[1])), format!("pieces of {} are joined", names.join(" and "))),
        };
        Err(Lost { turned, ..Lost::new(proof, why, "") })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;
    use crate::piece::digit::Digit;
    use crate::compute::tests::said;

    /// If a piece can be either half of a table, two of them can be the whole table.
    #[test]
    fn halves_with_the_same_cells() {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {h:4} f32 ^\n  return x\n";
        let program = Program::of(&moonlet::System::parse("s", system).unwrap(), &moonlet::ops::known()).unwrap();
        let half = |k: usize| Piece { of: 0, dims: vec![vec![Digit::new("h", 1, 2)]], fixed: [(Digit::new("h", 2, 2), k)].into(), sums: vec![] };
        let sure = |parts: &[Vec<Piece>]| program.joined(parts, |p| Some(p.clone()), 0).map_err(|e| e.proof);
        let either = vec![half(0), half(1)];
        assert_eq!(sure(&[vec![half(0)], vec![half(0)]]), Err(Proof::Off));
        assert_eq!(sure(&[either.clone(), either]), Err(Proof::Open));
    }

    /// The system takes x apart into 2 and 4 rows, and puts them together the other way round after a `silu` of the second.
    #[test_case("split_with_sizes(self=%0, split_sizes=[2, 4], dim=0) -> [%2:float32[2,3]&0, %3:float32[4,3]&0]", "cat(tensors=[%4, %2], dim=0)" => "matches"; "in one operation")]
    #[test_case("slice(self=%0, dim=0, start=2, end=6, step=1) -> %3:float32[4,3]&0 @ f.py:1\naten::slice(self=%0, dim=0, start=0, end=2, step=1) -> %2:float32[2,3]&0", "cat(tensors=[%4, %2], dim=-2)" => "matches"; "one after the other")]
    #[test_case("split_with_sizes(self=%0, split_sizes=[2, 4], dim=0) -> [%2:float32[2,3]&0, %3:float32[4,3]&0]", "cat(tensors=[%2, %4], dim=0)" => "different"; "joined in the order of x")]
    #[test_case("split_with_sizes(self=%0, split_sizes=[2, 4], dim=0) -> [%2:float32[2,3]&0, %3:float32[4,3]&0] @ f.py:1\naten::cat(tensors=[%2, %3], dim=0) -> %6:float32[6,3]&6 @ f.py:1\naten::slice(self=%6, dim=0, start=0, end=2, step=1) -> %7:float32[2,3]&6", "cat(tensors=[%4, %7], dim=0)" => "matches"; "joined again to x")]
    #[test_case("split_with_sizes(self=%0, split_sizes=[4, 2], dim=0) -> [%3:float32[4,3]&0, %2:float32[2,3]&0]", "cat(tensors=[%4, %2], dim=0)" => "different"; "other rows")]
    #[test_case("slice(self=%0, dim=0, start=1, end=6, step=1) -> %5:float32[5,3]&0 @ f.py:1\naten::slice(self=%5, dim=0, start=1, end=5, step=1) -> %3:float32[4,3]&0 @ f.py:1\naten::slice(self=%0, dim=0, start=0, end=2, step=1) -> %2:float32[2,3]&0", "cat(tensors=[%4, %2], dim=0)" => "looks equal"; "rows that are taken in two steps")]
    fn rows_that_are_cut_and_joined(cut: &str, join: &str) -> &'static str {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:6, h:3} f32 ^\n  chip:e1: cut x[t, h] t→a:2 from=0 → u : {a:2, h:3} f32 ^  after(chip:ld1)
  chip:e2: cut x[t, h] t→b:4 from=2 → v : {b:4, h:3} f32 ^  after(chip:ld1)\n  chip:e3: silu v[b, h] → s : {b:4, h:3} f32 ^  after(chip:e2)\n  chip:e4: join s[b, h], u[a, h] b,a→r → y : {r:6, h:3} f32 ^  after(chip:e1, chip:e3)\n  return y\n";
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[6,3]&0 at [0,0]\naten::{cut} @ f.py:1\naten::silu(self=%3) -> %4:float32[4,3]&4 @ f.py:2\naten::{join} -> %9:float32[6,3]&9 @ f.py:3\nresult %9 @ f.py:4\nfinished\n");
        ["matches", "different", "looks equal", "unclear"].into_iter().find(|w| said(system, &[("r".into(), log.clone())]).starts_with(w)).expect("an answer")
    }

    /// Two ranks have half of the tokens each, and gather a part of the 12 features.
    #[test_case("cut x[t/chip, h] h→a:3 from=9 → u : {t:4/chip, a:3} f32", 3, "slice(self=%0, dim=1, start=9, end=12, step=1)" => "matches"; "an equal part")]
    #[test_case("cut x[t/chip, h] h→a:3 from=9 → u : {t:4/chip, a:3} f32", 3, "slice(self=%0, dim=1, start=6, end=9, step=1)" => "different"; "another equal part")]
    #[test_case("cut x[t/chip, h] h→a:5 from=7 → u : {t:4/chip, a:5} f32", 5, "slice(self=%0, dim=1, start=7, end=12, step=1)" => "matches"; "a part of any size")]
    #[test_case("cut x[t/chip, h] h→a:6 from=5 → w : {t:4/chip, a:6} f32  after(chip:ld1)\n  chip:e2: cut w[t/chip, a] a→b:3 from=1 → u : {t:4/chip, b:3} f32", 3, "slice(self=%0, dim=1, start=6, end=9, step=1)" => "looks equal"; "a part of a part")]
    #[test_case("cut x[t/chip, h] h→a:6 from=5 → w : {t:4/chip, a:6} f32  after(chip:ld1)\n  chip:e2: cut w[t/chip, a] a→b:3 from=1 → u : {t:4/chip, b:3} f32", 3, "slice(self=%0, dim=1, start=3, end=6, step=1)" => "different"; "another part than a part of a part")]
    #[test_case("join x[t/chip, h], x[t/chip, h] h,h→a → w : {t:4/chip, a:24} f32  after(chip:ld1)\n  chip:e2: cut w[t/chip, a] a→b:12 from=12 → u : {t:4/chip, b:12} f32", 12, "slice(self=%0, dim=1, start=0, end=12, step=1)" => "matches"; "what was joined")]
    #[test_case("cut x[t/chip, h] h→a:5 from=7 → u : {t:4/chip, a:5} f32", 5, "split_with_sizes(self=%0, split_sizes=[7, 5], dim=1) -> [%3:float32[2,7]&0, %1:float32[2,5]&0]" => "matches"; "next to a part that the system does not have")]
    fn a_part_that_is_gathered(cut: &str, n: usize, slice: &str) -> &'static str {
        let (last, axis) = if cut.contains("e2") { ("e2", "b") } else { ("e1", "a") };
        let after = if last == "e2" { "e1" } else { "ld1" };
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:4/chip, h:12}} f32
  chip:e1: {cut}  after(chip:{after})\n  nvswitch:ag1: all_gather u group=chip axis=t order=[0 1] → y : {{t:4, {axis}:{n}}} f32 ^  after(chip:{last})\n  return y\n");
        let slice = if slice.contains("->") { slice.to_string() } else { format!("{slice} -> %1:float32[2,{n}]&0") };
        let log = |r: usize| format!("moonlet recording 1\ntorch 2.16.0\nrank {r} of 2\ninput x %0:float32[2,12]&0 at [{},0]\naten::{slice} @ f.py:1
begin 1 c10d::_allgather_base_(output_tensor=%2:float32[4,{n}]&2, input_tensor=%1, asyncOp=false, timeout=-1) group 0 [0,1] @ f.py:2\nwaited 1\nresult %2 @ f.py:3\nfinished\n", 2 * r);
        let said = said(&system, &[("r0".into(), log(0)), ("r1".into(), log(1))]);
        ["matches", "different", "looks equal", "unclear"].into_iter().find(|w| said.starts_with(w)).expect("an answer")
    }
}
