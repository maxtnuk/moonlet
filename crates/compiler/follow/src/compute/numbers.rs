//! Numbers that one value is multiplied by and that are added to it: `x · by + plus`.
//!
//! The system has `scale x by=-0.25`, and a program can write `-(x * 0.25)`, `x / 2 / -2` or `x * 0.75 - x`. None of the first steps is a
//! value of the system, and none of them is a mistake. So they are put together, and compared with the system once something else reads the
//! result:
//!
//! ```text
//! a = x * 0.25        x · 0.25 + 0
//! b = -a              x · -0.25 + 0, a value of the system
//! y = silu(a)         a mistake for sure: nothing can still change what silu got
//! ```
//!
//! A factor of an operand is one of the product: `(x · 2) ⊙ w` is `(x ⊙ w) · 2`, and the same for `matmul`. So both the values of the system
//! and those of a run are written with the numbers taken out, and it does not matter where a program has them.

use moonlet_same::Id;
use crate::cells::number::{Compared, elem, is_whole};
use crate::compute::{Computer, Known, Lost, Made, Proof, Step};
use crate::log::{Arg, Tensor};
use crate::log::views::VIEWS;
use crate::piece::Piece;
use crate::system::Program;
use crate::system::chains::{Linear, Reader, moves};

/// `x * 0.5`, where the system only has `x`.
#[derive(Debug, Clone)]
pub(crate) struct Numbers {
    pub(crate) all: Vec<(Piece, Linear)>,
    pub(crate) elem: String,
    pub(crate) place: String,
}

impl Numbers {
    /// What it is, and whether that is a mistake for sure.
    pub(crate) fn lost(&self, program: &Program, reader: Reader) -> Lost {
        let chains = &program.chains;
        // the values that the system has at the place where the run reads this
        let there: Vec<Id> = match reader {
            Reader::Other => vec![],
            Reader::Line(op) => program.whole.all().iter().filter(|e| e.op == op).map(|e| e.reads[0]).collect(),
            Reader::Exchange(moves) => program.exchanges.iter().filter(|x| x.moves.alike(moves)).map(|x| x.of).filter(|of| chains.from(*of).0 != *of).collect(),
            Reader::Result(id) => vec![id],
        };
        let pairs: Vec<(Linear, Linear)> = self.all.iter().flat_map(|(p, l)| there.iter().map(|of| chains.from(*of)).filter(|(from, _)| *from == p.of).map(|(_, own)| (*l, own))).collect();
        let known = match reader {
            // nothing comes after a result, so it is enough that the formula is another one
            Reader::Result(id) if pairs.is_empty() => !program.has_numbers && self.all.iter().all(|(p, _)| !chains.alike(p.of, id)),
            _ => !pairs.is_empty(),
        };
        // the system can have it in a way that is not found here
        let equal = || self.all.iter().any(|(p, l)| program.is_read(reader, &there, p.of, l));
        let sure = program.understood && !is_whole(&self.elem) && known && pairs.iter().all(|(a, b)| !reader.undone(&self.elem, a, b)) && !equal();
        // the other numbers for this value, to say what could be meant
        let any = |l: &Linear| *l != Linear::X;
        let own = pairs.iter().map(|x| x.1).find(any).or_else(|| self.all.iter().find_map(|(p, _)| chains.with(p.of).map(|x| x.1).find(any)));
        let (p, l) = &self.all[0];
        let name = program.name(p);
        let close = |l: &Linear| chains.with(p.of).any(|(_, o)| l.compared(&self.elem, &o) == Compared::Near);
        let why = match (l, own) {
            _ if close(l) => format!("{}, as in the plan, but computed in steps that can lose digits", l.of(&name)),
            (l, Some(o)) if l.plus == 0.0 && o.plus == 0.0 => format!("`scale` of {name} `by={:?}`, and `by={:?}` in the plan", l.by, o.by),
            (l, Some(o)) if l.by == 1.0 && o.by == 1.0 => format!("`offset` of {name} `by={:?}`, and `by={:?}` in the plan", l.plus, o.plus),
            (l, Some(o)) => format!("{}, and {} in the plan", l.of(&name), o.of(&name)),
            (l, None) if l.plus == 0.0 => format!("`scale by={:?}` of {name}, which the plan does not compute", l.by),
            (l, None) if l.by == 1.0 => format!("`offset by={:?}` of {name}, which the plan does not compute", l.plus),
            (l, None) => format!("{}, which the plan does not compute", l.of(&name)),
        };
        Lost::new(Proof::Off.only_if(sure), why, &self.place)
    }
}

impl Program {
    fn without_numbers(&self, all: &[Piece]) -> Vec<(Piece, Linear)> {
        let mut out: Vec<(Piece, Linear)> = vec![];
        for p in all {
            let (from, l) = self.chains.from(p.of);
            // a number cannot be taken from a part of a sum
            let (from, l) = if p.sums.is_empty() || l.plus == 0.0 { (from, l) } else { (p.of, Linear::X) };
            for p in self.alike(vec![Piece { of: from, ..p.clone() }]) {
                if !out.iter().any(|(q, _)| *q == p) {
                    out.push((p, l));
                }
            }
        }
        out
    }

    fn with_numbers(&self, all: &[(Piece, Linear)], elem: &str) -> Vec<Piece> {
        let mut found = vec![];
        for (p, l) in all {
            for (of, own) in self.chains.with(p.of) {
                let fits = self.whole.all()[of].elem == elem || is_whole(elem);
                if fits && l.compared(elem, &own) == Compared::Same && (p.sums.is_empty() || own.plus == 0.0) {
                    found.push(Piece { of, ..p.clone() });
                }
            }
        }
        found
    }

    /// These values times a number.
    pub(crate) fn scaled(&self, all: &[Piece], by: f64, elem: &str, place: &str) -> Made {
        let all: Vec<_> = self.without_numbers(all).into_iter().map(|(p, l)| (p, l.scaled(by))).collect();
        match self.with_numbers(&all, elem) {
            found if found.is_empty() => Made::Step(Step::Numbers(Numbers { all, elem: elem.into(), place: place.into() })),
            found => Made::Value(Ok(self.alike(found))),
        }
    }
}

impl Computer<'_> {
    pub(crate) fn number(&self, arg: &str) -> Option<f64> {
        match self.call.arg(arg) {
            a @ (Arg::Number(_) | Arg::Bool(_)) => a.number(),
            // a number of the shape [1, 1] can give the result one more dimension. Then the shape is not the one that is known, and `values` drops it
            Arg::Tensor { tensor, .. } if tensor.shape.iter().all(|n| *n == 1) => match (self.step)(tensor)? {
                Step::Constant(n) => Some(n),
                Step::Made(c) => c.number(),
                _ => None,
            },
            _ => None,
        }
    }

    pub(crate) fn chain(&self, t: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        if let Some(Step::Numbers(n)) = (self.step)(t) {
            return n.all.iter().all(|(p, _)| p.shape() == t.shape).then_some(n.all);
        }
        Some(self.chains(&self.known(t).ok()?))
    }

    pub(crate) fn chains(&self, all: &[Piece]) -> Vec<(Piece, Linear)> {
        self.program.without_numbers(all)
    }

    /// The result, if it is a value of the system with other numbers: `x / 2`, `1 - x`, and also `x - x * 0.5`.
    pub(super) fn linear(&self, out: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        let op = self.op().trim_end_matches('_');
        let x = self.call.arg("self").tensor()?;
        // a step that also changes the type rounds to that type too
        if x.dtype != out.dtype || matches!(op, "add" | "sub" | "rsub") && *self.call.arg("alpha") != Arg::Number(1.0) {
            return None;
        }
        let mut all = self.chain(x)?;
        let Some(n) = (if op == "neg" { Some(-1.0) } else { self.number("other") }) else {
            let other = self.call.arg("other").tensor().filter(|o| matches!(op, "add" | "sub") && o.dtype == x.dtype)?;
            let sign = if op == "sub" { -1.0 } else { 1.0 };
            let others = self.chain(other)?;
            all = all.into_iter().filter_map(|(p, l)| others.iter().find(|(q, _)| *q == p).map(|(_, m)| (p, l.and(m.scaled(sign))))).collect();
            return (!all.is_empty()).then_some(all);
        };
        let made = |l: Linear| Some(match op {
            "mul" | "neg" => l.scaled(n),
            "div" if *self.call.arg("rounding_mode") == Arg::None => l.scaled(1.0 / n),
            "add" => l.offset(n),
            "sub" => l.offset(-n),
            "rsub" => l.scaled(-1.0).offset(n),
            _ => return None,
        });
        all = all.into_iter().map(|(p, l)| made(l).map(|l| (p, l))).collect::<Option<_>>()?;
        // a part of a sum can have a factor, and nothing that is added
        all.iter().all(|(p, l)| p.sums.is_empty() || l.plus == 0.0).then_some(all)
    }

    /// The same with the values at which the chains start: `y · 2` is `x · 1`, if the system has `y = x · 0.5`.
    fn started(&self, all: Vec<(Piece, Linear)>) -> Vec<(Piece, Linear)> {
        all.into_iter().flat_map(|(p, l)| self.chains(&[p]).into_iter().filter(|(_, own)| own.is_factor()).map(move |(p, own)| (p, l.times(own)))).collect()
    }

    /// The result, if it is a value of the system with other numbers because of those of the operands: `(q · 0.5) @ k` for `(q @ k) · 0.5`,
    /// `x · 2 + y · 2` for `(x + y) · 2`, and `x - y · -1` for `x + y`.
    pub(super) fn factors(&self, out: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        let elem = elem(&out.dtype);
        if let (true, "cat" | "stack", Arg::List(parts)) = (moves(elem), self.op(), self.call.arg("tensors")) {
            let parts: Vec<&Tensor> = parts.iter().map(|a| a.tensor().map(|t| &**t)).collect::<Option<_>>()?;
            let dim = self.call.arg("dim").whole().unwrap_or(0).rem_euclid(out.shape.len().max(1) as i64) as usize;
            let all = self.halves_joined(&parts, dim, self.op() == "stack", out)?.ok()?;
            return Some(self.started(all));
        }
        let last = |t: &Tensor| ('a'..='z').take(out.shape.len()).skip(out.shape.len().saturating_sub(t.shape.len())).collect::<String>();
        let plain = |a: &str, n: Arg| *self.call.arg(a) == n;
        let op = match self.op().trim_end_matches('_') {
            "pow" if plain("exponent", Arg::Number(2.0)) => "square",
            op => op,
        };
        let ((a, b), letters) = match op {
            "square" => (("self", "self"), None),
            "mul" => (("self", "other"), None),
            "div" if plain("rounding_mode", Arg::None) => (("self", "other"), None),
            "add" | "sub" if plain("alpha", Arg::Number(1.0)) => (("self", "other"), None),
            "mm" => (("self", "mat2"), Some(["ik", "kj", "ij"])),
            "bmm" => (("self", "mat2"), Some(["bik", "bkj", "bij"])),
            "mv" => (("self", "vec"), Some(["ik", "k", "i"])),
            "dot" => (("self", "tensor"), Some(["k", "k", ""])),
            _ => return None,
        };
        let (a, b) = (self.call.arg(a).tensor()?, self.call.arg(b).tensor()?);
        if !moves(elem) || a.dtype != out.dtype || b.dtype != out.dtype {
            return None;
        }
        let own = [last(a), last(b), last(out)];
        let letters = letters.unwrap_or([&own[0], &own[1], &own[2]]);
        // each value of the system that this is with a factor
        let all = |t: &Tensor| Some(self.chain(t)?.into_iter().filter(|(_, l)| l.is_factor()).flat_map(|(p, l)| {
            let with = self.program.chains.with(p.of).filter(|(of, own)| own.is_factor() && self.program.whole.all()[*of].elem == elem);
            with.flat_map(|(of, own)| {
                let (p, left) = (Piece { of, ..p.clone() }, l.over(own));
                let turned = self.half_rotated(&p).into_iter().map(move |(q, sign)| (q, left.times(sign)));
                [(p, left)].into_iter().chain(turned)
            }).collect::<Vec<_>>()
        }).collect::<Vec<_>>());
        let (left, right) = (all(a)?, all(b)?);
        let mut found: Vec<(Piece, Linear)> = vec![];
        for (a, l) in &left {
            for (b, r) in &right {
                let same = |r: Linear| l.compared(elem, &r) == Compared::Same;
                let minus = r.scaled(-1.0);
                // the operation of the system, its operands, and the factor that is left
                let ways = match op {
                    "div" => vec![("div", a, b, l.over(*r))],
                    "add" | "sub" => {
                        let (plus, minus) = if op == "add" { (*r, minus) } else { (minus, *r) };
                        [("add", a, b, *l, same(plus)), ("sub", a, b, *l, same(minus)), ("sub", b, a, plus, same(minus))].into_iter().filter(|w| w.4).map(|w| (w.0, w.1, w.2, w.3)).collect()
                    }
                    "mul" | "square" => vec![("mul", a, b, l.times(*r))],
                    _ => vec![("matmul", a, b, l.times(*r))],
                };
                for (name, x, y, left) in ways {
                    let letters = if std::ptr::eq(x, a) { letters } else { [letters[1], letters[0], letters[2]] };
                    let pieces = self.pairs(name, std::slice::from_ref(x), std::slice::from_ref(y), letters, out).unwrap_or_default();
                    for (p, own) in self.chains(&pieces) {
                        if p.shape() == out.shape && own.is_factor() && !found.iter().any(|(q, _)| *q == p) {
                            found.push((p, left.times(own)));
                        }
                    }
                }
            }
        }
        (!found.is_empty()).then_some(found)
    }

    pub(super) fn numbered(&self, all: Vec<(Piece, Linear)>, out: &Tensor) -> Known {
        let found = self.program.with_numbers(&all, elem(&out.dtype));
        if found.is_empty() { Err(self.misread(all, out, Reader::Other)) } else { Ok(found) }
    }

    pub(super) fn misread(&self, all: Vec<(Piece, Linear)>, out: &Tensor, reader: Reader) -> Lost {
        Numbers { all, elem: elem(&out.dtype).into(), place: self.call.place.clone() }.lost(self.program, reader)
    }

    /// Numbers that the system does not have for this value. Views only give them another shape.
    pub(super) fn numbers(&self, out: &Tensor) -> Option<Step> {
        let (op, elem) = (self.op(), elem(&out.dtype));
        if is_whole(elem) {
            return None;
        }
        if let Some(all) = self.linear(out) {
            return Some(Step::Numbers(Numbers { all, elem: elem.into(), place: self.call.place.clone() }));
        }
        let x = self.call.args.first()?.1.tensor()?;
        let Some(Step::Numbers(n)) = (self.step)(x).filter(|_| VIEWS.contains(&op) && x.dtype == out.dtype) else { return None };
        let mut all: Vec<(Piece, Linear)> = vec![];
        for (p, l) in n.all {
            for p in self.viewed(vec![p], out).unwrap_or_default() {
                all.extend(self.program.alike(vec![p]).into_iter().map(|p| (p, l)));
            }
        }
        all.retain(|(p, _)| p.shape() == out.shape);
        (!all.is_empty()).then_some(Step::Numbers(Numbers { all, ..n }))
    }

    pub(crate) fn constant(&self, out: &Tensor) -> Option<Step> {
        let n = match self.op() {
            "zeros" | "zeros_like" | "new_zeros" | "zero_" => 0.0,
            "ones" | "ones_like" | "new_ones" => 1.0,
            "full" | "full_like" | "new_full" => self.call.arg("fill_value").number()?,
            "scalar_tensor" => self.call.arg("s").number()?,
            // torch.tensor(0.5), of which the log has the number since it writes `value`
            "lift_fresh" | "fill_" => self.call.arg("value").number()?,
            _ => return None,
        };
        match elem(&out.dtype) {
            "f32" => Some(Step::Constant(f64::from(n as f32))),
            "f64" => Some(Step::Constant(n)),
            "i64" | "i32" if n.fract() == 0.0 => Some(Step::Constant(n)),
            // smaller types round in several ways, and 0 and 1 are the same in all of them
            _ => (n == 0.0 || n == 1.0).then_some(Step::Constant(n)),
        }
    }
}

#[cfg(test)]
mod tests {
    
    use test_case::test_case;
    

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:6} f32 ^
  chip:ld2: load w ← ext → w : {t:6} f32 ^
  chip:e1: scale x[t] by=0.5 → a : {t:6} f32 ^  after(chip:ld1)
  chip:e2: mul a[t], w[t] → b : {t:6} f32 ^  after(chip:e1, chip:ld2)
  chip:e3: mul x[t], w[t] → c : {t:6} f32 ^  after(chip:ld1, chip:ld2)
  chip:e4: scale c[t] by=0.5 → d : {t:6} f32 ^  after(chip:e3)
  return b
";

    /// `(x · 0.5) ⊙ w` in other ways. The system has the last one also as a value, but not as its result.
    #[test_case("aten::mul(self=%0, other=0.5) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "as the system does it")]
    #[test_case("aten::mul(self=%0, other=%1) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "the factor last")]
    #[test_case("aten::mul(self=%1, other=0.5) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%0) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "the factor with w")]
    #[test_case("aten::mul(self=%1, other=0.5) -> %2:float32[6]&2 @ f.py:1\naten::expand(self=%2, size=[6], implicit=false) -> %4:float32[6]&2 @ f.py:1\naten::mul(self=%4, other=%0) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "an expand that repeats nothing after the factor")]
    #[test_case("aten::mul(self=%1, other=0.25) -> %2:float32[6]&2 @ f.py:1\naten::expand(self=%2, size=[6], implicit=false) -> %4:float32[6]&2 @ f.py:1\naten::mul(self=%4, other=%0) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "another factor before an expand that repeats nothing")]
    #[test_case("aten::mul(self=%0, other=0.5) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "without w")]
    #[test_case("aten::silu(self=%0) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "another formula")]
    #[test_case("aten::full(size=[], fill_value=0.5) -> %4:float32[]&4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "a tensor with one number")]
    #[test_case("aten::full(size=[], fill_value=0.5) -> %4:float32[]&4 @ f.py:1\naten::add_(self=!%4, other=1, alpha=1) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "different"; "a number that changed")]
    #[test_case("aten::lift_fresh(self=%4:float32[]&4, value=0.5) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "a number of the program in a tensor")]
    #[test_case("aten::lift_fresh(self=%4:float32[1]&4, value=0.5) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "matches"; "in a tensor with an axis")]
    #[test_case("aten::lift_fresh(self=%4:float32[]&4) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %3:float32[6]&3 @ f.py:1\n" => "unclear"; "a tensor of which the recording has no number")]
    #[test_case("aten::lift_fresh(self=%4:float32[1,1]&4, value=0.5) -> %4 @ f.py:1\naten::mul(self=%0, other=%4) -> %2:float32[1,6]&2 @ f.py:1\naten::mul(self=%2, other=%1) -> %5:float32[1,6]&5 @ f.py:1\naten::view(self=%5, size=[6]) -> %3:float32[6]&5 @ f.py:1\n" => "unclear"; "in a tensor that gives the result an axis")]
    fn ways(run: &str) -> &'static str {
        said(SYSTEM, &["0"], run)
    }

    /// The system has only `(x · 0.5) ⊙ w`, and the run does the product first.
    #[test_case("f32", "0.5", "0.5" => "matches"; "the same number")]
    #[test_case("f32", "0.5", "0.6" => "different"; "another number")]
    #[test_case("f32", "0.1", "0.1" => "matches"; "a number that rounds")]
    #[test_case("bf16", "0.5", "0.5" => "matches"; "a power of two in a small type")]
    #[test_case("bf16", "0.1", "0.1" => "unclear"; "a number that rounds in a small type")]
    #[test_case("f16", "0.5", "0.5" => "unclear"; "a type in which the product can be too large")]
    fn a_product_that_the_system_has_with_a_number(elem: &str, by: &str, own: &str) -> &'static str {
        let (before, rest) = SYSTEM.split_once("  chip:e3").unwrap();
        let system = format!("{before}{}", &rest[rest.find("  return").unwrap()..]);
        let run = format!("aten::mul(self=%0, other=%1) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other={own}) -> %3:float32[6]&3 @ f.py:1\n");
        said_in(elem, &system.replace("0.5", by).replace("f32", elem), &["0"], &run)
    }

    /// The system has `sqrt(x + 0.25) ⊙ w`. A factor of all that a root reads can be taken out behind it.
    #[test_case("aten::mul(self=%0, other=4) -> %2:float32[6]&2 @ f.py:1\naten::add(self=%2, other=1, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "matches"; "all of it times 4")]
    #[test_case("aten::add(self=%0, other=0.25, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "different"; "a wrong factor behind the root")]
    #[test_case("aten::mul(self=%0, other=4) -> %2:float32[6]&2 @ f.py:1\naten::add(self=%2, other=0.25, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "different"; "a part of it times 4")]
    #[test_case("aten::mul(self=%0, other=-1) -> %2:float32[6]&2 @ f.py:1\naten::sub(self=%2, other=0.25, alpha=1) -> %3:float32[6]&3 @ f.py:1" => "unclear"; "another sign")]
    fn numbers_before_a_root(before: &str) -> &'static str {
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!(r#"{head}  chip:e1: offset x[t] by=0.25 → a : {{t:6}} f32 ^  after(chip:ld1)
  chip:e2: sqrt a[t] → b : {{t:6}} f32 ^  after(chip:e1)
  chip:e3: mul b[t], w[t] → c : {{t:6}} f32 ^  after(chip:e2, chip:ld2)
  return c
"#);
        let after = "aten::sqrt(self=%3) -> %4:float32[6]&4 @ f.py:2\naten::mul(self=%4, other=%1) -> %5:float32[6]&5 @ f.py:2\naten::div(self=%5, other=2) -> %3:float32[6]&6 @ f.py:2\n";
        said(&system, &["0"], &format!("{before}\n{after}"))
    }

    /// Half of each part is added up, and the sum doubled. The system adds up the parts.
    #[test]
    fn numbers_on_both_sides_of_an_exchange() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:6, k:2/chip} f32
  chip:ld2: load w ← ext → w : {k:2/chip} f32
  chip:m1: matmul x[t, k/chip], w[k/chip] contract=k → y.p : {t:6} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:6} f32 ^  after(chip:m1)
  return y
"#;
        let run = r#"aten::mv(self=%0, vec=%1) -> %2:float32[6]&2 @ f.py:1
aten::mul(self=%2, other=0.5) -> %3:float32[6]&3 @ f.py:1
begin 0 c10d::allreduce_(tensors=[%3]) group 0 [0,1] reduce sum @ f.py:1
waited 0
aten::mul_(self=!%3, other=2) -> %3 @ f.py:1
"#;
        assert_eq!(said(system, &["0", "1"], run), "looks equal");
    }

    /// The system has `a · x + b · w` of these numbers, and the run another way to write a sum.
    #[test_case("2", "2", "add(self=%0, other=%1, alpha=1)", "2" => "matches"; "a factor of both")]
    #[test_case("2", "-2", "sub(self=%0, other=%1, alpha=1)", "2" => "matches"; "a difference")]
    #[test_case("-2", "2", "sub(self=%0, other=%1, alpha=1)", "-2" => "matches"; "the other way round")]
    #[test_case("2", "-2", "sub(self=%1, other=%0, alpha=1)", "-2" => "matches"; "both")]
    #[test_case("2", "2", "sub(self=%0, other=%1, alpha=1)", "2" => "different"; "another sign")]
    #[test_case("2", "3", "add(self=%0, other=%1, alpha=1)", "2" => "different"; "a factor of one of them")]
    #[test_case("2", "2", "add(self=%0, other=%1, alpha=1)", "3" => "different"; "another factor")]
    fn sums(a: &str, b: &str, sum: &str, by: &str) -> &'static str {
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!(r#"{head}  chip:e1: scale x[t] by={a} → a : {{t:6}} f32 ^  after(chip:ld1)
  chip:e2: scale w[t] by={b} → b : {{t:6}} f32 ^  after(chip:ld2)
  chip:e3: add a[t], b[t] → c : {{t:6}} f32 ^  after(chip:e1, chip:e2)
  return c
"#);
        said(&system, &["0"], &format!("aten::{sum} -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%2, other={by}) -> %3:float32[6]&3 @ f.py:1\n"))
    }

    /// The system has a value twice, with the numbers in other places, and returns the first one.
    #[test_case("f32", "scale x[t] by=0.1", "scale c[t] by=0.1", "aten::mul(self=%2, other=0.1)" => "matches"; "a factor")]
    #[test_case("bf16", "scale x[t] by=0.1", "scale c[t] by=0.1", "aten::mul(self=%2, other=0.1)" => "unclear"; "a factor that rounds")]
    #[test_case("f32", "scale x[t] by=0.1", "scale c[t] by=0.2", "aten::mul(self=%2, other=0.2)" => "different"; "another factor")]
    #[test_case("f32", "offset x[t] by=1", "offset c[t] by=1", "aten::add(self=%2, other=1, alpha=1)" => "different"; "something added, which is no factor")]
    #[test_case("f32", "offset x[t] by=1", "offset c[t] by=1", "aten::mul(self=%2, other=1)" => "different"; "without what is added")]
    fn values_that_the_system_has_twice(elem: &str, first: &str, last: &str, run: &str) -> &'static str {
        let system = SYSTEM.replace("scale x[t] by=0.5", first).replace("scale c[t] by=0.5", last).replace("f32", elem);
        said_in(elem, &system, &["0"], &format!("aten::mul(self=%0, other=%1) -> %2:float32[6]&2 @ f.py:1\n{run} -> %3:float32[6]&3 @ f.py:1\n"))
    }

    /// The system has `(x · 0.1) ⊙ w` and `x ⊙ (w · 0.1)`, returns the first one, and the run computes the other one.
    #[test_case("f32" => "matches"; "the same")]
    #[test_case("bf16" => "unclear"; "other digits in a small type")]
    fn a_factor_of_either_operand(elem: &str) -> &'static str {
        let system = SYSTEM.replace("scale x[t] by=0.5", "scale x[t] by=0.1").replace("mul x[t], w[t]", "scale w[t] by=0.1").replace("scale c[t] by=0.5", "mul x[t], c[t]").replace("f32", elem);
        said_in(elem, &system, &["0"], "aten::mul(self=%1, other=0.1) -> %2:float32[6]&2 @ f.py:1\naten::mul(self=%0, other=%2) -> %3:float32[6]&3 @ f.py:1\n")
    }

    /// The system reads x + w in one softmax, and x · 0.5 + w · 0.5 in another one, which is also (x + w) · 0.5.
    #[test]
    fn a_sum_with_a_factor_that_another_line_has() {
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!(r#"{head}  chip:e1: add x[t], w[t] → a : {{t:6}} f32 ^  after(chip:ld1, chip:ld2)
  chip:e2: softmax a[t] over=t → b : {{t:6}} f32 ^  after(chip:e1)
  chip:e3: scale x[t] by=0.5 → c : {{t:6}} f32 ^  after(chip:ld1)
  chip:e4: scale w[t] by=0.5 → d : {{t:6}} f32 ^  after(chip:ld2)
  chip:e5: add c[t], d[t] → e : {{t:6}} f32 ^  after(chip:e3, chip:e4)
  chip:e6: softmax e[t] over=t → f : {{t:6}} f32 ^  after(chip:e5)
  chip:e7: mul b[t], f[t] → g : {{t:6}} f32 ^  after(chip:e2, chip:e6)
  return g
"#);
        let run = r#"aten::add(self=%0, other=%1, alpha=1) -> %2:float32[6]&2 @ f.py:1
aten::softmax(self=%2, dim=0) -> %4:float32[6]&4 @ f.py:1
aten::mul(self=%2, other=0.5) -> %5:float32[6]&5 @ f.py:1
aten::softmax(self=%5, dim=0) -> %6:float32[6]&6 @ f.py:1
aten::mul(self=%4, other=%6) -> %3:float32[6]&3 @ f.py:1
"#;
        assert_eq!(said(&system, &["0"], run), "looks equal");
    }

    /// softmax(x + 1) is softmax(x), and that of 2 · x is not.
    #[test_case("offset x[t] by=1" => "looks equal"; "something added")]
    #[test_case("scale x[t] by=2" => "different"; "a factor")]
    fn what_a_softmax_does_not_see(line: &str) -> &'static str {
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!("{head}  chip:e1: {line} → a : {{t:6}} f32 ^  after(chip:ld1)\n  chip:e2: softmax a[t] over=t → b : {{t:6}} f32 ^  after(chip:e1)\n  return b\n");
        said(&system, &["0"], "aten::softmax(self=%0, dim=0) -> %3:float32[6]&3 @ f.py:1\n")
    }

    /// The system has `f(x)`, and the run f of half of x, with or without what makes f(x) of it.
    #[test_case("exp x[t]", "exp(self=%2) -> %4:float32[6]&4", &["mul(self=%4, other=%4)"] => "unclear"; "the square of exp, which gets too large for some inputs")]
    #[test_case("exp x[t]", "exp(self=%2) -> %4:float32[6]&4", &["mul(self=%4, other=1)"] => "different"; "exp without a square")]
    #[test_case("cos x[t]", "cos(self=%2) -> %4:float32[6]&4", &["mul(self=%4, other=%4) -> %5:float32[6]&5", "mul(self=%5, other=2) -> %6:float32[6]&6", "sub(self=%6, other=1, alpha=1)"] => "looks equal"; "cos of twice the angle")]
    #[test_case("cos x[t]", "cos(self=%2) -> %4:float32[6]&4", &["mul(self=%4, other=%4) -> %5:float32[6]&5", "mul(self=%5, other=2) -> %6:float32[6]&6", "sub(self=%6, other=2, alpha=1)"] => "different"; "cos of twice the angle, less 1")]
    #[test_case("softmax x[t] over=t", "softmax(self=%2, dim=0) -> %4:float32[6]&4", &["mul(self=%4, other=%4) -> %5:float32[6]&5", "sum(self=%5, dim=[0], keepdim=true) -> %6:float32[1]&6", "div(self=%5, other=%6)"] => "looks equal"; "the squares of a softmax")]
    #[test_case("softmax x[t] over=t", "softmax(self=%2, dim=0) -> %4:float32[6]&4", &["mul(self=%4, other=%4)"] => "different"; "the squares without their sum")]
    fn a_number_that_comes_back(line: &str, f: &str, after: &[&str]) -> &'static str {
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!("{head}  chip:e1: {line} → y : {{t:6}} f32 ^  after(chip:ld1)\n  return y\n");
        let run = format!("mul(self=%0, other=0.5) -> %2:float32[6]&2\n{f}\n{} -> %3:float32[6]&3", after.join("\n"));
        said(&system, &["0"], &run.lines().map(|l| format!("aten::{l} @ f.py:1\n")).collect::<String>())
    }

    fn said(system: &str, starts: &[&str], run: &str) -> &'static str {
        said_in("f32", system, starts, run)
    }

    fn said_in(elem: &str, system: &str, starts: &[&str], run: &str) -> &'static str {
        let n = starts.len();
        let logs: Vec<_> = starts.iter().enumerate().map(|(r, k)| {
            let inputs = if n == 1 { "input x %0:float32[6]&0\ninput w %1:float32[6]&1\n".into() } else { format!("input x %0:float32[6,1]&0 at [0,{k}]\ninput w %1:float32[1]&1 at [{k}]\n") };
            let dtype = match elem {
                "bf16" => "bfloat16",
                "f16" => "float16",
                _ => "float32",
            };
            (format!("r{r}"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of {n}
{inputs}{run}result %3 @ f.py:2
finished
"#).replace("float32", dtype))
        }).collect();
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &logs, &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }
}
