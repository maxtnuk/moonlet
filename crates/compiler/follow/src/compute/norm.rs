//! An `rmsnorm` that a run computes in several steps.
//!
//! The system has one line, `rmsnorm x[tok, hidden] over=hidden eps=1e-5`, and PyTorch does
//!
//! ```text
//! a = x.pow(2)                  Squares
//! b = a.mean(-1, keepdim=True)  Mean, over all of hidden
//! c = b + 1e-5                  Mean, with the eps
//! d = torch.rsqrt(c)            InverseRoot
//! y = x * d                     the rmsnorm
//! ```
//!
//! `a` to `d` are no values of the system. What is known of them is a [`Norm`], and only the last operation asks the system for an
//! expression. Anything else that reads one of them is not understood.

use moonlet_same::{Expr, Id};
use crate::cells::number::{Compared, elem, number_of};
use crate::compute::{Computer, Known, Proof, Step};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Squares,
    Mean,
    /// √(mean + eps)
    Root,
    /// 1 / √(mean + eps)
    InverseRoot,
}

/// What a tensor is on the way from `x` to its rmsnorm.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Norm {
    /// Each piece that x is, and the axis that the mean is over, which is not there before the mean.
    x: Vec<(Piece, String)>,
    stage: Stage,
    eps: Option<f64>,
}

impl Computer<'_> {
    /// Whether the system has an rmsnorm of this value.
    fn read_by_norm(&self, of: Id) -> bool {
        self.program.whole.all().iter().any(|e| matches!(e.op.as_str(), "rmsnorm" | "sumsq") && e.reads.contains(&of))
    }

    /// Whether this can be the beginning of an rmsnorm that is written in a way that is not known here, such as `x @ x`.
    pub(crate) fn can_begin_norm(&self, name: &str, reads: &[&Piece]) -> bool {
        matches!(name, "mul" | "matmul" | "add" | "div" | "scale" | "convert") && reads.iter().all(|p| p.of == reads[0].of) && self.read_by_norm(reads[0].of)
    }

    fn norm_before(&self, t: &Tensor) -> Option<Norm> {
        if let Some(step) = (self.step)(t) {
            return if let Step::Norm(s) = step { Some(s) } else { None };
        }
        // the system can have the squares as a value too
        let square = |p: &Piece| {
            let e = &self.program.whole.all()[p.of];
            let of = *e.reads.first().filter(|x| e.op == "mul" && e.reads == [**x, **x])?;
            (p.sums.is_empty() && self.read_by_norm(of)).then(|| (Piece { of, ..p.clone() }, String::new()))
        };
        let x: Vec<(Piece, String)> = self.known(t).ok()?.iter().filter_map(square).collect();
        (!x.is_empty() && matches!(elem(&t.dtype), "f32" | "f64")).then_some(Norm { x, stage: Stage::Squares, eps: None })
    }

    /// The step that this operation makes, if it is one.
    pub(crate) fn norm_step(&self, out: &Tensor) -> Option<Norm> {
        let (own, other) = (self.call.arg("self"), self.call.arg("other"));
        let op = self.op().trim_end_matches('_');
        let plain = |a: &str, n: f64| *self.call.arg(a) == Arg::Number(n);
        let x = own.tensor()?;
        // in a smaller type the squares and the mean are rounded to it, and an rmsnorm is rounded once
        if !matches!(elem(&out.dtype), "f32" | "f64") || x.dtype != out.dtype {
            return None;
        }
        let squares = match op {
            "pow" => plain("exponent", 2.0),
            "square" => true,
            "mul" => other.tensor().is_some_and(|o| o.id == x.id),
            _ => false,
        };
        if squares {
            let mut all = self.known(x).ok()?;
            all.retain(|p| p.sums.is_empty() && self.read_by_norm(p.of));
            return (!all.is_empty()).then(|| Norm { x: all.into_iter().map(|p| (p, String::new())).collect(), stage: Stage::Squares, eps: None });
        }
        let mut s = self.norm_before(x)?;
        s.stage = match (op, s.stage) {
            ("mean", Stage::Squares) => {
                let Arg::List(dims) = self.call.arg("dim") else { return None };
                let [dim] = &dims[..] else { return None };
                if *self.call.arg("keepdim") != Arg::Bool(true) {
                    return None;
                }
                s.x = s.x.into_iter().filter_map(|(p, _)| self.axis(&p, dim.whole()?).map(|a| (p, a))).collect();
                Stage::Mean
            }
            ("add", Stage::Mean) if s.eps.is_none() && plain("alpha", 1.0) => {
                let Arg::Number(eps) = other else { return None };
                s.eps = Some(*eps);
                Stage::Mean
            }
            ("sqrt", Stage::Mean) => Stage::Root,
            ("rsqrt", Stage::Mean) => Stage::InverseRoot,
            ("pow", Stage::Mean) if plain("exponent", 0.5) => Stage::Root,
            ("pow", Stage::Mean) if plain("exponent", -0.5) => Stage::InverseRoot,
            ("reciprocal", Stage::Root) => Stage::InverseRoot,
            ("mul", stage) if plain("other", 1.0) => stage,
            _ => return None,
        };
        (!s.x.is_empty()).then_some(s)
    }

    /// The last operation, if it is one: `x` times or divided by a step that was made from the same cells of the same `x`.
    pub(crate) fn norm_end(&self, out: &Tensor) -> Option<Known> {
        let (a, b) = (self.call.arg("self").tensor()?, self.call.arg("other").tensor()?);
        let (x, step) = match self.op().trim_end_matches('_') {
            "mul" => match (self.norm_before(a), self.norm_before(b)) {
                (Some(s), None) => (b, s),
                (None, Some(s)) => (a, s),
                _ => return None,
            },
            "div" if *self.call.arg("rounding_mode") == Arg::None => (a, self.norm_before(b)?),
            _ => return None,
        };
        let needed = if self.op().starts_with("div") { Stage::Root } else { Stage::InverseRoot };
        if step.stage != needed || a.dtype != b.dtype || out.dtype != x.dtype {
            return None;
        }
        let mine = self.known(x).ok()?;
        let same: Vec<&(Piece, String)> = step.x.iter().filter(|(p, _)| mine.contains(p)).collect();
        let (first, axis) = same.first()?;
        let eps = step.eps.unwrap_or(0.0);
        let all = self.program.whole.all();
        let norms = |p: &Piece, axis: &str| {
            let over = format!("over={axis}");
            let of = p.of;
            all.iter().filter(move |e| e.op == "rmsnorm" && e.reads == [of] && e.elem == elem(&out.dtype) && e.attrs.contains(&over))
        };
        let eps_of = |e: &Expr| number_of(&e.attrs, "eps");
        let mut found = vec![];
        for (p, axis) in &same {
            for e in norms(p, axis).filter(|e| eps_of(e).is_some_and(|n| Compared::of(elem(&out.dtype), n, eps) == Compared::Same)) {
                found.extend(self.program.whole.find(e.clone()).map(|of| Piece { of, ..p.clone() }));
            }
        }
        if !found.is_empty() {
            return Some(Ok(found));
        }
        let near = same.iter().find_map(|(p, axis)| norms(p, axis).find_map(eps_of));
        let but = near.map_or("which the system does not compute".to_string(), |n| format!("and the system has eps={n:?}"));
        let text = format!("rmsnorm of {} over={axis} eps={eps:?}, {but}", self.program.name(first));
        let sure = self.program.understood && near.is_none_or(|n| Compared::of(elem(&out.dtype), n, eps) == Compared::Different);
        Some(Err(self.lost(if near.is_some() { Proof::Off } else { Proof::Missing }.only_if(sure), text)))
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer};
    use moonlet::ops::Instructions;
    use moonlet::System;
    use test_case::test_case;

    const NORM: &str = "load x ← ext → x : {tok:6, hidden:6} f32\n  chip:e1: rmsnorm x[tok, hidden] over=hidden eps=0.1 → y : {tok:6, hidden:6} f32  after(chip:ld1)";

    const TIMES: &str = "load x ← ext → x : {tok:6} f32\n  chip:ld2: load s ← ext → s : {} f32\n  chip:e1: mul x[tok], s[] → y : {tok:6} f32  after(chip:ld1, chip:ld2)";

    const INPUT: &str = "input x %0:float32[6,6]&0 at [0,0]\n";

    const STEPS: &str = "aten::pow(self=%0, exponent=2) -> %1:float32[6,6]&1 @ f.py:1
aten::mean(self=%1, dim=[-1], keepdim=true, dtype=none) -> %2:float32[6,1]&2 @ f.py:2
aten::add(self=%2, other=0.1, alpha=1) -> %3:float32[6,1]&3 @ f.py:3
aten::rsqrt(self=%3) -> %4:float32[6,1]&4 @ f.py:4
";

    /// The answer for one device, with its first finding.
    fn said(lines: &str, log: &str) -> String {
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: {lines}\n  return y\n");
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\n{log}finished\n");
        match follow(&System::parse("s", &system).unwrap(), &[("rank0.log".into(), log)], &Instructions::standard()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::Different(f) => format!("different: {}", f[0]),
            Answer::LooksEqual(f) => format!("looks equal: {}", f[0]),
            Answer::Unclear(f) => format!("unclear: {}", f[0]),
        }
    }

    fn in_bf16(text: &str) -> String {
        text.replace("float32", "bfloat16").replace(" f32", " bf16")
    }

    #[test_case("aten::mul(self=%0, other=%4) -> %5:float32[6,6]&5 @ f.py:5\n" => "matches"; "all steps")]
    #[test_case("aten::mul(self=%4, other=%0) -> %5:float32[6,6]&5 @ f.py:5\n" => "matches"; "the other order")]
    #[test_case("aten::t(self=%0) -> %6:float32[6,6]&0 @ f.py:5\naten::mul(self=%6, other=%4) -> %5:float32[6,6]&5 @ f.py:5\n" => "different"; "by the rows of another dimension")]
    #[test_case("aten::div(self=%0, other=%4, rounding_mode=none) -> %5:float32[6,6]&5 @ f.py:5\n" => "different"; "divided by the inverse")]
    fn the_last_step(last: &str) -> String {
        said(NORM, &format!("{INPUT}{STEPS}{last}result %5 @ f.py:6\n")).split(':').next().unwrap().into()
    }

    /// Each step would be rounded to 8 bits, and the line of the system is rounded once.
    #[test]
    fn steps_in_a_small_type() {
        let last = "aten::mul(self=%0, other=%4) -> %5:float32[6,6]&5 @ f.py:5\nresult %5 @ f.py:6\n";
        assert!(said(&in_bf16(NORM), &in_bf16(&format!("{INPUT}{STEPS}{last}"))).starts_with("unclear: "));
    }

    #[test]
    fn squares_in_a_way_that_is_not_known() {
        let log = format!("{INPUT}aten::mm(self=%0, mat2=%0) -> %5:float32[6,6]&5 @ f.py:1\nresult %5 @ f.py:6\n");
        assert!(said(NORM, &log).starts_with("different: rank 0, f.py:6: cell ["));
        assert!(said(&NORM.replace("rmsnorm x[tok, hidden] over=hidden eps=0.1", "silu x[tok, hidden]"), &log).starts_with("different: "));
    }

    /// The system can load a number that the program writes in its text.
    #[test_case(TIMES, "unclear: "; "a number that is loaded")]
    #[test_case(&TIMES.replace("{}", "{tok:6}").replace("s[]", "s[tok]"), "different: "; "no number")]
    fn a_number_in_the_text(system: &str, want: &str) {
        let log = "input x %0:float32[6]&0 at [0]\naten::mul(self=%0, other=0.5) -> %5:float32[6]&5 @ f.py:1\nresult %5 @ f.py:6\n";
        let said = said(system, log);
        assert!(said.starts_with(want), "{said}");
    }
}
