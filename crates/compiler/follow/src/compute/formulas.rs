//! Operations of PyTorch for which a system has a formula of several lines.
//!
//! ```text
//! y = sigmoid(x)       a = scale x by=0      b = exp a      c = scale x by=-1      d = exp c      e = offset d by=1      y = div b, e
//! y = softplus(x)      a = clamp_min x by=0     b = minimum x, -x      c = exp b      d = offset c by=1      e = log d      y = add a, e
//! ```
//!
//! The lines are looked for one after the other, as if the run had done them, and the last one is the result. There are other formulas for the
//! same, so nothing is sure if a line is not there. Whether the cells are equal can still be computed.

use crate::cells::number::elem;
use crate::compute::{Computer, Known, Lost};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::system::chains::{Linear, moves};

impl Computer<'_> {
    pub(super) fn formula(&self, op: &str, out: &Tensor) -> Known {
        // it says more why the operand is not known
        let Some(x) = self.call.arg("self").tensor().and_then(|x| self.chain(x)).filter(|x| !x.is_empty()) else {
            return self.read("self").and(Err(self.unknown("")));
        };
        if !moves(elem(&out.dtype)) {
            return Err(self.unknown(" for this element type"));
        }
        let made = match op {
            "sigmoid" => self.sigmoid(&x, out),
            _ => self.softplus(&x, out)?,
        };
        made.map_err(|_| Lost { way: true, ..self.lost(false, format!("{op} of {}, of which the system does not have the formula that is known here", self.program.name(&x[0].0))) })
    }

    fn sigmoid(&self, x: &[(Piece, Linear)], out: &Tensor) -> Known {
        let above = self.exp_of(self.zeros(x, out)?, out)?;
        let below = self.exp_of(self.times(x, -1.0, out)?, out)?;
        self.elementwise("div", above, self.plus_one(&below, out)?, out)
    }

    /// PyTorch gives x itself for x · beta > threshold. With the usual numbers this is off by 2e-9 at most, and only f64 has that digit next to 20.
    fn softplus(&self, x: &[(Piece, Linear)], out: &Tensor) -> Result<Known, Lost> {
        let usual = *self.call.arg("beta") == Arg::Number(1.0) && *self.call.arg("threshold") == Arg::Number(20.0);
        if !usual || elem(&out.dtype) == "f64" {
            return Err(self.unknown(" with these numbers, or in f64"));
        }
        let made = || {
            let own = self.times(x, 1.0, out)?;
            let large = self.clamped(&own, &[("clamp_min", 0.0)], out)?;
            let small = self.elementwise("minimum", own, self.times(x, -1.0, out)?, out)?;
            let sum = self.plus_one(&self.exp_of(small, out)?, out)?;
            self.elementwise("add", large, self.program.alike(self.unary_of("log", &sum, out, None)?), out)
        };
        Ok(made())
    }

    fn exp_of(&self, x: Vec<Piece>, out: &Tensor) -> Known {
        Ok(self.program.alike(self.unary_of("exp", &x, out, None)?))
    }

    fn times(&self, x: &[(Piece, Linear)], by: f64, out: &Tensor) -> Known {
        Ok(self.program.alike(self.numbered(x.iter().map(|(p, l)| (p.clone(), l.scaled(by))).collect(), out)?))
    }

    /// The values that are 0 times this. How exact other factors were does not matter then.
    fn zeros(&self, x: &[(Piece, Linear)], out: &Tensor) -> Known {
        let (program, elem) = (self.program, elem(&out.dtype));
        let zero = |(p, _): &(Piece, Linear)| {
            let all = program.chains.with(p.of).filter(|(of, own)| (own.by, own.plus) == (0.0, 0.0) && program.whole.all()[*of].elem == elem);
            all.map(|(of, _)| Piece { of, ..p.clone() }).collect::<Vec<_>>()
        };
        let found: Vec<Piece> = x.iter().flat_map(zero).collect();
        if found.is_empty() { Err(self.unknown("")) } else { Ok(program.alike(found)) }
    }

    fn plus_one(&self, x: &[Piece], out: &Tensor) -> Known {
        // a term of a sum would get it on every rank
        let whole = self.chains(x).into_iter().filter(|(p, _)| p.sums.is_empty());
        Ok(self.program.alike(self.numbered(whole.map(|(p, l)| (p, l.offset(1.0))).collect(), out)?))
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer};
    use test_case::test_case;

    const SIGMOID: &str = "scale x[t] by=0 → a; exp a[t] → b; scale x[t] by=-1 → c; exp c[t] → d; offset d[t] by=1 → e; div b[t], e[t] → y";
    const SOFTPLUS: &str = "clamp_min x[t] by=0 → a; scale x[t] by=-1 → b; minimum x[t], b[t] → c; exp c[t] → d; offset d[t] by=1 → e; log e[t] → f; add a[t], f[t] → y";
    const OF_HALF: &str = "scale x[t] by=0.5 → h; scale h[t] by=0 → a; exp a[t] → b; scale h[t] by=-1 → c; exp c[t] → d; offset d[t] by=1 → e; div b[t], e[t] → y";

    /// One device: the lines of the system, and those of the run between the input %0 and the result %9.
    #[test_case(SIGMOID, "f32", "sigmoid(self=%0) -> %9" => "matches"; "sigmoid")]
    #[test_case(SIGMOID, "f32", "neg(self=%0) -> %1; sigmoid(self=%1) -> %9" => "different"; "sigmoid of the negative")]
    #[test_case(SIGMOID, "f32", "neg(self=%0) -> %1; sigmoid(self=%1) -> %2; rsub(self=%2, other=1, alpha=1) -> %9" => "unclear"; "one minus that is the same function, and loses digits")]
    #[test_case(SIGMOID, "f32", "softplus(self=%0, beta=1, threshold=20) -> %9" => "different"; "softplus for sigmoid")]
    #[test_case(OF_HALF, "f32", "mul(self=%0, other=0.5) -> %1; sigmoid(self=%1) -> %9" => "matches"; "sigmoid of a half")]
    #[test_case(OF_HALF, "f32", "sigmoid(self=%0) -> %9" => "different"; "sigmoid without the factor")]
    #[test_case(SIGMOID, "f32", "mul(self=%0, other=0.5) -> %1; sigmoid(self=%1) -> %9" => "different"; "sigmoid with a factor too many")]
    #[test_case(SOFTPLUS, "f32", "softplus(self=%0, beta=1, threshold=20) -> %9" => "matches"; "softplus")]
    #[test_case(SOFTPLUS, "f64", "softplus(self=%0, beta=1, threshold=20) -> %9" => "looks equal"; "softplus in f64, which has digits that PyTorch leaves out")]
    #[test_case(SOFTPLUS, "f32", "softplus(self=%0, beta=2, threshold=20) -> %9" => "unclear"; "softplus with another beta")]
    #[test_case(SOFTPLUS, "f32", "neg(self=%0) -> %1; softplus(self=%1, beta=1, threshold=20) -> %9" => "different"; "softplus of the negative")]
    #[test_case(SOFTPLUS, "f32", "sigmoid(self=%0) -> %9" => "different"; "sigmoid for softplus")]
    fn one_operation(lines: &str, elem: &str, run: &str) -> &'static str {
        let mut text = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{t:6}} {elem}\n");
        for (k, l) in lines.split("; ").enumerate() {
            text += &format!("  chip:e{}: {l} : {{t:6}} {elem}  after({})\n", k + 1, if k == 0 { "chip:ld1".into() } else { format!("chip:e{k}") });
        }
        let system = moonlet::System::parse("f", &(text + "  return y\n")).unwrap();
        let float = if elem == "f64" { "float64" } else { "float32" };
        let steps: String = run.split("; ").map(|l| {
            let id = l.rsplit('%').next().unwrap();
            format!("aten::{l}:{float}[6]&{id} @ f.py:1\n")
        }).collect();
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:{float}[6]&0 at [0]\n{steps}result %9 @ f.py:2\nfinished\n");
        match follow(&system, &[("rank0.log".into(), log)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }
}
