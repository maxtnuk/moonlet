//! Whether a tensor that is no value of the system can still be one, written in another way.
//!
//! `(x · 0.3) ⊙ w` and `(x ⊙ w) · 0.3` are the same, and `x ⊙ w · 0.4` is not. To tell, every input gets a few random numbers, and both sides are
//! computed with them, as if each tensor had only these cells:
//!
//! ```text
//! x = 0.7, w = -1.2      the system reads x ⊙ w · 0.3 = -0.252 in a softmax
//!                        the run  reads (x · 0.3) ⊙ w = -0.252: it can be the same, so nothing is said for sure
//!                        the run  reads  x ⊙ w · 0.4  = -0.336: no other way to write it gives that
//! ```
//!
//! If the numbers are equal, that proves nothing. If they are not, the run computes something else, as long as the tensor has all cells of its
//! axes: `a₁ @ b₁ + a₂ @ b₂` of two halves is `a @ b`, and here twice as much. So nothing is computed for a part that the program took, for a
//! sum of which a rank has only a part, and for a sum over an axis that no `matmul` of the system is over.
//!
//! These numbers do not show which cells a mask hides, the order of cells, and angles that only differ in where they are used. Where the system has
//! a `sum`, an `amax` or a `topk`, or takes the root of a number that is negative here, they say nothing for sure of what is computed with it.

use moonlet_same::{Expr, Id};
use std::collections::BTreeSet;
use crate::cells::number::elem;
use crate::compute::{Computer, Lost, Proof, Step};
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::system::Program;
use crate::system::chains::Reader;
use crate::system::points::{CELLS, Point, computed, near, read};

#[derive(Debug, Clone, Default)]
struct Along {
    n: usize,
    /// The axes that it is all of. Several answers, because a system can have several names for them, and none for copies of cells, a part
    /// of an axis, and numbers that the program made.
    axes: BTreeSet<Vec<String>>,
}

impl Along {
    fn of(n: usize) -> Along {
        Along { n, ..Default::default() }
    }

    fn and(&self, other: &Along) -> Along {
        Along { n: self.n.max(other.n), axes: self.axes.union(&other.axes).cloned().collect() }
    }

    /// The dimensions after a view: those that stay as they are, and others of which nothing is known.
    fn viewed(dims: &[Along], shape: &[usize]) -> Vec<Along> {
        // a dimension stays if as many cells are after it, and it has as many
        let after = |all: &[usize], k: usize| all[k + 1..].iter().product::<usize>();
        let own: Vec<usize> = dims.iter().map(|d| d.n).collect();
        shape.iter().enumerate().map(|(k, n)| {
            let same = dims.iter().enumerate().find(|(j, d)| d.n == *n && after(&own, *j) == after(shape, k));
            same.map_or(Along::of(*n), |(_, d)| d.clone())
        }).collect()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Other {
    at: Point,
    /// Whether the type changed on the way. That rounds, which these numbers do not show.
    converted: bool,
    dims: Vec<Along>,
    /// The operation that made something that the system does not have in any way. None as long as this can be a value of the system.
    first: Option<Lost>,
    /// Why this is not known. This is sure if the operation is none of the system, as long as nothing after it makes a value of the system.
    why: Lost,
}

impl Other {
    pub(crate) fn lost(&self, program: &Program, reader: Reader) -> Lost {
        let there: Vec<Id> = match reader {
            Reader::Line(op @ ("softmax" | "silu")) => program.whole.all().iter().filter(|e| e.op == op).map(|e| e.reads[0]).collect(),
            Reader::Result(id) => vec![id],
            Reader::Exchange(moves) => program.exchanges.iter().filter(|x| x.moves.alike(moves)).map(|x| x.of).collect(),
            _ => vec![],
        };
        let op = if let Reader::Line(op) = reader { op } else { "" };
        let same = |id: &Id| program.points[*id].map(|p| near(&read(op, p), &read(op, self.at)));
        if !self.converted && there.iter().any(|id| same(id) == Some(true)) {
            return Lost { proof: Proof::Open, ..self.why.clone() };
        }
        // a factor can still come after an exchange, so another number there is not sure to be wrong
        let last = !matches!(reader, Reader::Exchange(_)) && !there.is_empty() && there.iter().all(|id| same(id) == Some(false));
        let proof = self.why.proof.max(Proof::Off.only_if(last && program.understood && !program.has_numbers));
        Lost { proof, way: self.why.way, ..self.first.clone().filter(|_| proof > Proof::Open).unwrap_or_else(|| self.why.clone()) }
    }
}

struct Operand {
    at: Point,
    dims: Vec<Along>,
    converted: bool,
    first: Option<Lost>,
    why: Option<Lost>,
}

impl Operand {
    fn number(n: f64) -> Operand {
        Operand { at: [n; CELLS], dims: vec![], converted: false, first: None, why: None }
    }

    /// The dimension `k`, counted from the last one.
    fn along(&self, k: usize) -> Along {
        self.dims.len().checked_sub(k + 1).map_or(Along::of(1), |j| self.dims[j].clone())
    }
}

impl Computer<'_> {
    fn operand(&self, t: &Tensor) -> Option<Operand> {
        if let Some(cells) = self.cells(t) {
            return Some(Operand { dims: t.shape.iter().map(|n| Along::of(*n)).collect(), ..Operand::number(cells.last()?) });
        }
        match (self.step)(t) {
            Some(Step::Other(o)) => Some(Operand { at: o.at, dims: o.dims, converted: o.converted, first: o.first, why: Some(o.why) }),
            Some(Step::Numbers(n)) => {
                let all: Vec<Piece> = n.all.iter().map(|(p, _)| p.clone()).collect();
                let at = n.all.iter().find_map(|(p, l)| Some(self.at(p)?.map(|v| v * l.by + l.plus)))?;
                let why = n.lost(self.program, Reader::Other);
                Some(Operand { at, dims: self.along(&all), converted: false, first: self.first(&at, elem(&t.dtype), &why), why: Some(why) })
            }
            Some(_) => None,
            None => {
                let all = self.known(t).ok()?;
                Some(Operand { at: all.iter().find_map(|p| self.at(p))?, dims: self.along(&all), converted: false, first: None, why: None })
            }
        }
    }

    /// The numbers of a piece, if it is all that the rank has of a value, and not a part that the program took.
    fn at(&self, p: &Piece) -> Option<Point> {
        let own = p.sums.is_empty() && p.fixed.iter().all(|(d, k)| self.program.own[self.rank].get(d) == Some(k));
        self.program.points[p.of].filter(|_| own)
    }

    fn along(&self, all: &[Piece]) -> Vec<Along> {
        (0..all[0].dims.len()).map(|k| {
            let mut a = Along::of(all[0].shape()[k]);
            for p in all {
                let axes = self.program.axes(p.of);
                let whole = |d: &Digit| d.inner == 1 && axes.contains(&(d.axis.as_str(), d.count));
                if !p.dims[k].is_empty() && p.dims[k].iter().all(whole) {
                    let mut names: Vec<String> = p.dims[k].iter().map(|d| d.axis.clone()).collect();
                    names.sort_unstable();
                    a.axes.insert(names);
                }
            }
            a
        }).collect()
    }

    /// `why`, if no value of the system in this type is this at the point.
    fn first(&self, at: &Point, elem: &str, why: &Lost) -> Option<Lost> {
        let own = self.program.whole.all().iter().enumerate().filter(|(_, e)| e.elem == elem);
        own.map(|(id, _)| id).all(|id| !self.program.blind[id] && self.program.points[id].is_none_or(|p| !near(&p, at))).then(|| why.clone())
    }

    /// `why` says why it is no value of the system.
    pub(crate) fn other(&self, out: &Tensor, why: &Lost) -> Option<Other> {
        let arg = |a: &str| self.call.arg(a);
        let one = Arg::Number(1.0);
        let op = self.op().trim_end_matches('_');
        let get = |a: &str| match arg(a) {
            Arg::Tensor { tensor, .. } => self.operand(tensor),
            Arg::Number(n) => Some(Operand::number(*n)),
            _ => None,
        };
        let same = |t: &str| arg(t).tensor().is_some_and(|x| x.dtype == out.dtype);
        let (name, x, y) = match op {
            "mul" => ("mul", get("self")?, get("other")?),
            "div" if *arg("rounding_mode") == Arg::None => ("div", get("self")?, get("other")?),
            "add" | "sub" if *arg("alpha") == one => (op, get("self")?, get("other")?),
            "rsub" if *arg("alpha") == one => ("sub", get("other")?, get("self")?),
            "neg" => ("mul", get("self")?, Operand::number(-1.0)),
            "mm" | "bmm" => ("matmul", get("self")?, get("mat2")?),
            "maximum" | "minimum" => (op, get("self")?, get("other")?),
            "relu" | "clamp" | "clamp_min" | "clamp_max" => {
                let bound = |a: &str, without: f64| match arg(a) {
                    Arg::Number(n) => Some(*n),
                    Arg::None => Some(without),
                    _ => None,
                };
                let (low, high) = if op == "relu" { (0.0, f64::INFINITY) } else { (bound("min", f64::NEG_INFINITY)?, bound("max", f64::INFINITY)?) };
                let x = get("self")?;
                ("mul", Operand { at: x.at.map(|v| v.max(low).min(high)), ..x }, Operand::number(1.0))
            }
            // which cells it hides is not compared here. If an input says it, the system can do the same with a sum, `x + log(m)`
            "masked_fill" if self.number("value") == Some(f64::NEG_INFINITY) && arg("mask").tensor().is_some_and(|m| self.cells(m).is_some()) => ("mul", get("self")?, Operand::number(1.0)),
            "square" => ("mul", get("self")?, get("self")?),
            "pow" if *arg("exponent") == Arg::Number(2.0) => ("mul", get("self")?, get("self")?),
            "pow" if *arg("exponent") == Arg::Number(0.5) => ("sqrt", get("self")?, Operand::number(1.0)),
            "exp" | "log" | "erf" | "cos" | "sin" | "sqrt" => (op, get("self")?, Operand::number(1.0)),
            "_to_copy" if out.dtype.contains("float") => ("convert", get("self")?, Operand::number(1.0)),
            "expand" | "transpose" | "t" | "permute" | "view" | "_unsafe_view" | "reshape" | "clone" | "unsqueeze" | "squeeze" | "contiguous" | "detach" | "alias" if same("self") => {
                let x = get("self")?;
                let n = x.dims.len();
                let dim = |a: &str| arg(a).whole().map(|d| d.rem_euclid(n.max(1) as i64) as usize);
                let mut dims = x.dims.clone();
                match op {
                    "expand" => dims = (0..out.shape.len()).rev().map(|k| {
                        let (d, n) = (x.along(k), out.shape[out.shape.len() - 1 - k]);
                        if d.n == n { d } else { Along::of(n) }
                    }).collect(),
                    "t" => dims.reverse(),
                    "transpose" => dims.swap(dim("dim0")?, dim("dim1")?),
                    "permute" => {
                        let Arg::List(order) = arg("dims") else { return None };
                        dims = order.iter().map(|d| Some(x.dims[d.whole()?.rem_euclid(n as i64) as usize].clone())).collect::<Option<_>>()?;
                    }
                    _ => dims = Along::viewed(&x.dims, &out.shape),
                }
                return Some(Other { at: x.at, converted: x.converted, dims, first: x.first, why: x.why.unwrap_or_else(|| why.clone()) });
            }
            _ => return None,
        };
        let n = out.shape.len();
        let mut over = false;
        let dims: Vec<Along> = if name == "matmul" {
            let (l, r) = (x.along(0), y.along(1));
            let axes = l.axes.iter().find(|a| r.axes.contains(*a) && self.is_summed(a))?;
            over = axes.iter().any(|a| self.program.halves.contains_key(a));
            (0..n).map(|k| match n - 1 - k {
                0 => y.along(0),
                1 => x.along(1),
                k => x.along(k).and(&y.along(k)),
            }).collect()
        } else {
            (0..n).rev().map(|k| x.along(k).and(&y.along(k))).collect()
        };
        let at = computed(name, &[], x.at, Some(y.at), over)?;
        let converted = x.converted || y.converted || name == "convert";
        let known = x.why.is_none() && y.why.is_none();
        let mut own = match (x.why, y.why) {
            (Some(a), Some(b)) => if b.proof > a.proof { b } else { a },
            (a, b) => a.or(b).unwrap_or_else(|| why.clone()),
        };
        // if the system has the result, the steps before it were only another way to write it
        let elem = elem(&out.dtype);
        let first = self.first(&at, elem, why).and_then(|_| x.first.or(y.first)).or_else(|| {
            let here = if known { why.clone() } else { self.lost(false, format!("{}, whose result the plan does not have in any way", self.op())) };
            self.first(&at, elem, &here)
        });
        own.proof = own.proof.only_if(converted || first.is_some());
        Some(Other { at, converted, dims, first, why: own })
    }

    /// Whether a `matmul` of the system is over just these axes.
    fn is_summed(&self, axes: &[String]) -> bool {
        let over = |e: &Expr| {
            let mut own = e.attrs.clone();
            own.sort_unstable();
            e.op == "matmul" && own == axes
        };
        self.program.whole.all().iter().any(over)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;
    

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:3, k:4} f32 ^
  chip:ld2: load w ← ext → w : {h:4, k:4} f32 ^
  chip:e1: matmul x[t, k], w[h, k] contract=k → a : {t:3, h:4} f32 ^  after(chip:ld1, chip:ld2)
  chip:e2: scale a[t, h] by=0.5 → b : {t:3, h:4} f32 ^  after(chip:e1)
  chip:e3: softmax b[t, h] over=h → c : {t:3, h:4} f32 ^  after(chip:e2)
  return c
";

    const T: &str = "aten::t(self=%1) -> %2:float32[4,4]&1 @ f.py:1\n";

    const SOFTMAX: &str = "aten::softmax(self=%9, dim=-1) -> %10:float32[3,4]&10 @ f.py:9\n";

    /// Each line is an operation. %0 is x, %1 is w, %2 is w with its dimensions exchanged, and %9 goes into the softmax.
    #[test_case(&["mm(self=%0, mat2=%2) -> %3:float32[3,4]&3", "div(self=%3, other=2) -> %9:float32[3,4]&9"] => "matches"; "as in the system")]
    #[test_case(&["mul(self=%0, other=0.25) -> %3:float32[3,4]&3", "mm(self=%3, mat2=%2) -> %4:float32[3,4]&4", "mul(self=%4, other=2) -> %9:float32[3,4]&9"] => "matches"; "a number in two places")]
    #[test_case(&["mul(self=%0, other=0.25) -> %3:float32[3,4]&3", "mm(self=%3, mat2=%2) -> %9:float32[3,4]&9"] => "different"; "half of it")]
    #[test_case(&["mul(self=%0, other=0.5000001) -> %3:float32[3,4]&3", "mm(self=%3, mat2=%2) -> %9:float32[3,4]&9"] => "unclear"; "another digit")]
    #[test_case(&["mul(self=%0, other=0.5) -> %3:float32[3,4]&3", "mm(self=%3, mat2=%2) -> %4:float32[3,4]&4", "add(self=%4, other=7, alpha=1) -> %9:float32[3,4]&9"] => "unclear"; "a number that a softmax does not see")]
    #[test_case(&["mul(self=%0, other=0.5) -> %3:float32[3,4]&3", "mm(self=%3, mat2=%2) -> %4:float32[3,4]&4", "add(self=%4, other=%0, alpha=1) -> %9:float32[3,4]&9"] => "different"; "something added")]
    #[test_case(&["split(self=%0, split_size=2, dim=-1) -> [%3:float32[3,2]&0, %4:float32[3,2]&0]", "split(self=%2, split_size=2, dim=0) -> [%5:float32[2,4]&1, %6:float32[2,4]&1]", "mul(self=%3, other=0.5) -> %7:float32[3,2]&7", "mul(self=%4, other=0.5) -> %8:float32[3,2]&8", "mm(self=%7, mat2=%5) -> %11:float32[3,4]&11", "mm(self=%8, mat2=%6) -> %12:float32[3,4]&12", "add(self=%11, other=%12, alpha=1) -> %9:float32[3,4]&9"] => "unclear"; "two halves of the sum")]
    #[test_case(&["mul(self=%0, other=0.5) -> %3:float32[3,4]&3", "_to_copy(self=%3, dtype=?dtype) -> %4:float64[3,4]&4", "_to_copy(self=%2, dtype=?dtype) -> %5:float64[4,4]&5", "mm(self=%4, mat2=%5) -> %6:float64[3,4]&6", "_to_copy(self=%6, dtype=?dtype) -> %9:float32[3,4]&9"] => "unclear"; "computed in another type")]
    #[test_case(&["mul(self=%0, other=%0) -> %3:float32[3,4]&3", "div(self=%3, other=%0) -> %4:float32[3,4]&4", "abs(self=%2) -> %5:float32[4,4]&5", "mm(self=%4, mat2=%5) -> %9:float32[3,4]&9"] => "different"; "a value of the system, and then something unknown")]
    fn ways(lines: &[&str]) -> &'static str {
        let ops: String = lines.iter().map(|l| format!("aten::{l} @ f.py:2\n")).collect();
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,4]&0\ninput w %1:float32[4,4]&1 at [0,0]\n{T}{ops}{SOFTMAX}result %10 @ f.py:10\nfinished\n");
        answer(SYSTEM, log)
    }

    fn dims(all: &[usize]) -> Vec<Along> {
        all.iter().enumerate().map(|(k, n)| Along { n: *n, axes: [vec![format!("{k}")]].into() }).collect()
    }

    /// For each new dimension the number of the old one that it is.
    #[test_case(&[2, 3], &[2, 1, 3] => vec!["0", "", "1"]; "a new dimension")]
    #[test_case(&[2, 3], &[6] => vec![""]; "two together")]
    #[test_case(&[2, 3, 4], &[6, 4] => vec!["", "2"]; "one that stays")]
    #[test_case(&[6], &[3, 2] => vec!["", ""]; "one taken apart")]
    #[test_case(&[2, 3], &[3, 2] => vec!["", ""]; "other sizes")]
    fn views(from: &[usize], to: &[usize]) -> Vec<&'static str> {
        let names = ["0", "1", "2"];
        Along::viewed(&dims(from), to).iter().map(|d| d.axes.first().map_or("", |a| names[a[0].parse::<usize>().unwrap()])).collect()
    }

    fn answer(system: &str, log: String) -> &'static str {
        match crate::follow(&moonlet::System::parse("s", system).unwrap(), &[("r".into(), log)], &moonlet::ops::known()).unwrap() {
            crate::Answer::Matches(_) | crate::Answer::MatchesIf(..) => "matches",
            crate::Answer::Different(_) => "different",
            crate::Answer::LooksEqual(_) => "looks equal",
            crate::Answer::Unclear(_) => "unclear",
        }
    }

    /// `x`, `w` and `u` are `{t:6}`, and `n` is `{}`, which is only there if it is read. `made` is what the system does, up to `y`.
    fn rewritten(made: &str, run: &[&str]) -> &'static str {
        // a loaded number can be one in the text of the run, so that less is sure
        let (number, after) = if made.contains("n[]") { ("  chip:ld4: load n ← ext → n : {} f32 ^\n", ", chip:ld4") } else { ("", "") };
        let made: String = made.lines().enumerate().map(|(k, l)| format!("  chip:e{k}: {}  after(chip:ld1, chip:ld2, chip:ld3{after}{})\n", l.trim(), if k > 0 { format!(", chip:e{}", k - 1) } else { String::new() })).collect();
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram
  chip:ld1: load x ← ext → x : {{t:6}} f32 ^\n  chip:ld2: load w ← ext → w : {{t:6}} f32 ^\n  chip:ld3: load u ← ext → u : {{t:6}} f32 ^\n{number}{made}  return y\n");
        let ops: String = run.iter().map(|l| format!("aten::{l} @ f.py:2\n")).collect();
        answer(&system, format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[6]&0\ninput w %1:float32[6]&1\ninput u %2:float32[6]&2\n{}{ops}result %9 @ f.py:3\nfinished\n", if number.is_empty() { "" } else { "input n %8:float32[]&8\n" }))
    }

    /// Each is the same formula written in another way, which is no mistake.
    #[test_case("maximum x[t], w[t] → a : {t:6} f32 ^\nscale a[t] by=0.5 → y : {t:6} f32 ^", &["mul(self=%0, other=0.5) -> %3:float32[6]&3", "mul(self=%1, other=0.5) -> %4:float32[6]&4", "maximum(self=%3, other=%4) -> %9:float32[6]&9"] => "matches"; "a factor in a maximum")]
    #[test_case("maximum x[t], w[t] → a : {t:6} f32 ^\nadd a[t], u[t] → y : {t:6} f32 ^", &["add(self=%0, other=%2, alpha=1) -> %3:float32[6]&3", "add(self=%1, other=%2, alpha=1) -> %4:float32[6]&4", "maximum(self=%3, other=%4) -> %9:float32[6]&9"] => "looks equal"; "a sum in a maximum")]
    #[test_case("maximum x[t], w[t] → a : {t:6} f32 ^\nminimum a[t], u[t] → y : {t:6} f32 ^", &["minimum(self=%0, other=%2) -> %3:float32[6]&3", "minimum(self=%1, other=%2) -> %4:float32[6]&4", "maximum(self=%3, other=%4) -> %9:float32[6]&9"] => "looks equal"; "a minimum in a maximum")]
    #[test_case("scale x[t] by=2 → a : {t:6} f32 ^\nclamp_min a[t] by=1 → y : {t:6} f32 ^", &["clamp_min(self=%0, min=0.5) -> %3:float32[6]&3", "mul(self=%3, other=2) -> %9:float32[6]&9"] => "matches"; "a bound before the factor")]
    #[test_case("clamp_min x[t] by=0 → a : {t:6} f32 ^\nclamp_max a[t] by=1 → y : {t:6} f32 ^", &["clamp_max(self=%0, max=1) -> %3:float32[6]&3", "clamp_min(self=%3, min=0) -> %9:float32[6]&9"] => "looks equal"; "two bounds in another order")]
    #[test_case("mul x[t], w[t] → a : {t:6} f32 ^\nsqrt a[t] → y : {t:6} f32 ^", &["sqrt(self=%0) -> %3:float32[6]&3", "sqrt(self=%1) -> %4:float32[6]&4", "mul(self=%3, other=%4) -> %9:float32[6]&9"] => "unclear"; "a root of each factor")]
    #[test_case("mul x[t], w[t] → a : {t:6} f32 ^\nsqrt a[t] → b : {t:6} f32 ^\nadd b[t], u[t] → y : {t:6} f32 ^", &["mul(self=%0, other=%2) -> %3:float32[6]&3", "mul(self=%3, other=%1) -> %4:float32[6]&4", "div(self=%4, other=%2) -> %5:float32[6]&5", "sqrt(self=%5) -> %6:float32[6]&6", "add(self=%6, other=%2, alpha=1) -> %9:float32[6]&9"] => "unclear"; "another way to the operand of a root")]
    #[test_case("sqrt x[t] → a : {t:6} f32 ^\nmul a[t], w[t] → b : {t:6} f32 ^\nmul b[t], u[t] → y : {t:6} f32 ^", &["mul(self=%1, other=%2) -> %3:float32[6]&3", "sqrt(self=%0) -> %4:float32[6]&4", "mul(self=%3, other=%4) -> %9:float32[6]&9"] => "unclear"; "factors of a root in another order")]
    #[test_case("sqrt x[t] → a : {t:6} f32 ^\nmul a[t], w[t] → b : {t:6} f32 ^\nmul b[t], u[t] → y : {t:6} f32 ^", &["sqrt(self=%0) -> %4:float32[6]&4", "mul(self=%4, other=%2) -> %3:float32[6]&3", "mul(self=%3, other=%1) -> %9:float32[6]&9"] => "unclear"; "a root times the last factor")]
    #[test_case("mul x[t], n[] → a : {t:6} f32 ^\nsum a[t] over=t → y : {} f32 ^", &["sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:float32[]&3", "mul(self=%3, other=%8) -> %9:float32[]&9"] => "looks equal"; "a factor after a sum")]
    #[test_case("sum x[t] over=t → a : {} f32 ^\nmul a[], n[] → y : {} f32 ^", &["mul(self=%0, other=%8) -> %3:float32[6]&3", "sum(self=%3, dim=[0], keepdim=false, dtype=none) -> %9:float32[]&9"] => "looks equal"; "a factor before a sum")]
    #[test_case("scale x[t] by=2 → a : {t:6} f32 ^\namax a[t] over=t → y : {} f32 ^", &["amax(self=%0, dim=[0], keepdim=false) -> %3:float32[]&3", "mul(self=%3, other=2) -> %9:float32[]&9"] => "looks equal"; "a factor after the largest")]
    #[test_case("amax x[t] over=t → a : {} f32 ^\nmul a[], n[] → y : {} f32 ^", &["mul(self=%0, other=%8) -> %3:float32[6]&3", "amax(self=%3, dim=[0], keepdim=false) -> %9:float32[]&9"] => "looks equal"; "a factor before the largest")]
    #[test_case("amax x[t] over=t → y : {} f32 ^", &["topk(self=%0, k=1, dim=0, largest=true, sorted=true) -> [%3:float32[1]&3, %4:int64[1]&4]", "select(self=%3, dim=0, index=0) -> %9:float32[]&3"] => "looks equal"; "the first of the largest")]
    #[test_case("topk x[t] over=t k=q:1 → a : {q:1} f32 ^, i : {q:1} i32 ^\nselect a[q] axis=q index=0 → y : {} f32 ^", &["amax(self=%0, dim=[0], keepdim=false) -> %9:float32[]&9"] => "looks equal"; "the largest for the first of them")]
    #[test_case("scale x[t] by=2 → a : {t:6} f32 ^\ntopk a[t] over=t k=q:2 → y : {q:2} f32 ^, i : {q:2} i32 ^", &["topk(self=%0, k=2, dim=0, largest=true, sorted=true) -> [%3:float32[2]&3, %4:int64[2]&4]", "mul(self=%3, other=2) -> %9:float32[2]&9"] => "looks equal"; "a factor after the two largest")]
    #[test_case("topk x[t] over=t k=q:3 → a : {q:3} f32 ^, i : {q:3} i32 ^\nmul a[q], n[] → y : {q:3} f32 ^", &["mul(self=%0, other=%8) -> %3:float32[6]&3", "topk(self=%3, k=3, dim=0, largest=true, sorted=true) -> [%9:float32[3]&9, %4:int64[3]&4]"] => "looks equal"; "a factor before the three largest")]
    #[test_case("clamp_min x[t] by=-inf → a : {t:6} f32 ^\nmul a[t], w[t] → y : {t:6} f32 ^", &["mul(self=%0, other=%1) -> %9:float32[6]&9"] => "looks equal"; "without a lower bound that is minus infinity")]
    #[test_case("clamp_max x[t] by=inf → a : {t:6} f32 ^\nsoftmax a[t] over=t → y : {t:6} f32 ^", &["_softmax(self=%0, dim=0, half_to_float=false) -> %9:float32[6]&9"] => "looks equal"; "without an upper bound that is infinite")]
    #[test_case("clamp_max x[t] by=inf → a : {t:6} f32 ^\nclamp_min a[t] by=0 → y : {t:6} f32 ^", &["relu(self=%0) -> %9:float32[6]&9"] => "looks equal"; "one bound for two")]
    #[test_case("clamp_min x[t] by=0 → y : {t:6} f32 ^", &["clamp(self=%0, min=0, max=inf) -> %9:float32[6]&9"] => "looks equal"; "an upper bound that is infinite")]
    #[test_case("softmax x[t] over=t → y : {t:6} f32 ^", &["clamp_min(self=%0, min=-inf) -> %3:float32[6]&3", "_softmax(self=%3, dim=0, half_to_float=false) -> %9:float32[6]&9"] => "looks equal"; "a lower bound that does nothing")]
    #[test_case("offset x[t] by=30 → a : {t:6} f32 ^\nexp a[t] → y : {t:6} f32 ^", &["add(self=%0, other=30, alpha=1) -> %3:float32[6]&3", "exp(self=%3) -> %4:float32[6]&4", "clamp_max(self=%4, max=inf) -> %9:float32[6]&9"] => "unclear"; "a bound that does nothing to large numbers")]
    #[test_case("offset x[t] by=-inf → a : {t:6} f32 ^\nadd a[t], w[t] → y : {t:6} f32 ^", &["add(self=%1, other=-inf, alpha=1) -> %3:float32[6]&3", "add(self=%3, other=%0, alpha=1) -> %9:float32[6]&9"] => "unclear"; "infinity for the other operand")]
    #[test_case("clamp_max x[t] by=-inf → y : {t:6} f32 ^", &["add(self=%0, other=-inf, alpha=1) -> %9:float32[6]&9"] => "unclear"; "infinity as a bound and added")]
    #[test_case("offset x[t] by=-inf → a : {t:6} f32 ^\nexp a[t] → y : {t:6} f32 ^", &["mul(self=%0, other=0) -> %9:float32[6]&9"] => "unclear"; "0 as a power")]
    #[test_case("offset x[t] by=-inf → a : {t:6} f32 ^\nmaximum a[t], w[t] → y : {t:6} f32 ^", &["add(self=%1, other=0, alpha=1) -> %9:float32[6]&9"] => "looks equal"; "what is never the larger one")]
    #[test_case("mul x[t], w[t] → a : {t:6} f32 ^\nlog a[t] → y : {t:6} f32 ^", &["log(self=%0) -> %3:float32[6]&3", "log(self=%1) -> %4:float32[6]&4", "add(self=%3, other=%4, alpha=1) -> %9:float32[6]&9"] => "unclear"; "a logarithm of each factor")]
    #[test_case("log x[t] → a : {t:6} f32 ^\nlog w[t] → b : {t:6} f32 ^\nadd a[t], b[t] → y : {t:6} f32 ^", &["mul(self=%0, other=%1) -> %3:float32[6]&3", "log(self=%3) -> %9:float32[6]&9"] => "unclear"; "a logarithm of the product")]
    #[test_case("log x[t] → a : {t:6} f32 ^\nscale a[t] by=2 → y : {t:6} f32 ^", &["mul(self=%0, other=%0) -> %3:float32[6]&3", "log(self=%3) -> %9:float32[6]&9"] => "unclear"; "a logarithm of the square")]
    #[test_case("log x[t] → a : {t:6} f32 ^\nmul a[t], w[t] → y : {t:6} f32 ^", &["mul(self=%0, other=2) -> %3:float32[6]&3", "log(self=%3) -> %4:float32[6]&4", "sub(self=%4, other=0.6931471805599453, alpha=1) -> %5:float32[6]&5", "mul(self=%5, other=%1) -> %9:float32[6]&9"] => "unclear"; "a factor in a logarithm, taken off later")]
    #[test_case("log x[t] → a : {t:6} f32 ^\nmul a[t], w[t] → b : {t:6} f32 ^\nexp b[t] → y : {t:6} f32 ^", &["pow(self=%0, exponent=%1) -> %9:float32[6]&9"] => "unclear"; "a power")]
    #[test_case("mul x[t], w[t] → a : {t:6} f32 ^\nsum a[t] over=t → y : {} f32 ^", &["dot(self=%0, tensor=%1) -> %9:float32[]&9"] => "looks equal"; "a product and a sum at once")]
    #[test_case("matmul x[t], w[t] contract=t → y : {} f32 ^", &["mul(self=%0, other=%1) -> %3:float32[6]&3", "sum(self=%3, dim=[0], keepdim=false, dtype=none) -> %9:float32[]&9"] => "looks equal"; "a product and then a sum")]
    #[test_case("offset x[t] by=1 → a : {t:6} f32 ^\nsum a[t] over=t → y : {} f32 ^", &["sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:float32[]&3", "add(self=%3, other=6, alpha=1) -> %9:float32[]&9"] => "looks equal"; "a number once for each cell")]
    #[test_case("scale x[t] by=1000000000000 → a : {t:6} f32 ^\nscale a[t] by=2 → b : {t:6} f32 ^\nscale w[t] by=2 → c : {t:6} f32 ^\nmaximum b[t], c[t] → y : {t:6} f32 ^", &["mul(self=%0, other=1000000000000) -> %3:float32[6]&3", "maximum(self=%3, other=%1) -> %4:float32[6]&4", "mul(self=%4, other=2) -> %9:float32[6]&9"] => "looks equal"; "a maximum of numbers that are too large here")]
    fn other_ways(made: &str, run: &[&str]) -> &'static str {
        rewritten(made, run)
    }

    #[test_case("clamp_min x[t] by=-inf → y : {t:6} f32 ^", &["clamp_min(self=%0, min=-inf) -> %9:float32[6]&9"] => "matches"; "the same bound")]
    #[test_case("offset x[t] by=-inf → y : {t:6} f32 ^", &["sub(self=%0, other=inf, alpha=1) -> %9:float32[6]&9"] => "unclear"; "infinity subtracted")]
    #[test_case("offset x[t] by=-inf → y : {t:6} f32 ^", &["add(self=%0, other=inf, alpha=1) -> %9:float32[6]&9"] => "different"; "the other infinity")]
    #[test_case("offset x[t] by=-inf → a : {t:6} f32 ^\noffset a[t] by=inf → y : {t:6} f32 ^", &["add(self=%0, other=-inf, alpha=1) -> %9:float32[6]&9"] => "unclear"; "one infinity of two")]
    #[test_case("clamp_max x[t] by=inf → y : {t:6} f32 ^", &["clamp_max(self=%0, max=-inf) -> %9:float32[6]&9"] => "different"; "the other bound")]
    fn infinite(made: &str, run: &[&str]) -> &'static str {
        rewritten(made, run)
    }

    /// What no way to write the formula makes right.
    #[test_case("maximum x[t], w[t] → a : {t:6} f32 ^\nscale a[t] by=0.5 → y : {t:6} f32 ^", &["mul(self=%0, other=0.5) -> %3:float32[6]&3", "maximum(self=%3, other=%1) -> %9:float32[6]&9"] => "different"; "a factor for one operand")]
    #[test_case("maximum x[t], w[t] → a : {t:6} f32 ^\nmul a[t], u[t] → y : {t:6} f32 ^", &["minimum(self=%0, other=%1) -> %3:float32[6]&3", "mul(self=%3, other=%2) -> %9:float32[6]&9"] => "different"; "the smaller one")]
    #[test_case("clamp_min x[t] by=1 → a : {t:6} f32 ^\nmul a[t], u[t] → y : {t:6} f32 ^", &["relu(self=%0) -> %3:float32[6]&3", "mul(self=%3, other=%2) -> %9:float32[6]&9"] => "different"; "another bound")]
    #[test_case("clamp_min x[t] by=1 → a : {t:6} f32 ^\nscale a[t] by=2 → b : {t:6} f32 ^\nlog b[t] → c : {t:6} f32 ^\nmul c[t], u[t] → y : {t:6} f32 ^", &["clamp_min(self=%0, min=1) -> %3:float32[6]&3", "log(self=%3) -> %4:float32[6]&4", "mul(self=%4, other=%2) -> %9:float32[6]&9"] => "different"; "a factor left out of a logarithm")]
    fn mistakes(made: &str, run: &[&str]) -> &'static str {
        rewritten(made, run)
    }

    /// An input says which cells are hidden: those where `n` is 0. The system adds the logarithm of 1 or 0, and the run fills them in.
    #[test_case("eq", "" => "looks equal"; "the same cells")]
    #[test_case("eq", "aten::softmax(self=%5, dim=-1) -> %9:float32[4]&9 @ f.py:3\n" => "looks equal"; "the same cells, before a softmax")]
    #[test_case("ne", "" => "different"; "the other cells")]
    #[test_case("ne", "aten::softmax(self=%5, dim=-1) -> %9:float32[4]&9 @ f.py:3\n" => "different"; "the other cells, before a softmax")]
    fn cells_that_an_input_hides(hidden: &str, then: &str) -> &'static str {
        let mut system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:4} f32 ^\n  chip:ld2: load n ← ext → n : {t:4} i32 ^
  chip:e1: clamp_max n[t] by=1 → a : {t:4} i32 ^  after(chip:ld2)\n  chip:e2: clamp_min a[t] by=0 → b : {t:4} i32 ^  after(chip:e1)\n  chip:e3: convert b[t] → c : {t:4} f32 ^  after(chip:e2)
  chip:e4: log c[t] → d : {t:4} f32 ^  after(chip:e3)\n  chip:e5: add x[t], d[t] → y : {t:4} f32 ^  after(chip:ld1, chip:e4)\n".to_string();
        system += if then.is_empty() { "  return y\n" } else { "  chip:e6: softmax y[t] over=t → z : {t:4} f32 ^  after(chip:e5)\n  return z\n" };
        // that n is 1 or 0 is not known here, so the run does the same with it
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[4]&0\ninput n %1:int64[4]&1\naten::clamp(self=%1, min=0, max=1) -> %2:int64[4]&2 @ f.py:1
aten::{hidden}(self=%2, other=0) -> %3:bool[4]&3 @ f.py:1\naten::masked_fill(self=%0, mask=%3, value=-inf) -> %5:float32[4]&5 @ f.py:2\n{then}result %{} @ f.py:4\nfinished\n", if then.is_empty() { 5 } else { 9 });
        answer(&system, log)
    }

    /// The system adds up each half by itself, and the run all at once.
    #[test]
    fn a_sum_that_the_system_takes_apart() {
        let half = |r: usize, n: usize| format!("  chip:e{n}: select p[t, r, j] axis=r index={r} → p{r} : {{t:3, j:2}} f32 ^  after(chip:e1)
  chip:e{}: select q[h, r, j] axis=r index={r} → q{r} : {{h:4, j:2}} f32 ^  after(chip:e2)
  chip:m{r}: matmul p{r}[t, j], q{r}[h, j] contract=j → a{r} : {{t:3, h:4}} f32 ^  after(chip:e{n}, chip:e{})\n", n + 1, n + 1);
        let (head, _) = SYSTEM.split_once("  chip:e1").unwrap();
        let system = format!("{head}  chip:e1: unflatten x[t, k] k→r:2,j:2 → p : {{t:3, r:2, j:2}} f32 ^  after(chip:ld1)
  chip:e2: unflatten w[h, k] k→r:2,j:2 → q : {{h:4, r:2, j:2}} f32 ^  after(chip:ld2)\n{}{}  chip:e7: add a0[t, h], a1[t, h] → b : {{t:3, h:4}} f32 ^  after(chip:m0, chip:m1)
  chip:e8: softmax b[t, h] over=h → c : {{t:3, h:4}} f32 ^  after(chip:e7)\n  return c\n", half(0, 3), half(1, 5));
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,4]&0\ninput w %1:float32[4,4]&1 at [0,0]\n{T}\
aten::mul(self=%0, other=0.5) -> %3:float32[3,4]&3 @ f.py:1\naten::mm(self=%3, mat2=%2) -> %4:float32[3,4]&4 @ f.py:1\naten::mul(self=%4, other=2) -> %9:float32[3,4]&9 @ f.py:1\n\
{SOFTMAX}result %10 @ f.py:10\nfinished\n");
        assert_eq!(answer(&system, log), "unclear");
    }

    /// The system loads a number, and the run has it in its text.
    #[test]
    fn a_number_that_is_loaded() {
        let system = SYSTEM.replace("  chip:e1", "  chip:ld3: load n ← ext → n : {} f32 ^\n  chip:e1").replace("scale a[t, h] by=0.5", "mul a[t, h], n[]").replace("after(chip:e1)", "after(chip:e1, chip:ld3)");
        let log = format!("moonlet recording 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:float32[3,4]&0\ninput w %1:float32[4,4]&1 at [0,0]\ninput n %20:float32[]&20\n{T}\
aten::mul(self=%0, other=0.5) -> %3:float32[3,4]&3 @ f.py:1\naten::mm(self=%3, mat2=%2) -> %9:float32[3,4]&9 @ f.py:1\n{SOFTMAX}result %10 @ f.py:10\nfinished\n");
        assert_eq!(answer(&system, log), "unclear");
    }

    /// The numbers of an axis that is rotated are others in its two halves, and those of `t` are not.
    #[test]
    fn tables_of_a_rotated_axis() {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {t:3, hd:4} f32 ^
  chip:e1: rotate_half x[t, hd] axis=hd → r : {t:3, hd:4} f32 ^  after(chip:ld1)\n  chip:e2: position axis=hd → p : {hd:4} i32 ^\n  chip:e3: position axis=t → q : {t:3} i32 ^\n  return r\n";
        let program = Program::of(&moonlet::System::parse("s", system).unwrap(), &moonlet::ops::known()).unwrap();
        let of = |op: &str| program.whole.all().iter().position(|e| e.op == "position" && e.attrs.contains(&format!("axis={op}"))).unwrap();
        assert_eq!((program.points[of("hd")], program.points[of("t")]), (None, Some([2.0; CELLS])));
    }
}
