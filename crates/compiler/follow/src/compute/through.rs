//! Numbers that go through an operation that is not a product: `sqrt`, `sum`, `maximum`, `minimum` and bounds.
//!
//! The system has `clamp_min x by=-0.5`, and a program can write `F.relu(x + 0.5) - 0.5`. If the operand of the run is `f(e)` for a value
//! `e` of the system, with f(e) = e · a + b, then
//!
//! ```text
//! sqrt(e · a)                sqrt(e) · √a             if a > 0 and b = 0
//! sum(e · a)                 sum(e) · a               if b = 0; the mean of n cells is sum(e · 1/n)
//! max(f(e), m)               f(max(e, (m − b) / a))   if a > 0, and f(min(e, …)) if a < 0
//! max(f(e), f(g))            f(max(e, g))             the same
//! ```
//!
//! So the result is a value of the system with numbers again, and what follows is compared with these: `F.relu(x + 0.5)` is
//! max(x, −0.5) + 0.5.

use moonlet_same::Expr;
use crate::cells::number::{Compared, elem, number_of};
use crate::compute::Computer;
use crate::log::{Arg, Tensor};
use crate::piece::Piece;
use crate::system::chains::{Linear, moves};

impl Computer<'_> {
    /// The result, if it is a value of the system with other numbers.
    pub(crate) fn through(&self, out: &Tensor) -> Option<Vec<(Piece, Linear)>> {
        let arg = |a: &str| self.call.arg(a);
        let elem = elem(&out.dtype);
        let read = |a: &str| arg(a).tensor().filter(|t| t.dtype == out.dtype).and_then(|t| self.chain(t));
        if !moves(elem) {
            return None;
        }
        let made = match self.op().trim_end_matches('_') {
            "sqrt" => self.roots(read("self")?, elem),
            "pow" if *arg("exponent") == Arg::Number(0.5) => self.roots(read("self")?, elem),
            op @ ("sum" | "mean") => {
                let (x, (dim, keep)) = (arg("self").tensor()?, self.removed(out).ok()?);
                let each = if op == "mean" { Linear::X.scaled(1.0 / x.shape.get(dim).copied().unwrap_or(1) as f64) } else { Linear::X };
                let all = self.formulas(&read("self")?, elem).into_iter().filter(|(_, f)| f.is_factor());
                all.flat_map(|(p, f)| self.summed(&[p], dim, keep, out).into_iter().map(move |s| (s, f.times(each)))).collect()
            }
            op @ ("maximum" | "minimum") => self.larger(op, [read("self")?, read("other")?], out),
            "relu" => self.bounded(read("self")?, &[("clamp_min", 0.0)], elem),
            "clamp" | "clamp_min" | "clamp_max" => {
                let (x, bounds) = (read("self")?, self.bounds().ok()?);
                let first = self.bounded(x.clone(), &bounds, elem);
                match bounds[..] {
                    [low, high] if first.is_empty() && low.1 <= high.1 => self.bounded(x, &[high, low], elem),
                    _ => first,
                }
            }
            _ => return None,
        };
        let all = self.at_starts(made);
        (!all.is_empty()).then_some(all)
    }

    /// Each value `e` of the system of which one of these is `e · a + b`, with `a` and `b`.
    fn formulas(&self, x: &[(Piece, Linear)], elem: &str) -> Vec<(Piece, Linear)> {
        let program = self.program;
        let of = |(p, l): &(Piece, Linear)| {
            let all = program.chains.with(p.of).filter(|(of, _)| program.whole.all()[*of].elem == elem);
            all.filter_map(|(of, own)| Some((Piece { of, ..p.clone() }, l.after(own)?))).collect::<Vec<_>>()
        };
        x.iter().flat_map(of).collect()
    }

    /// The same with the values at which these start.
    fn at_starts(&self, all: Vec<(Piece, Linear)>) -> Vec<(Piece, Linear)> {
        let mut out: Vec<(Piece, Linear)> = vec![];
        for (p, f) in all {
            for (q, own) in self.chains(&[p]) {
                if !out.iter().any(|(o, _)| *o == q) {
                    out.push((q, f.of_line(own)));
                }
            }
        }
        out
    }

    fn roots(&self, x: Vec<(Piece, Linear)>, elem: &str) -> Vec<(Piece, Linear)> {
        let root = |(p, f): (Piece, Linear)| {
            let e = Expr { op: "sqrt".into(), attrs: vec![], reads: vec![p.of], result: 0, elem: elem.into() };
            Some((Piece { of: self.program.whole.find(e)?, ..p }, f.root()))
        };
        self.formulas(&x, elem).into_iter().filter(|(p, f)| p.sums.is_empty() && f.plus == 0.0 && f.by > 0.0).filter_map(root).collect()
    }

    /// One bound after the other.
    fn bounded(&self, x: Vec<(Piece, Linear)>, bounds: &[(&str, f64)], elem: &str) -> Vec<(Piece, Linear)> {
        let all = self.program.whole.all();
        let mut made = x;
        for (name, by) in bounds {
            let mut found = vec![];
            for (p, f) in self.formulas(&made, elem).into_iter().filter(|(p, _)| p.sums.is_empty()) {
                let (name, bound) = (f.turned(name), f.back(*by));
                let same = |e: &Expr| e.op == name && e.reads == [p.of] && e.elem == elem && number_of(&e.attrs, "by").is_some_and(|n| Compared::of(elem, n, bound) == Compared::Same);
                found.extend(all.iter().filter(|e| same(e)).filter_map(|e| Some((Piece { of: self.program.whole.find(e.clone())?, ..p.clone() }, f.next_to(bound)))));
            }
            made = self.at_starts(found);
        }
        made
    }

    fn larger(&self, name: &str, [a, b]: [Vec<(Piece, Linear)>; 2], out: &Tensor) -> Vec<(Piece, Linear)> {
        let elem = elem(&out.dtype);
        let (left, right) = (self.formulas(&a, elem), self.formulas(&b, elem));
        let mut found = vec![];
        for (a, f) in left.iter().filter(|(p, _)| p.sums.is_empty()) {
            for (b, _) in right.iter().filter(|(p, g)| p.sums.is_empty() && f.compared(elem, g) == Compared::Same) {
                let all = self.elementwise(f.turned(name), vec![a.clone()], vec![b.clone()], out).unwrap_or_default();
                found.extend(all.into_iter().filter(|p| p.shape() == out.shape).map(|p| (p, *f)));
            }
        }
        found
    }
}

impl Linear {
    /// `max(−x, m)` is `−min(x, −m)`.
    fn turned(&self, name: &str) -> &'static str {
        match (name, self.by > 0.0) {
            ("maximum", true) | ("minimum", false) => "maximum",
            ("maximum", false) | ("minimum", true) => "minimum",
            ("clamp_min", true) | ("clamp_max", false) => "clamp_min",
            _ => "clamp_max",
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer};
    use test_case::test_case;

    /// What is said of a run on one device. `%0` is x, `%1` is w, and `%9` the result.
    fn said(elem: &str, lines: &[&str], run: &[&str]) -> &'static str {
        let lines: String = lines.iter().enumerate().map(|(k, l)| format!("  chip:e{k}: {l} {elem}  after(chip:{})\n", if k == 0 { "ld1, chip:ld2".into() } else { format!("e{}", k - 1) })).collect();
        let head = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n";
        let system = format!("{head}  chip:ld1: load x ← ext → x : {{t:6}} {elem}\n  chip:ld2: load w ← ext → w : {{t:6}} {elem}\n{lines}  return y\n");
        let dtype = if elem == "bf16" { "bfloat16" } else { "float32" };
        let made: String = run.iter().map(|l| format!("aten::{l} @ f.py:1\n")).collect();
        let of = if made.contains("-> %9:T[]") { "" } else { "6" };
        let log = format!("moonlet log 1\ntorch 2.16.0\nrank 0 of 1\ninput x %0:T[6]&0\ninput w %1:T[6]&1\n{made}result %9:T[{of}]&9 @ f.py:2\nfinished\n").replace(":T[", &format!(":{dtype}["));
        match follow(&moonlet::System::parse("f", &system).unwrap(), &[("0".into(), log)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// The system has `clamp_min x by=-0.5` or `clamp_max x by=-0.5`.
    #[test_case("min", &["add(self=%0, other=0.5, alpha=1) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "sub(self=%4, other=0.5, alpha=1) -> %9:T[6]&9"] => "matches"; "relu with a number before and after")]
    #[test_case("min", &["add(self=%0, other=0.5, alpha=1) -> %3:T[6]&3", "relu(self=%3) -> %9:T[6]&9"] => "different"; "the number is not taken off")]
    #[test_case("min", &["add(self=%0, other=0.4, alpha=1) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "sub(self=%4, other=0.4, alpha=1) -> %9:T[6]&9"] => "different"; "another bound")]
    #[test_case("min", &["neg(self=%0) -> %3:T[6]&3", "clamp(self=%3, min=none, max=0.5) -> %4:T[6]&4", "neg(self=%4) -> %9:T[6]&9"] => "matches"; "the other bound of minus x")]
    #[test_case("min", &["neg(self=%0) -> %3:T[6]&3", "clamp(self=%3, min=0.5, max=none) -> %4:T[6]&4", "neg(self=%4) -> %9:T[6]&9"] => "different"; "the same bound of minus x")]
    #[test_case("max", &["neg(self=%0) -> %3:T[6]&3", "clamp(self=%3, min=0.5, max=none) -> %4:T[6]&4", "neg(self=%4) -> %9:T[6]&9"] => "matches"; "the lower bound of minus x")]
    #[test_case("max", &["mul(self=%0, other=4) -> %3:T[6]&3", "clamp_max(self=%3, max=-2) -> %4:T[6]&4", "div(self=%4, other=4) -> %9:T[6]&9"] => "matches"; "a factor")]
    #[test_case("max", &["mul(self=%0, other=4) -> %3:T[6]&3", "clamp_max(self=%3, max=-0.5) -> %4:T[6]&4", "div(self=%4, other=4) -> %9:T[6]&9"] => "different"; "a factor that the bound does not have")]
    #[test_case("min", &["add(self=%0, other=1000000, alpha=1) -> %3:T[6]&3", "clamp_min(self=%3, min=999999.5) -> %4:T[6]&4", "sub(self=%4, other=1000000, alpha=1) -> %9:T[6]&9"] => "unclear"; "digits that are lost")]
    fn one_bound(name: &str, run: &[&str]) -> &'static str {
        said("f32", &[&format!("clamp_{name} x[t] by=-0.5 → y : {{t:6}}")], run)
    }

    /// It is no bound of 0.
    #[test_case("min", "clamp(self=%0, min=-inf, max=none)" => "different"; "no lower bound")]
    #[test_case("max", "clamp(self=%0, min=none, max=inf)" => "different"; "no upper bound")]
    #[test_case("min", "clamp(self=%0, min=0, max=none)" => "matches"; "the bound")]
    fn a_bound_that_is_infinite(name: &str, run: &str) -> &'static str {
        said("f32", &[&format!("clamp_{name} x[t] by=0 → y : {{t:6}}")], &[&format!("{run} -> %9:T[6]&9")])
    }

    #[test_case("clamp(self=%3, min=0, max=2)" => "matches"; "both bounds")]
    #[test_case("clamp(self=%3, min=0, max=1)" => "different"; "one bound without the factor")]
    fn both_bounds(clamp: &str) -> &'static str {
        let run = ["mul(self=%0, other=2) -> %3:T[6]&3", &format!("{clamp} -> %4:T[6]&4"), "div(self=%4, other=2) -> %9:T[6]&9"];
        said("f32", &["clamp_max x[t] by=1 → a : {t:6}", "clamp_min a[t] by=0 → y : {t:6}"], &run)
    }

    #[test_case("neg(self=%1)", "minimum(self=%3, other=%4)", "neg(self=%5)" => "matches"; "the smaller one of both with a minus")]
    #[test_case("neg(self=%1)", "maximum(self=%3, other=%4)", "neg(self=%5)" => "different"; "the larger one of both with a minus")]
    #[test_case("mul(self=%1, other=-2)", "minimum(self=%3, other=%4)", "neg(self=%5)" => "different"; "operands with other numbers")]
    fn the_larger_one(second: &str, op: &str, last: &str) -> &'static str {
        said("f32", &["maximum x[t], w[t] → y : {t:6}"], &["neg(self=%0) -> %3:T[6]&3", &format!("{second} -> %4:T[6]&4"), &format!("{op} -> %5:T[6]&5"), &format!("{last} -> %9:T[6]&9")])
    }

    /// The system has `sqrt(x ⊙ x + 0.25)`.
    #[test_case("pow(self=%0, exponent=2)", 0.25, "pow(self=%4, exponent=0.5)", 1.0 => "matches"; "powers")]
    #[test_case("square(self=%0)", 0.25, "sqrt(self=%4)", 1.0 => "matches"; "square")]
    #[test_case("pow(self=%0, exponent=3)", 0.25, "sqrt(self=%4)", 1.0 => "different"; "the cube")]
    #[test_case("pow(self=%0, exponent=2)", 0.25, "pow(self=%4, exponent=0.25)", 1.0 => "different"; "the fourth root")]
    #[test_case("pow(self=%0, exponent=2)", 0.25, "pow(self=%4, exponent=0.5)", 2.0 => "different"; "twice the root")]
    fn a_root(square: &str, plus: f64, root: &str, by: f64) -> &'static str {
        let run = [format!("{square} -> %3:T[6]&3"), format!("add(self=%3, other={plus}, alpha=1) -> %4:T[6]&4"), format!("{root} -> %5:T[6]&5"), format!("mul(self=%5, other={by}) -> %9:T[6]&9")];
        said("f32", &["mul x[t], x[t] → a : {t:6}", "offset a[t] by=0.25 → b : {t:6}", "sqrt b[t] → y : {t:6}"], &run.each_ref().map(|l| l.as_str()))
    }

    #[test_case("f32", "mean(self=%0, dtype=none)", 6.0 => "matches"; "the mean times the number of cells")]
    #[test_case("f32", "mean(self=%0, dim=[-1], keepdim=false, dtype=none)", 6.0 => "matches"; "a dimension with a name")]
    #[test_case("f32", "mean(self=%0, dtype=none)", 1.0 => "different"; "the mean")]
    #[test_case("f32", "mean(self=%0, dtype=none)", 5.0 => "different"; "another number of cells")]
    #[test_case("bf16", "mean(self=%0, dtype=none)", 6.0 => "unclear"; "a sixth that rounds in a small type")]
    fn a_sum(elem: &str, mean: &str, by: f64) -> &'static str {
        said(elem, &["sum x[t] over=t → y : {}"], &[&format!("{mean} -> %3:T[]&3"), &format!("mul(self=%3, other={by}) -> %9:T[]&9")])
    }

    /// `sqrt(-x)` is no `sqrt(x)` with a number. It has no cells where `sqrt(x)` has some, so that they are not compared.
    #[test_case("4", "0.5" => "matches"; "a factor")]
    #[test_case("-4", "0.5" => "unclear"; "another sign")]
    fn the_root_of_a_product(before: &str, after: &str) -> &'static str {
        said("f32", &["sqrt x[t] → y : {t:6}"], &[&format!("mul(self=%0, other={before}) -> %3:T[6]&3"), "sqrt(self=%3) -> %4:T[6]&4", &format!("mul(self=%4, other={after}) -> %9:T[6]&9")])
    }

    /// What is added to each cell is in the sum six times, which nobody counts here.
    #[test]
    fn a_sum_of_an_offset() {
        let run = ["add(self=%0, other=1, alpha=1) -> %3:T[6]&3", "sum(self=%3, dim=[0], keepdim=false, dtype=none) -> %4:T[]&4", "sub(self=%4, other=6, alpha=1) -> %9:T[]&9"];
        assert_eq!(said("f32", &["sum x[t] over=t → y : {}"], &run), "looks equal");
    }

    /// The system has the same bound twice, and the run once. That is the same, and no rule here knows it.
    #[test_case("-0.5" => "looks equal"; "the same bound")]
    #[test_case("0.5" => "different"; "a larger bound")]
    fn the_bound_before(by: &str) -> &'static str {
        let sum = said("f32", &["clamp_min x[t] by=-0.5 → a : {t:6}", &format!("clamp_min a[t] by={by} → b : {{t:6}}"), "sum a[t] over=t → c : {}", "sum b[t] over=t → y : {}"], &["clamp_min(self=%0, min=-0.5) -> %3:T[6]&3", "sum(self=%3, dim=[0], keepdim=false, dtype=none) -> %9:T[]&9"]);
        let alone = said("f32", &["clamp_min x[t] by=-0.5 → a : {t:6}", &format!("clamp_min a[t] by={by} → y : {{t:6}}")], &["clamp_min(self=%0, min=-0.5) -> %9:T[6]&9"]);
        assert_eq!(sum, alone);
        alone
    }

    /// Two devices, of which each has half of the cells that are added up or gathered.
    fn on_two(system: &str, run: &str) -> &'static str {
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{system}");
        let log = |r: usize| (format!("rank{r}.log"), format!("moonlet log 1\ntorch 2.16.0\nrank {r} of 2\n{run}finished\n").replace("START", &(2 * r).to_string()));
        match follow(&moonlet::System::parse("f", &system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }

    /// The parts of a sum are not the sum: `max(p₀, 0) + max(p₁, 0)` is not `max(p₀ + p₁, 0)`.
    #[test_case(true => "matches"; "after the ranks added up their parts")]
    #[test_case(false => "different"; "before")]
    fn a_bound_of_a_part(after: bool) -> &'static str {
        let system = "  chip:ld1: load x ← ext → x : {t:6, k:4/chip} f32\n  chip:e1: sum x[t, k/chip] over=k → s.p : {t:6} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {t:6} f32 ^  after(chip:e1)\n  chip:e2: clamp_min s[t] by=0 → y : {t:6} f32 ^  after(nvswitch:ar1)\n  return y\n";
        let reduce = |t: &str| format!("begin 0 c10d::allreduce_(tensors=[{t}]) group 0 [0,1] reduce sum @ f.py:2\nwaited 0\n");
        let bound = "aten::mul(self=%2, other=2) -> %3:float32[6]&3 @ f.py:1\naten::relu(self=%3) -> %4:float32[6]&4 @ f.py:1\naten::div(self=%4, other=2) -> %5:float32[6]&5 @ f.py:1\n";
        let rest = if after { format!("{}{bound}", reduce("%2")) } else { format!("{bound}{}", reduce("%5")) };
        on_two(system, &format!("input x %1:float32[6,2]&1 at [0,START]\naten::sum(self=%1, dim=[1], keepdim=false, dtype=none) -> %2:float32[6]&2 @ f.py:1\n{rest}result %5 @ f.py:3\n"))
    }

    /// The system gathers what has the same bound twice, and the run what has it once.
    #[test_case("-0.5" => "looks equal"; "the same bound")]
    #[test_case("0.5" => "different"; "a larger bound")]
    fn a_bound_before_an_exchange(by: &str) -> &'static str {
        let system = format!("  chip:ld1: load x ← ext → x : {{t:4/chip}} f32\n  chip:e1: clamp_min x[t/chip] by=-0.5 → a : {{t:4/chip}} f32  after(chip:ld1)
  chip:e2: clamp_min a[t/chip] by={by} → b : {{t:4/chip}} f32  after(chip:e1)\n  nvswitch:ag1: all_gather b group=chip axis=t order=[0 1] → y : {{t:4}} f32 ^  after(chip:e2)\n  return y\n");
        on_two(&system, "input x %1:float32[2]&1 at [START]\naten::clamp_min(self=%1, min=-0.5) -> %2:float32[2]&2 @ f.py:1\n\
begin 0 c10d::_allgather_base_(output_tensor=%3:float32[4]&3, input_tensor=%2) group 0 [0,1] @ f.py:2\nwaited 0\nresult %3 @ f.py:3\n")
    }
}
