//! Sums and products that go over the rows of an uneven piece, see [`super::uneven`].
//!
//! ```text
//! 5 rows on two ranks, padded to 3 and 3       rank 1 has the rows 3 .. 6, where row 5 is 0
//! a.sum(0)                                     the second part of the sum of a
//! x[:, 3:6] @ w[3:6]                           the second part of x @ w, if both have the same rows
//! ```

use crate::compute::uneven::Uneven;
use crate::compute::{Computer, Made};
use crate::log::Tensor;
use crate::piece::Piece;
use crate::piece::digit::Fixed;
use std::rc::Rc;

impl Computer<'_> {
    pub(super) fn rows_added(&self, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let x = self.call.arg("self").tensor()?;
        let u = self.uneven_of(x)?.along(self.removed(outs[0]).ok()?.0, &x.shape)?;
        self.part_of_a_sum(outs, "sum", &[(x, u)])
    }

    /// Whether this is a sum over the rows of all its operands.
    pub(super) fn adds_the_rows(&self, op: &str, outs: &[&Tensor], uneven: &[(&Rc<Tensor>, Uneven)]) -> bool {
        let dim_of = |t: Option<&Rc<Tensor>>| t.and_then(|t| uneven.iter().find(|(o, _)| o.id == t.id)).map(|(_, u)| u.dim);
        match (op, Computer::product(op)) {
            (_, Some((other, dims))) => (dim_of(self.call.arg("self").tensor()), dim_of(self.call.arg(other).tensor())) == (Some(dims.0), Some(dims.1)),
            ("sum" | "mean" | "amax", _) => self.removed(outs[0]).is_ok_and(|(gone, _)| dim_of(self.call.arg("self").tensor()) == Some(gone)),
            _ => false,
        }
    }

    /// The other operand, and the dimension that the product is over in each of them.
    fn product(op: &str) -> Option<(&'static str, (usize, usize))> {
        match op {
            "mm" => Some(("mat2", (1, 0))),
            "mv" => Some(("vec", (1, 0))),
            "bmm" => Some(("mat2", (2, 1))),
            "dot" => Some(("tensor", (0, 0))),
            _ => None,
        }
    }

    /// `x[3:5].T @ y[3:5]`: the rows 3 and 4 of a sum over all of them.
    pub(super) fn rows_multiplied(&self, op: &str, outs: &[&Tensor]) -> Option<Vec<Made>> {
        let (other, dims) = Computer::product(op)?;
        let (x, y) = (self.call.arg("self").tensor()?, self.call.arg(other).tensor()?);
        let uneven = [(x, self.uneven_of(x)?.along(dims.0, &x.shape)?), (y, self.uneven_of(y)?.along(dims.1, &y.shape)?)];
        uneven[0].1.span.same_rows(&uneven[1].1.span).then(|| self.part_of_a_sum(outs, "product", &uneven))?
    }

    /// The padding is added up too, so what comes after the end has to be 0. `all`: the operands.
    fn part_of_a_sum(&self, outs: &[&Tensor], what: &str, all: &[(&Rc<Tensor>, Uneven)]) -> Option<Vec<Made>> {
        let u = &all[0].1;
        let wholes: Vec<&Vec<Piece>> = all.iter().map(|(_, u)| u.whole.as_ref().ok()).collect::<Option<_>>()?;
        if let Some(k) = all.iter().position(|(_, u)| !u.span.zero) {
            return Some(vec![Made::Value(Err(self.lost(false, format!("a {what} of {}, with cells after its end that are not known to be 0", self.program.name(&wholes[k][0])))))]);
        }
        let mut found: Vec<Piece> = vec![];
        for p in wholes[0] {
            let axis = u.axis(p)?;
            // with the same axis, the product finds the other operand by itself
            let one = |t: &Tensor| {
                let (k, (_, own)) = all.iter().enumerate().find(|(_, (x, _))| x.id == t.id)?;
                Some(Uneven { whole: Ok(if k == 0 { vec![p.clone()] } else { wholes[k].clone() }), ..own.clone() })
            };
            let Some(Made::Value(Ok(sums))) = self.of_the_whole(outs, None, &one).pop() else { continue };
            for s in sums {
                if u.span.start == 0 && u.span.end() == u.span.size {
                    found.push(s);
                    continue;
                }
                for number in self.program.numbers(axis, &u.span, self.rank) {
                    let mut part = s.clone();
                    if part.sums.is_empty() {
                        part.sums.push(Fixed::new());
                    }
                    part.sums.iter_mut().for_each(|s| s.extend([number.clone()]));
                    found.push(part);
                }
            }
        }
        (!found.is_empty()).then(|| vec![Made::Value(Ok(found))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::tests::said;
    use crate::compute::uneven::Span;
    use crate::compute::{Known, Lost};
    use crate::log::{Event, Log};
    use crate::piece::digit::Digit;
    use crate::system::Program;
    use test_case::test_case;

    /// `matmul x[t, k], w[k, h]` over the rows of `k`, which the ranks divide. In `run`, `%2` and `%3` are the rows that a rank has of `x` and `w`,
    /// `«P»` is how many it has with the padding, and `«M»` how many are missing. It makes `%9`. `at`: where the rows of `w` begin.
    fn product(rows: usize, ranks: usize, h: usize, at: fn(usize) -> usize, run: &[&str]) -> String {
        let one = rows.div_ceil(ranks);
        let all = one * ranks;
        let numbers = |by: &str| (0..ranks).map(|r| r.to_string()).collect::<Vec<_>>().join(by);
        let system = format!("topology\n  level chip device\n  level node = chip × {ranks}  nvswitch bw=900\n\nprogram\n  chip:ld1: load w ← ext → w : {{k:{rows}, h:{h}}} f32 ^\n  chip:ld2: load x ← ext → x : {{t:2, k:{rows}}} f32 ^\n  \
            chip:pd1: pad x axis=k {rows}→{all} → x.s : {{t:2, k:{rows}▹{all}/chip}} f32  after(chip:ld2)\n  chip:pd2: pad w axis=k {rows}→{all} → w.s : {{k:{rows}▹{all}/chip, h:{h}}} f32  after(chip:ld1)\n  \
            chip:e1: matmul x.s[t, k/chip], w.s[k/chip, h] contract=k → y.p : {{t:2, h:{h}}} f32 +chip  after(chip:pd1, chip:pd2)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[{}] → y : {{t:2, h:{h}}} f32 ^  after(chip:e1)\n  return y\n", numbers(" "));
        let log = |r: usize| {
            let (from, to) = ((r * one).min(rows), ((r + 1) * one).min(rows));
            let (n, own) = (to - from, at(from));
            let lines: String = run.iter().map(|l| format!("aten::{l} @ f.py:2\n")).collect();
            let lines = lines.replace("«P»", &one.to_string()).replace("«M»", &(one - n).to_string()).replace("«N»", &n.to_string()).replace("«H»", &h.to_string());
            (format!("{r}"), format!("moonlet recording 1\nrank {r} of {ranks}\ninput x %0:float32[2,{rows}]&0 at [0,0]\ninput w %1:float32[{rows},{h}]&1 at [0,0]\naten::slice(self=%0, dim=1, start={from}, end={to}, step=1) -> %2:float32[2,{n}]&0 @ f.py:1\n\
                aten::slice(self=%1, dim=0, start={own}, end={}, step=1) -> %3:float32[{n},{h}]&1 @ f.py:1\n{lines}begin 0 c10d::allreduce_(tensors=[%9]) group 0 [{}] reduce sum @ f.py:3\nwaited 0\nresult %9 @ f.py:4\nfinished\n", own + n, numbers(",")))
        };
        let said = said(&system, &(0..ranks).map(log).collect::<Vec<_>>());
        said.split(':').next().unwrap().to_string()
    }

    const PAD_X: &str = "constant_pad_nd(self=%2, pad=[0, «M»], value=0.0) -> %4:float32[2,«P»]&4";
    const PAD_W: &str = "constant_pad_nd(self=%3, pad=[0, 0, 0, «M»], value=0.0) -> %5:float32[«P»,«H»]&5";
    const ONE_X: &str = "constant_pad_nd(self=%2, pad=[0, «M»], value=1.0) -> %4:float32[2,«P»]&4";
    const ONE_W: &str = "constant_pad_nd(self=%3, pad=[0, 0, 0, «M»], value=1.0) -> %5:float32[«P»,«H»]&5";
    const MM: &str = "mm(self=%4, mat2=%5) -> %9:float32[2,«H»]&9";
    const OWN: &[&str] = &["mm(self=%2, mat2=%3) -> %9:float32[2,«H»]&9"];
    const TURNED: &[&str] = &[PAD_X, PAD_W, "t(self=%5) -> %6:float32[«H»,«P»]&5", "t(self=%4) -> %7:float32[«P»,2]&4", "mm(self=%6, mat2=%7) -> %8:float32[«H»,2]&8", "t(self=%8) -> %9:float32[2,«H»]&8"];
    const BATCH: &[&str] = &[PAD_X, PAD_W, "unsqueeze(self=%4, dim=0) -> %6:float32[1,2,«P»]&4", "unsqueeze(self=%5, dim=0) -> %7:float32[1,«P»,«H»]&5", "bmm(self=%6, mat2=%7) -> %8:float32[1,2,«H»]&8", "select(self=%8, dim=0, index=0) -> %9:float32[2,«H»]&8"];

    #[test_case(5, 2; "3 and 2")]
    #[test_case(7, 3; "a single row at the end")]
    #[test_case(3, 4; "a rank without rows")]
    #[test_case(2, 4; "two ranks without rows")]
    fn products_over_uneven_rows(rows: usize, ranks: usize) {
        for h in [3, 4_000_000] {
            for run in [&[PAD_X, PAD_W, MM][..], OWN, TURNED, BATCH] {
                assert_eq!(product(rows, ranks, h, |from| from, run), "matches", "{run:?}");
            }
            let said = product(rows, ranks, h, |from| from.saturating_sub(1), OWN);
            assert!(said == "different" || h > 3 && said == "unclear", "other rows of w: {said}");
        }
    }

    /// `k` is also called `m`, so every operand has two names here. A sum over `k` has a part for each piece of `k`, and not of `m`.
    #[test_case(&["matmul k", "matmul m"], "mm(self=%0:float32[2,2]&0, mat2=%1:float32[2,3]&1)"; "a product")]
    #[test_case(&["sum over=k", "sum over=m"], "sum(self=%0:float32[2,2]&0, dim=[1], keepdim=false, dtype=none)"; "a sum")]
    fn rows_that_have_two_names(lines: &[&str], op: &str) {
        let program = "  chip:ld1: load x ← ext → x : {t:2, k:5} f32 ^\n  chip:pd1: pad x axis=k 5→6 → x.s : {t:2, k:5▹6/chip} f32  after(chip:ld1)\n  chip:ld2: load w ← ext → w : {k:5, h:3} f32 ^\n  chip:pd2: pad w axis=k 5→6 → w.s : {k:5▹6/chip, h:3} f32  after(chip:ld2)\n  \
            chip:e1: rename x.s[t, k/chip] k→m → x.m : {t:2, m:5▹6/chip} f32  after(chip:pd1)\n  chip:e2: rename w.s[k/chip, h] k→m → w.m : {m:5▹6/chip, h:3} f32  after(chip:pd2)\n  chip:m1: matmul x.s[t, k/chip], w.s[k/chip, h] contract=k → y.p : {t:2, h:3} f32 +chip  after(chip:pd1, chip:pd2)\n  \
            nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {t:2, h:3} f32 ^  after(chip:m1)\n  chip:m2: matmul x.m[t, m/chip], w.m[m/chip, h] contract=m → z.p : {t:2, h:3} f32 +chip  after(chip:e1, chip:e2)\n  nvswitch:ar2: all_reduce z.p group=chip op=sum order=[0 1] → z : {t:2, h:3} f32 ^  after(chip:m2)\n  \
            chip:s1: sum x.s[t, k/chip] over=k → u.p : {t:2} f32 +chip  after(chip:pd1)\n  nvswitch:ar3: all_reduce u.p group=chip op=sum order=[0 1] → u : {t:2} f32 ^  after(chip:s1)\n  chip:s2: sum x.m[t, m/chip] over=m → v.p : {t:2} f32 +chip  after(chip:e1)\n  nvswitch:ar4: all_reduce v.p group=chip op=sum order=[0 1] → v : {t:2} f32 ^  after(chip:s2)\n  return y, z, u, v\n";
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n{program}");
        let program = Program::of(&moonlet::System::parse("s", &system).unwrap(), &moonlet::ops::known()).unwrap();
        let shape = if op.starts_with("mm") { "2,3" } else { "2" };
        let log = Log::parse("r", &format!("moonlet recording 1\nrank 1 of 2\naten::{op} -> %2:float32[{shape}]&2 @ f.py:1\nfinished\n")).unwrap();
        let Some(Event::Op { call, .. }) = log.events.first() else { panic!() };
        let why = Lost::new(false, "", "");
        let named = |axes: [&str; 2], names: [&str; 2], dim: usize| {
            let of = |name: &str| (0..program.whole.all().len()).find(|id| program.axes(*id).iter().map(|a| a.0).eq(axes.map(|a| if a == "k" { name } else { a }))).unwrap();
            let whole = names.iter().map(|n| Piece { of: of(n), dims: program.axes(of(n)).iter().map(|(a, size)| Digit::all(a, *size)).collect(), fixed: Fixed::new(), sums: vec![] });
            Uneven { whole: Ok(whole.collect()), dim, span: Span::new(3, 2, 5, true), why: why.clone() }
        };
        let (get, step) = (|_: &Tensor| -> Known { Err(why.clone()) }, |_: &Tensor| None);
        let computer = Computer { program: &program, call, rank: 1, get: &get, step: &step, weighs: false };
        let x = call.arg("self").tensor().unwrap();
        let out = Tensor { shape: if op.starts_with("mm") { vec![2, 3] } else { vec![2] }, ..(**x).clone() };
        for names in [["k", "m"], ["m", "k"]] {
            let mut all = vec![(x, named(["t", "k"], ["k", "m"], 1))];
            all.extend(call.arg("mat2").tensor().map(|w| (w, named(["k", "h"], names, 0))));
            let made = computer.part_of_a_sum(&[&out], "sum", &all).unwrap();
            let [Made::Value(Ok(all))] = &made[..] else { panic!("not known") };
            let line = |p: &Piece| (format!("{} {}", program.whole.all()[p.of].op, program.whole.all()[p.of].attrs[0]), p.sums[0].keys().next().unwrap().axis.clone());
            let mut over: Vec<(String, String)> = all.iter().map(line).collect();
            over.sort_unstable();
            over.dedup();
            assert_eq!(over, [(lines[0].to_string(), "k".to_string()), (lines[1].to_string(), "m".into())]);
        }
    }

    /// Whether the padding is counted. If only one of the operands is 0 there, the other one could be infinite, so it is not known.
    #[test_case(&[ONE_X, ONE_W, MM] => ["different".to_string(), "unclear".into()]; "both are 1")]
    #[test_case(&[PAD_X, ONE_W, MM] => ["looks equal".to_string(), "unclear".into()]; "one of them is 0")]
    #[test_case(&[PAD_X, "constant_pad_nd(self=%3, pad=[0, 0, «M», 0], value=0.0) -> %5:float32[«P»,«H»]&5", MM] => ["different".to_string(), "unclear".into()]; "zeros in front of the rows of w")]
    fn padding_in_a_product(run: &[&str]) -> [String; 2] {
        [3, 4_000_000].map(|h| product(5, 2, h, |from| from, run))
    }
}
