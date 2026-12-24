//! An input that a rank reads whole, although the system gives it only a piece.
//!
//! ```text
//! w = load()                                       the system has `load w : {h, o:8/chip}`
//! own = w.chunk(2, 1)[rank]
//! ```
//!
//! If the rank only cuts it, and goes on with what it loads in the system, this is no mistake, and it is told in a note. If it computes with more
//! cells than that, it does something else than the system, and what was said about the input stays. What it sends or returns is compared anyway.

use std::rc::Rc;
use moonlet_same::Id;
use crate::compute::Made;
use crate::compute::Proof;
use crate::log::Tensor;
use crate::piece::Piece;
use crate::run::{Run, State};
use crate::run::broadcast::{Bytes, Handed, Has};
use crate::run::count::width;
use crate::run::spread::within;

/// An input of which a rank read all cells.
pub(super) struct Whole {
    of: Id,
    /// What was said about it.
    said: Vec<String>,
    bytes: Bytes,
    /// Whether the rank did more with it than to cut its piece.
    used: bool,
}

impl Run<'_> {
    pub(super) fn read_whole(&mut self, r: usize, name: &str, of: Id, said: &str, all: &Piece, dtype: &str) {
        let program = self.program;
        let own = program.loaded(name, r).iter().filter_map(|(_, ty)| Some(program.machine.local_shape(ty).ok()?.iter().product::<usize>())).max();
        let bytes = own.zip(width(dtype)).map(|(own, width)| [all.shape().iter().product::<usize>() * width, own * width]);
        let whole = self.ranks[r].whole.entry(name.into()).or_insert(Whole { of, said: vec![], bytes, used: false });
        whole.used |= whole.of != of;
        whole.said.push(said.into());
    }

    /// The inputs of which this tensor has cells that the rank does not load in the system.
    fn wide(&self, r: usize, t: &Tensor) -> Vec<(String, Id)> {
        let rank = &self.ranks[r];
        let Some(State::Is(all)) = rank.states.get(&t.id) else { return vec![] };
        let own = |name: &str, p: &Piece| self.program.loaded(name, r).iter().any(|(id, ty)| *id == p.of && self.program.fixed(ty, r).is_ok_and(|own| within(&p.fixed, &own)));
        rank.whole.iter().filter(|(name, w)| all.iter().any(|p| p.of == w.of && !own(name, p))).map(|(name, w)| (name.clone(), w.of)).collect()
    }

    /// An operation reads these tensors. If it only cuts an input or turns it, it makes pieces of the same input.
    pub(super) fn uses(&mut self, r: usize, operands: &[Rc<Tensor>], made: &[Made]) {
        if self.ranks[r].whole.is_empty() {
            return;
        }
        for (name, of) in operands.iter().flat_map(|t| self.wide(r, t)).collect::<Vec<_>>() {
            let cut = |m: &Made| matches!(m, Made::Value(Ok(all)) if all.iter().any(|p| p.of == of));
            if made.is_empty() || !made.iter().all(cut) {
                self.ranks[r].whole.get_mut(&name).expect("it is one of these").used = true;
            }
        }
    }

    /// Takes back what was said about an input that a rank has whole.
    pub(super) fn unsay(&mut self, r: usize, whole: &Whole) {
        self.found.iter_mut().filter(|(proof, f)| *proof == Proof::Missing && whole.said.contains(&f.text)).for_each(|(_, f)| f.ranks.retain(|x| *x != r));
        self.found.retain(|(_, f)| !f.ranks.is_empty());
    }

    /// At the end it is known which of these inputs were only cut.
    pub(super) fn cut_wholes(&mut self) {
        let mut cut = vec![];
        for r in 0..self.ranks.len() {
            for (name, whole) in std::mem::take(&mut self.ranks[r].whole).into_iter().filter(|w| !w.1.used) {
                self.unsay(r, &whole);
                cut.push((name, whole.bytes));
            }
        }
        for (name, bytes) in &cut {
            let all = cut.iter().filter(|c| c.0 == *name).count() == self.ranks.len();
            self.handed.push(Handed { how: "read", has: Has::Read, all, name: name.clone(), bytes: *bytes });
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    const TOPOLOGY: &str = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n";
    const NOTE: &str = "every device reads all of w, and only its piece in the plan. A rank reads 64 bytes, and in the plan it loads 32";

    /// What rank `k` reads: all of `w`, or only the piece of the plan.
    fn read(k: usize, whole: bool) -> String {
        if whole { "input w %0:float32[4,4]&0 at [0,0]\n".into() } else { format!("input w %1:float32[2,4]&0 at [{},0]\n", 2 * k) }
    }

    fn rows(start: usize) -> String {
        format!("aten::slice(self=%0, dim=0, start={start}, end={}, step=1) -> %1:float32[2,4]&0 @ f.py:1\n", start + 2)
    }

    const ACROSS: &str = "aten::slice(self=%0, dim=1, start=0, end=2, step=1) -> %5:float32[4,2]&0 @ f.py:1\naten::reshape(self=%5, shape=[2, 4]) -> %1:float32[2,4]&5 @ f.py:1\n";

    fn first(said: &str) -> &str {
        said.split([':', ',']).next().unwrap()
    }

    /// Each rank scales its rows. `cuts` are what the ranks take from the whole input.
    #[test_case([rows(0), rows(2)] => format!("matches{NOTE}"); "each its piece")]
    #[test_case([rows(2), rows(0)] => with |s: String| assert_eq!(first(&s), "different"); "each that of the other")]
    #[test_case([rows(0), rows(0)] => with |s: String| assert_eq!(first(&s), "different"); "one rank the wrong piece")]
    #[test_case([rows(0), rows(1)] => with |s: String| assert!(["different", "unclear"].contains(&first(&s)), "{s}"); "pieces that overlap")]
    #[test_case([rows(0), ACROSS.into()] => with |s: String| assert!(["different", "unclear"].contains(&first(&s)), "{s}"); "one rank along the other axis")]
    #[test_case([rows(0), "aten::mul(self=%0, other=2.0) -> %7:float32[4,4]&7 @ f.py:1\n".to_string() + &rows(2)] => with |s: String| assert!(s.starts_with("looks equal"), "{s}"); "one rank also computes with all of it")]
    fn cut(cuts: [String; 2]) -> String {
        scaled([0, 1].map(|k| read(k, true) + &cuts[k]))
    }

    fn scaled(starts: [String; 2]) -> String {
        let system = TOPOLOGY.to_string() + "  chip:ld1: load w ← ext → w : {tok:4/chip, h:4} f32\n  chip:e1: scale w[tok/chip, h] by=0.5 → y : {tok:4/chip, h:4} f32  after(chip:ld1)\n  return y\n";
        let log = |k: usize| (k.to_string(), format!("moonlet log 1\nrank {k} of 2\n{}aten::mul(self=%1, other=0.5) -> %2:float32[2,4]&2 @ f.py:2\nresult %2 @ f.py:3\nfinished\n", starts[k]));
        told(&system, &[log(0), log(1)])
    }

    #[test]
    fn only_some_ranks_read_all() {
        let said = scaled([read(0, true) + &rows(0), read(1, false)]);
        assert_eq!(said, "matchessome devices read all of w, and only their pieces in the plan. A rank reads 64 bytes, and in the plan it loads 32");
        assert_eq!(scaled([read(0, false), read(1, false)]), "matches");
        assert_eq!(first(&scaled([read(0, false), read(1, true) + &rows(0)])), "different");
    }

    /// The plan gathers `w`. The run needs all of it only for that, or returns what it read.
    #[test_case(true => "matches"; "gathers its piece")]
    #[test_case(false => "different"; "returns what it read")]
    fn gathered(gather: bool) -> String {
        let system = TOPOLOGY.to_string() + "  chip:ld1: load w ← ext → w : {tok:4/chip, h:4} f32\n  nvswitch:ag1: all_gather w group=chip axis=tok order=[0 1] → w.r : {tok:4, h:4} f32 ^  after(chip:ld1)\n  return w.r\n";
        let log = |k: usize| {
            let rest = if gather { rows(2 * k) + "begin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,4]&2, input_tensor=%1) group 0 [0,1] @ f.py:2\nwaited 0\nresult %2" } else { "result %0".into() };
            (k.to_string(), format!("moonlet log 1\nrank {k} of 2\n{}{rest} @ f.py:3\nfinished\n", read(k, true)))
        };
        let said = told(&system, &[log(0), log(1)]);
        if said == format!("matches{NOTE}") { "matches".into() } else { first(&said).into() }
    }

    /// An all_gather that is left out after a broadcast is only said if nothing else is, and the whole input is nothing.
    #[test]
    fn a_missing_exchange_is_still_said() {
        let system = TOPOLOGY.to_string() + "  chip:ld1: load x ← ext → x : {tok:4/chip, h:4} f32\n  chip:ld2: load w ← ext → w : {tok:4/chip, h:4} f32\n  chip:e1: scale x[tok/chip, h] by=0.5 → a.s : {tok:4/chip, h:4} f32  after(chip:ld1)\n  nvswitch:ag1: all_gather a.s group=chip axis=tok order=[0 1] → a : {tok:4, h:4} f32 ^  after(chip:e1)\n  chip:e2: scale w[tok/chip, h] by=0.5 → y : {tok:4/chip, h:4} f32  after(chip:ld2)\n  return a, y\n";
        let log = |k: usize| {
            let x = if k == 0 { "input x %5:float32[4,4]&5 at [0,0]" } else { "aten::zeros(size=[4, 4], dtype=none) -> %5:float32[4,4]&5 @ f.py:1" };
            (k.to_string(), format!("moonlet log 1\nrank {k} of 2\n{x}\nbegin 0 c10d::broadcast_(tensors=[%5], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:1\nwaited 0\naten::mul(self=%5, other=0.5) -> %6:float32[4,4]&6 @ f.py:1\n{}{}aten::mul(self=%1, other=0.5) -> %2:float32[2,4]&2 @ f.py:2\nresult %6 @ f.py:3\nresult %2 @ f.py:3\nfinished\n", read(k, true), rows(2 * k)))
        };
        let said = told(&system, &[log(0), log(1)]);
        assert!(said.starts_with("unclear") && said.contains("never does nvswitch:ag1"), "{said}");
    }

    /// The rank scales all of `w` and cuts the result. The numbers are right, but no device of the plan computes them all.
    #[test]
    fn computed_before_the_cut() {
        let system = TOPOLOGY.to_string() + "  chip:ld1: load w ← ext → w : {tok:4/chip, h:4} f32\n  chip:e1: scale w[tok/chip, h] by=0.5 → y : {tok:4/chip, h:4} f32  after(chip:ld1)\n  return y\n";
        let log = |k: usize| (k.to_string(), format!("moonlet log 1\nrank {k} of 2\n{}aten::mul(self=%0, other=0.5) -> %1:float32[4,4]&1 @ f.py:2\naten::slice(self=%1, dim=0, start={}, end={}, step=1) -> %2:float32[2,4]&1 @ f.py:2\nresult %2 @ f.py:3\nfinished\n", read(k, true), 2 * k, 2 * k + 2));
        assert_eq!(first(&told(&system, &[log(0), log(1)])), "looks equal");
    }

    /// The plan adds up what each device has of the sum over `h`. With all of `x` and `w`, each rank has the sum already.
    #[test_case(true, true => "matches"; "each its part, and the sum of them")]
    #[test_case(false, true => "different"; "the whole sum, added up once for each rank")]
    #[test_case(false, false => "different"; "the whole sum, and no all_reduce")]
    fn sums(cut: bool, reduce: bool) -> String {
        let system = TOPOLOGY.to_string() + "  chip:ld1: load x ← ext → x : {tok:3, h:4/chip} f32\n  chip:ld2: load w ← ext → w : {h:4/chip, o:5} f32\n  chip:m1: matmul x[tok, h/chip], w[h/chip, o] contract=h → y.p : {tok:3, o:5} f32 +chip  after(chip:ld1, chip:ld2)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:3, o:5} f32 ^  after(chip:m1)\n  return y\n";
        let log = |k: usize| {
            let (from, to) = (2 * k, 2 * k + 2);
            let cuts = format!("aten::slice(self=%0, dim=1, start={from}, end={to}, step=1) -> %2:float32[3,2]&0 @ f.py:1\naten::slice(self=%1, dim=0, start={from}, end={to}, step=1) -> %3:float32[2,5]&1 @ f.py:1\n");
            let (cuts, x, w) = if cut { (&cuts[..], "%2", "%3") } else { ("", "%0", "%1") };
            let sum = if reduce { "begin 0 c10d::allreduce_(tensors=[%4], config=none) group 0 [0,1] reduce sum @ f.py:3\nwaited 0\n" } else { "" };
            (k.to_string(), format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[3,4]&0 at [0,0]\ninput w %1:float32[4,5]&1 at [0,0]\n{cuts}aten::mm(self={x}, mat2={w}) -> %4:float32[3,5]&4 @ f.py:2\n{sum}result %4 @ f.py:4\nfinished\n"))
        };
        let said = told(&system, &[log(0), log(1)]);
        if said.starts_with("matches") && said.contains("every device reads all of w, x, and only") { "matches".into() } else { first(&said).into() }
    }
}
