//! An input that a rank reads whole, although the system gives it only a piece.
//!
//! ```text
//! w = load()                                       the system has `load w : {h, o:8/chip}`
//! own = w.chunk(2, 1)[rank]
//! ```
//!
//! If the rank only cuts it, and goes on with what it loads in the system, this is no mistake, and it is told in a note. If it computes with more
//! cells than that, it does something else than the system, and what was said about the input stays. What it sends or returns is compared anyway.

use std::collections::BTreeMap;
use std::rc::Rc;
use moonlet::Type;
use moonlet_same::Id;
use crate::compute::Made;
use crate::compute::Proof;
use crate::log::Tensor;
use crate::Error;
use crate::inputs::names::listed;
use crate::message::Message;
use crate::piece::Piece;
use crate::run::{Run, State};
use crate::run::broadcast::{Bytes, Handed, Has};
use crate::run::count::width;

/// An input of which a rank read all cells, or got them from another rank.
pub(super) struct Whole {
    of: Id,
    /// What was said about it. Nothing if another rank handed it out, which has its own note.
    said: Vec<(Proof, Message)>,
    bytes: Bytes,
    /// Whether another rank handed it out.
    handed: bool,
    /// Whether the rank did more with it than to cut its piece.
    used: bool,
    /// What came out where it computed with it. `None` if that is not known.
    uses: Vec<Option<Vec<Id>>>,
    /// The cells that the rank has, that it loads in the system, and that there are.
    cells: [usize; 3],
}

impl Run<'_> {
    pub(super) fn read_whole(&mut self, r: usize, name: &str, of: Id, said: &Message, all: &Piece, dtype: &str) {
        let program = self.program;
        let own = program.loaded(name, r).iter().filter_map(|(_, ty)| Some(program.machine.local_shape(ty).ok()?.iter().product::<usize>())).max();
        let bytes = own.zip(width(dtype)).map(|(own, width)| [all.shape().iter().product::<usize>() * width, own * width]);
        let whole = self.ranks[r].whole.entry(name.into()).or_insert(Whole { of, said: vec![], bytes, handed: false, used: false, uses: vec![], cells: [all.shape().iter().product(), own.unwrap_or(0), all.shape().iter().product()] });
        whole.used |= whole.of != of;
        whole.said.push((Proof::Missing, said.clone()));
    }

    /// The rank has another piece of this input than in the system.
    pub(super) fn read_share(&mut self, r: usize, name: &str, of: Id, said: &Message, piece: &Piece, (ty, dtype): (&Type, &str)) -> Result<(), Error> {
        let all = ty.axes.iter().filter_map(|a| a.size.actual()).product();
        let cells = [piece.shape().iter().product(), self.program.machine.local_shape(ty)?.iter().product(), all];
        let bytes = width(dtype).map(|w| [cells[0] * w, cells[1] * w]);
        let whole = self.ranks[r].whole.entry(name.into()).or_insert(Whole { of, said: vec![], bytes, handed: false, used: false, uses: vec![], cells });
        whole.said.push((true.into(), said.clone()));
        Ok(())
    }

    /// Another rank handed out this input. That it has more cells than the system gives it is what the note says.
    pub(super) fn got_whole(&mut self, r: usize, name: &str, of: Id) {
        let before = self.ranks[r].whole.remove(name);
        if let Some(whole) = &before {
            self.unsay(r, whole);
        }
        let used = before.is_some_and(|w| w.used);
        self.ranks[r].whole.insert(name.into(), Whole { of, said: vec![], bytes: None, handed: true, used, uses: vec![None], cells: [0; 3] });
    }

    /// The inputs of which this tensor has cells that the rank has nowhere in the system.
    fn wide(&self, r: usize, t: &Tensor) -> Vec<(String, Id)> {
        let rank = &self.ranks[r];
        let Some(State::Is(all)) = rank.states.get(&t.id) else { return vec![] };
        // in the system the rank can have all of the value too, such as after an `all_gather`
        let there = |p: &Piece| self.program.there(p, r).is_some_and(|has| has != Has::Divided);
        rank.whole.iter().filter(|(_, w)| all.iter().any(|p| p.of == w.of && (w.cells[0] < w.cells[1] || !there(p)))).map(|(name, w)| (name.clone(), w.of)).collect()
    }

    /// An operation reads these tensors. If it only cuts an input or turns it, it makes pieces of the same input.
    pub(super) fn uses(&mut self, r: usize, operands: &[Rc<Tensor>], made: &[Made]) {
        if self.ranks[r].whole.is_empty() {
            return;
        }
        for (name, of) in operands.iter().flat_map(|t| self.wide(r, t)).collect::<Vec<_>>() {
            let cut = |m: &Made| matches!(m, Made::Value(Ok(all)) if all.iter().any(|p| p.of == of));
            if made.is_empty() || !made.iter().all(cut) {
                let ids = |m: &Made| if let Made::Value(Ok(all)) = m { Some(all.iter().map(|p| p.of).collect::<Vec<_>>()) } else { None };
                let use_of = if let [one] = made { ids(one) } else { None };
                let whole = self.ranks[r].whole.get_mut(&name).expect("it is one of these");
                whole.used = true;
                whole.uses.push(use_of);
            }
        }
    }

    /// Takes back what was said about an input that a rank has whole.
    fn unsay(&mut self, r: usize, whole: &Whole) {
        self.found.iter_mut().filter(|f| whole.said.iter().any(|(p, message)| *p == f.proof && f.says(message))).for_each(|f| f.finding.ranks.retain(|x| *x != r));
        self.found.retain(|f| !f.finding.ranks.is_empty());
    }

    /// At the end it is known which of these inputs were only cut. Gives the others that were handed out, with their ranks.
    pub(super) fn cut_wholes(&mut self) -> Vec<(usize, String)> {
        let (mut cut, mut used, mut moved) = (vec![], vec![], BTreeMap::<[usize; 3], BTreeMap<String, Vec<usize>>>::new());
        for r in 0..self.ranks.len() {
            for (name, whole) in std::mem::take(&mut self.ranks[r].whole).into_iter() {
                if self.is_only_moved(r, &whole) {
                    self.unsay(r, &whole);
                    moved.entry(whole.cells).or_default().entry(name).or_default().push(r);
                    continue;
                }
                match (whole.used, whole.handed) {
                    // the note for one that was only cut says that the rank has all of it
                    (false, false) if whole.cells[0] != whole.cells[2] => {}
                    (true, true) => used.push((r, name)),
                    (false, false) => {
                        self.unsay(r, &whole);
                        cut.push((name, whole.bytes));
                    }
                    _ => {}
                }
            }
        }
        for ([has, own, all], names) in moved {
            // the layers of a model say it once
            let mut by_ranks: BTreeMap<Vec<usize>, Vec<String>> = BTreeMap::new();
            names.into_iter().for_each(|(name, ranks)| by_ranks.entry(ranks).or_default().push(name));
            for (ranks, names) in by_ranks {
                let ranks = ranks.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" ");
                let has = if has == all { format!("all {all}") } else { format!("{has} of the {all}") };
                let own = if own == all { "all of them".into() } else { own.to_string() };
                self.notes.insert(format!("rank {ranks} have {has} cells of {}, and {own} in the plan", listed(names.iter().map(|n| n.as_str()))));
            }
        }
        for (name, bytes) in &cut {
            let all = cut.iter().filter(|c| c.0 == *name).count() == self.ranks.len();
            self.handed.push(Handed { how: "read", has: Has::Read, all, name: name.clone(), bytes: *bytes });
        }
        used
    }

    /// Whether the rank has more or less of an input only because it computes with it on the other side of an `all_gather` than the system.
    fn is_only_moved(&self, r: usize, whole: &Whole) -> bool {
        let p = self.program;
        let fits = |made: &Vec<Id>| self.moved.iter().filter(|m| m.rank == r).any(|m| {
            let ends = || m.given.iter().copied().chain([p.exchanges[m.exchange].of]);
            made.iter().any(|made| ends().any(|end| p.is_step_to(*made, whole.of, end)))
        });
        !whole.handed && !whole.uses.is_empty() && whole.uses.iter().all(|u| u.as_ref().is_some_and(fits))
    }

    /// Said after what is missing, which is not always said if there is something else.
    pub(super) fn used_wholes(&mut self, used: Vec<(usize, String)>) {
        for (r, name) in used {
            self.say_of_value(Proof::Missing, r, "", format!("computes with more of `{name}` than the piece that it has in the plan"));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    const TOPOLOGY: &str = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
"#;
    const NOTE: &str = "every device reads all of `w`, and only its piece in the plan. A rank reads 64 bytes, and in the plan it loads 32";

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
        let system = TOPOLOGY.to_string() + SCALED;
        let log = |k: usize| (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{}aten::mul(self=%1, other=0.5) -> %2:float32[2,4]&2 @ f.py:2
result %2 @ f.py:3
finished
"#, starts[k]));
        told(&system, &[log(0), log(1)])
    }

    #[test]
    fn only_some_ranks_read_all() {
        let said = scaled([read(0, true) + &rows(0), read(1, false)]);
        assert_eq!(said, "matchessome devices read all of `w`, and only their pieces in the plan. A rank reads 64 bytes, and in the plan it loads 32");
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
            (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{}{rest} @ f.py:3
finished
"#, read(k, true)))
        };
        let said = told(&system, &[log(0), log(1)]);
        if said == format!("matches{NOTE}") { "matches".into() } else { first(&said).into() }
    }

    const SCALED: &str = "  chip:ld1: load w ← ext → w : {tok:4/chip, h:4} f32\n  chip:e1: scale w[tok/chip, h] by=0.5 → y : {tok:4/chip, h:4} f32  after(chip:ld1)\n  return y\n";
    const GATHERED: &str = r#"  chip:ld1: load w ← ext → w : {tok:4/chip, h:4} f32
  nvswitch:ag1: all_gather w group=chip axis=tok order=[0 1] → w.r : {tok:4, h:4} f32 ^  after(chip:ld1)
  chip:e1: scale w.r[tok, h] by=0.5 → y : {tok:4, h:4} f32 ^  after(nvswitch:ag1)
  return y
"#;
    const ZEROS: &str = "aten::zeros(size=[4, 4], dtype=none) -> %0:float32[4,4]&0 @ f.py:1\n";
    const BROADCAST: &str = "begin 0 c10d::broadcast_(tensors=[%0], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:1\nwaited 0\n";

    /// How rank `k` gets `w`: all ranks read it, or rank 0 hands all of it to the others.
    fn got(k: usize, handed: bool) -> String {
        match (handed, k) {
            (false, _) => read(k, true),
            (true, 0) => read(0, true) + BROADCAST,
            (true, _) => ZEROS.to_string() + BROADCAST,
        }
    }

    /// Each rank scales what it has of `w`, before or after the cut.
    #[test_case(true, false => "matches"; "handed out and cut")]
    #[test_case(true, true => "looks equal"; "handed out, and all of it scaled")]
    #[test_case(false, true => "looks equal"; "read, and all of it scaled")]
    fn scaled_whole(handed: bool, before: bool) -> String {
        let log = |k: usize| {
            let (from, to) = (2 * k, 2 * k + 2);
            let rest = if before {
                format!("aten::mul(self=%0, other=0.5) -> %1:float32[4,4]&1 @ f.py:2\naten::slice(self=%1, dim=0, start={from}, end={to}, step=1) -> %2:float32[2,4]&1 @ f.py:2\n")
            } else {
                rows(from) + "aten::mul(self=%1, other=0.5) -> %2:float32[2,4]&2 @ f.py:2\n"
            };
            (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{}{rest}result %2 @ f.py:3
finished
"#, got(k, handed)))
        };
        plain(&told(&(TOPOLOGY.to_string() + SCALED), &[log(0), log(1)]))
    }

    /// The answer without its notes.
    fn plain(said: &str) -> String {
        if said.starts_with("matches") { "matches".into() } else { first(said).into() }
    }

    /// In this plan every device has all of `w`, after an all_gather.
    #[test_case(false => "matches"; "all read it")]
    #[test_case(true => "matches"; "handed out")]
    fn scaled_after_the_gather(handed: bool) -> String {
        let log = |k: usize| (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{}{}begin 1 c10d::_allgather_base_(output_tensor=%2:float32[4,4]&2, input_tensor=%1) group 0 [0,1] @ f.py:2
waited 1
aten::mul(self=%2, other=0.5) -> %3:float32[4,4]&3 @ f.py:3
result %3 @ f.py:3
finished
"#, got(k, handed), rows(2 * k)));
        plain(&told(&(TOPOLOGY.to_string() + GATHERED), &[log(0), log(1)]))
    }

    /// The same without the all_gather: a broadcast can be there for it, which is not known.
    #[test_case(false => "different"; "all read it")]
    #[test_case(true => "unclear"; "handed out")]
    fn scaled_without_the_gather(handed: bool) -> String {
        let log = |k: usize| (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{}aten::mul(self=%0, other=0.5) -> %3:float32[4,4]&3 @ f.py:3
result %3 @ f.py:3
finished
"#, got(k, handed)));
        plain(&told(&(TOPOLOGY.to_string() + GATHERED), &[log(0), log(1)]))
    }

    /// Rank 0 reads all of `w` and hands out the pieces.
    #[test_case("" => "matches"; "each scales its piece")]
    #[test_case("aten::mul(self=%0, other=0.5) -> %7:float32[4,4]&7 @ f.py:2\naten::slice(self=%7, dim=0, start=0, end=2, step=1) -> %2:float32[2,4]&7 @ f.py:2\n" => "looks equal"; "rank 0 scales all of it")]
    fn scattered(root: &str) -> String {
        let log = |k: usize| {
            let own = "aten::zeros(size=[2, 4], dtype=none) -> %5:float32[2,4]&5 @ f.py:1\n";
            let (start, sent) = if k == 0 { (read(0, true) + &rows(0) + &rows(2).replace("%1", "%3"), "[[%1, %3]]") } else { (String::new(), "[]") };
            let scaled = if k == 0 && !root.is_empty() { root } else { "aten::mul(self=%5, other=0.5) -> %2:float32[2,4]&2 @ f.py:2\n" };
            (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{start}{own}begin 0 c10d::scatter_(output_tensors=[%5], input_tensors={sent}, root_rank=0) group 0 [0,1] @ f.py:1
waited 0
{scaled}result %2 @ f.py:3
finished
"#))
        };
        plain(&told(&(TOPOLOGY.to_string() + SCALED), &[log(0), log(1)]))
    }

    /// An all_gather that is left out after a broadcast is only said if nothing else is, and the whole input is nothing.
    #[test]
    fn a_missing_exchange_is_still_said() {
        let system = TOPOLOGY.to_string() + r#"  chip:ld1: load x ← ext → x : {tok:4/chip, h:4} f32
  chip:ld2: load w ← ext → w : {tok:4/chip, h:4} f32
  chip:e1: scale x[tok/chip, h] by=0.5 → a.s : {tok:4/chip, h:4} f32  after(chip:ld1)
  nvswitch:ag1: all_gather a.s group=chip axis=tok order=[0 1] → a : {tok:4, h:4} f32 ^  after(chip:e1)
  chip:e2: scale w[tok/chip, h] by=0.5 → y : {tok:4/chip, h:4} f32  after(chip:ld2)
  return a, y
"#;
        let log = |k: usize| {
            let x = if k == 0 { "input x %5:float32[4,4]&5 at [0,0]" } else { "aten::zeros(size=[4, 4], dtype=none) -> %5:float32[4,4]&5 @ f.py:1" };
            (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
{x}
begin 0 c10d::broadcast_(tensors=[%5], root_rank=0, root_tensor=0, config=none) group 0 [0,1] @ f.py:1
waited 0
aten::mul(self=%5, other=0.5) -> %6:float32[4,4]&6 @ f.py:1
{}{}aten::mul(self=%1, other=0.5) -> %2:float32[2,4]&2 @ f.py:2
result %6 @ f.py:3
result %2 @ f.py:3
finished
"#, read(k, true), rows(2 * k)))
        };
        let said = told(&system, &[log(0), log(1)]);
        assert!(said.starts_with("unclear") && said.contains("never does `nvswitch:ag1`"), "{said}");
    }

    /// The plan adds up what each device has of the sum over `h`. With all of `x` and `w`, each rank has the sum already.
    #[test_case(true, true => "matches"; "each its part, and the sum of them")]
    #[test_case(false, true => "different"; "the whole sum, added up once for each rank")]
    #[test_case(false, false => "different"; "the whole sum, and no all_reduce")]
    fn sums(cut: bool, reduce: bool) -> String {
        let system = TOPOLOGY.to_string() + r#"  chip:ld1: load x ← ext → x : {tok:3, h:4/chip} f32
  chip:ld2: load w ← ext → w : {h:4/chip, o:5} f32
  chip:m1: matmul x[tok, h/chip], w[h/chip, o] contract=h → y.p : {tok:3, o:5} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:3, o:5} f32 ^  after(chip:m1)
  return y
"#;
        let log = |k: usize| {
            let (from, to) = (2 * k, 2 * k + 2);
            let cuts = format!("aten::slice(self=%0, dim=1, start={from}, end={to}, step=1) -> %2:float32[3,2]&0 @ f.py:1\naten::slice(self=%1, dim=0, start={from}, end={to}, step=1) -> %3:float32[2,5]&1 @ f.py:1\n");
            let (cuts, x, w) = if cut { (&cuts[..], "%2", "%3") } else { ("", "%0", "%1") };
            let sum = if reduce { "begin 0 c10d::allreduce_(tensors=[%4], config=none) group 0 [0,1] reduce sum @ f.py:3\nwaited 0\n" } else { "" };
            (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[3,4]&0 at [0,0]
input w %1:float32[4,5]&1 at [0,0]
{cuts}aten::mm(self={x}, mat2={w}) -> %4:float32[3,5]&4 @ f.py:2
{sum}result %4 @ f.py:4
finished
"#))
        };
        let said = told(&system, &[log(0), log(1)]);
        if said.starts_with("matches") && said.contains("every device reads all of `w`, `x`, and only") { "matches".into() } else { first(&said).into() }
    }

    /// Two ranks divide the 4 rows of `x`, and gather it before or after the line `step`, which reads `b` or `w`.
    fn system(first: bool, load: &str, step: &str) -> String {
        let (own, all) = ("{t:4/chip, h:4} f32", "{t:4, h:4} f32 ^");
        let lines = if first {
            format!("  nvswitch:g1: all_gather x group=chip axis=t order=[0 1] → y : {all}  after(chip:l1)\n  chip:l2: load {load}\n  chip:e1: {step} → z : {all}  after(nvswitch:g1, chip:l2)\n")
        } else {
            format!("  chip:l2: load {load}\n  chip:e1: {step} → y : {own}  after(chip:l1, chip:l2)\n  nvswitch:g1: all_gather y group=chip axis=t order=[0 1] → z : {all}  after(chip:e1)\n")
        };
        format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:l1: load x ← ext → x : {own}
{lines}  return z
"#)
    }

    /// `more` stands before the result `%3`. `R` is the rank, and `S` its first row.
    fn run(system: &str, lines: &str, more: &str) -> String {
        let log = |r: usize| {
            let text = format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[2,4]&0 at [S,0]
{lines}{more}result %3
finished
"#);
            (format!("rank{r}.rec"), text.replace('S', &(2 * r).to_string()).replace('E', &(2 * r + 2).to_string()))
        };
        told(system, &[log(0), log(1)])
    }

    const PIECE: &str = "b ← ext → b : {t:4/chip} f32";
    const WHOLE: &str = "b ← ext → b : {t:4} f32 ^";
    const AFTER: &str = r#"input b %1:float32[4]&1 at [0]
begin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,4]&2, input_tensor=%0) group 0 [0,1] @ f.py:1
waited 0
aten::view(self=%1, size=[4, 1]) -> %4:float32[4,1]&1 @ f.py:2
aten::add(self=%2, other=%4, alpha=1) -> %3:float32[4,4]&3 @ f.py:2
"#;
    const BEFORE: &str = r#"input b %1:float32[2]&1 at [S]
aten::view(self=%1, size=[2, 1]) -> %4:float32[2,1]&1 @ f.py:1
aten::add(self=%0, other=%4, alpha=1) -> %2:float32[2,4]&2 @ f.py:1
begin 0 c10d::_allgather_base_(output_tensor=%3:float32[4,4]&3, input_tensor=%2) group 0 [0,1] @ f.py:2
waited 0
"#;
    const MORE: &str = "rank 0 1 have all 4 cells of `b`, and 2 in the plan";
    const LESS: &str = "rank 0 1 have 2 of the 4 cells of `b`, and all of them in the plan";

    #[test_case(false, AFTER, "" => format!("matches{MORE}"); "all of it, after the gather")]
    #[test_case(true, BEFORE, "" => format!("matches{LESS}"); "a piece of it, before the gather")]
    #[test_case(false, AFTER, "aten::exp(self=%1) -> %5:float32[4]&5 @ f.py:3\n" => "unclear"; "and for something else")]
    #[test_case(false, &AFTER.replace("other=%4, alpha=1", "other=%4, alpha=2"), "" => "different"; "twice as much")]
    #[test_case(true, &BEFORE.replace("float32[2]&1 at [S]", "float32[2]&1 at [1]"), "" => "different"; "a piece that begins elsewhere")]
    #[test_case(true, &BEFORE.replace("&1 at [S]", "&1"), "" => format!("matches{LESS}"); "a piece, and the recording does not say which")]
    fn a_bias_on_the_other_side(first: bool, lines: &str, more: &str) -> String {
        let (load, step) = if first { (WHOLE, "add y[t, h], b[t]") } else { (PIECE, "add x[t/chip, h], b[t/chip]") };
        let said = run(&system(first, load, step), lines, more);
        if said.starts_with("matches") { said } else { said.split(':').next().unwrap().into() }
    }

    /// Two of four ranks gather the rows, and the others have the other columns.
    #[test_case("input b %1:float32[4,4]&1 at [0,0]\nbegin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%0) group N [N0,N1] @ f.py:1\nwaited 0\naten::slice(self=%1, dim=1, start=C, end=D, step=1) -> %4:float32[4,2]&1 @ f.py:2
aten::add(self=%2, other=%4, alpha=1) -> %3:float32[4,2]&3 @ f.py:2\n" => "matchesrank 0 1 2 3 have all 16 cells of `b`, and 4 in the plan"; "all of it")]
    #[test_case("input b %1:float32[4,4]&1 at [0,0] of [4,4] axes t,h\nbegin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%0) group N [N0,N1] @ f.py:1\nwaited 0\naten::slice(self=%1, dim=1, start=C, end=D, step=1) -> %4:float32[4,2]&1 @ f.py:2
aten::add(self=%2, other=%4, alpha=1) -> %3:float32[4,2]&3 @ f.py:2\n" => "matchesrank 0 1 2 3 have all 16 cells of `b`, and 4 in the plan"; "all of it, and the recording says of how much")]
    #[test_case("input b %1:float32[4,2]&1 at [0,C]\nbegin 0 c10d::_allgather_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%0) group N [N0,N1] @ f.py:1\nwaited 0
aten::add(self=%2, other=%1, alpha=1) -> %3:float32[4,2]&3 @ f.py:2\n" => "matchesrank 0 1 2 3 have 8 of the 16 cells of `b`, and 4 in the plan"; "all rows of its columns")]
    #[test_case("input b %1:float32[4,2]&1 at [0,C]\naten::slice(self=%1, dim=0, start=S, end=E, step=1) -> %4:float32[2,2]&1 @ f.py:1\naten::add(self=%0, other=%4, alpha=1) -> %2:float32[2,2]&2 @ f.py:1
begin 0 c10d::_allgather_base_(output_tensor=%3:float32[4,2]&3, input_tensor=%2) group N [N0,N1] @ f.py:2\nwaited 0\n" => "different"; "all rows of its columns, and only cut")]
    fn a_bias_in_two_axes(lines: &str) -> String {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:l1: load x ← ext → x : {t:4/chip, h:4/node} f32
  chip:l2: load b ← ext → b : {t:4/chip, h:4/node} f32
  chip:e1: add x[t/chip, h/node], b[t/chip, h/node] → y : {t:4/chip, h:4/node} f32  after(chip:l1, chip:l2)
  nvswitch:g1: all_gather y group=chip axis=t order=[0 1] → z : {t:4, h:4/node} f32 ^chip  after(chip:e1)
  return z
"#;
        let log = |r: usize| {
            let (chip, node) = (r % 2, r / 2);
            let lines = lines.replace("N0", &(2 * node).to_string()).replace("N1", &(2 * node + 1).to_string()).replace("group N", &format!("group {node}")).replace("start=S, end=E", &format!("start={}, end={}", 2 * chip, 2 * chip + 2));
            let lines = lines.replace("start=C, end=D", &format!("start={}, end={}", 2 * node, 2 * node + 2)).replace("[0,C]", &format!("[0,{}]", 2 * node));
            (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 4
input x %0:float32[2,2]&0 at [{},{}]
{lines}result %3
finished
"#, 2 * chip, 2 * node))
        };
        let said = told(system, &[0, 1, 2, 3].map(log));
        if said.starts_with("matches") { said } else { said.split(':').next().unwrap().into() }
    }

    /// The rows of the product are gathered, and a rank multiplies with all of `w` where the plan divides `h`.
    #[test]
    fn a_weight_of_a_product() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:l1: load x ← ext → x : {t:4, h:4} f32 ^
  chip:l2: load w ← ext → w : {h:4, o:4/chip} f32
  chip:l3: load b ← ext → b : {t:4} f32 ^
  chip:m1: matmul x[t, h], w[h, o/chip] contract=h → d : {t:4, o:4/chip} f32  after(chip:l1, chip:l2)
  chip:e1: add d[t, o/chip], b[t] → e : {t:4, o:4/chip} f32  after(chip:m1, chip:l3)
  nvswitch:g1: all_gather e group=chip axis=o order=[0 1] → z : {t:4, o:4} f32 ^  after(chip:e1)
  return z
"#;
        let log = |r: usize| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
rank {r} of 2
input x %0:float32[4,4]&0 at [0,0]
input w %1:float32[4,4]&1 at [0,0]
input b %9:float32[4]&9 at [0]
aten::mm(self=%0, mat2=%1) -> %2:float32[4,4]&2 @ f.py:1
aten::slice(self=%2, dim=1, start={}, end={}, step=1) -> %4:float32[4,2]&2 @ f.py:2
aten::clone(self=%4, memory_format=none) -> %5:float32[4,2]&5 @ f.py:2
begin 0 c10d::allgather_(output_tensors=[[%6:float32[4,2]&6, %7:float32[4,2]&7]], input_tensors=[%5]) group 0 [0,1] @ f.py:3
waited 0
aten::cat(tensors=[%6, %7], dim=1) -> %8:float32[4,4]&8 @ f.py:3
aten::view(self=%9, size=[4, 1]) -> %10:float32[4,1]&9 @ f.py:4
aten::add(self=%8, other=%10, alpha=1) -> %3:float32[4,4]&3 @ f.py:4
result %3
finished
"#, 2 * r, 2 * r + 2));
        let said = told(system, &[log(0), log(1)]);
        assert!(!said.starts_with("matches") && said.contains("the input `w` has another shape than in the plan\n  run    [4, 4]\n             ^\n  plan   [4, 2]\n             ^"), "{said}");
    }
}
