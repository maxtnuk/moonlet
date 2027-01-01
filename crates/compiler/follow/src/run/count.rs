//! How often a rank communicates, where it is not known what.
//!
//! If one operation before each `all_reduce` is not understood, no value that they add up is known, and one that is missing would not be
//! noticed. Their number still is:
//!
//! ```text
//! all_reduce of 384 cells over the ranks [0, 1] is done 11 times, and 12 times in the system (nvswitch:ar1, nvswitch:ar2, and 10 more)
//! ```
//!
//! A program can send several values at once, or one in parts, and be right with another number. Then it sends as much as the system. So the
//! difference is sure only if it sends fewer cells and fewer bytes in all, and nothing that the log does not show can have sent the rest.

use moonlet::codes;
use std::collections::{BTreeMap, BTreeSet};
use crate::log::{Event, Log, Tensor};
use crate::ranks;
use crate::system::{Moves, Program};
use moonlet::counted;

/// What one rank sends in one call.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Sent {
    pub(crate) moves: Moves,
    pub(crate) ranks: BTreeSet<usize>,
    pub(crate) cells: usize,
}

/// A number of exchanges that is not that of the system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Counted {
    pub(crate) sure: bool,
    /// `` `all_reduce` of 6 cells over the ranks [0, 1] ``
    pub(crate) what: String,
    /// In the run, and in the plan.
    pub(crate) times: [String; 2],
    lines: String,
}

impl Counted {
    pub(crate) fn text(&self) -> String {
        format!("{} is done {}, and {} in the plan ({})", self.what, self.times[0], self.times[1], self.lines)
    }
}

/// The bytes of a cell, of the types whose cells stand alone.
pub(crate) fn width(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "complex128" => 16,
        "float64" | "int64" | "complex64" => 8,
        "float32" | "int32" => 4,
        "float16" | "bfloat16" | "int16" => 2,
        "int8" | "uint8" | "bool" => 1,
        _ => return None,
    })
}

impl Log {
    /// Whether the log shows all that a rank sends: no library that it does not show has its cells, and no operation comes from elsewhere.
    pub(crate) fn shows_all(&self) -> bool {
        self.events.iter().all(|e| match e {
            Event::Op { call, .. } => matches!(call.op.split_once("::"), Some(("aten" | "c10d" | "_c10d_functional", _))),
            _ => true,
        })
    }
}

impl Program {
    /// The numbers that are not those of the system. `run`: what this rank sends, and the tensor.
    /// `complete`: whether these are all of its calls.
    pub(crate) fn counted(&self, rank: usize, run: &[(Sent, &Tensor)], complete: bool) -> Vec<Counted> {
        let mut system: BTreeMap<Sent, Vec<String>> = BTreeMap::new();
        let (later, mut cells, mut bytes) = (self.steps_after(rank), 0, 0);
        for (k, x) in self.exchanges.iter().enumerate().filter(|(_, x)| x.groups[rank].len() > 1) {
            let sent = Sent { moves: x.moves, ranks: x.groups[rank].iter().copied().collect(), cells: x.cells };
            // a run can do several steps in one, which sends no more than the first
            if !later.contains(&k) {
                (cells, bytes) = (cells + x.cells, bytes + x.bytes);
            }
            system.entry(sent).or_default().push(x.line.to_string());
        }
        let in_run: usize = run.iter().map(|(s, _)| s.cells).sum();
        let bytes_in_run: Option<usize> = run.iter().map(|(s, t)| Some(s.cells * width(&t.dtype)?)).sum();
        // a run can leave out the padding
        let less = complete && !self.exchanges.iter().any(|x| x.padded) && in_run < cells && bytes_in_run.is_some_and(|n| n < bytes);
        let times = |n: usize| match n {
            0 => "never".to_string(),
            1 => "once".into(),
            n => format!("{n} times"),
        };
        let each = system.iter().filter_map(|(s, lines)| {
            let n = run.iter().filter(|(r, _)| r == s).count();
            let more = if lines.len() > 3 { format!(", and {} more", lines.len() - 2) } else { String::new() };
            let some = codes(&lines[..if lines.len() > 3 { 2 } else { lines.len() }]);
            (n != lines.len()).then(|| Counted {
                sure: less && n < lines.len(),
                what: format!("`{}` of {} over the ranks {}", s.moves.name(), counted(s.cells, "cell"), ranks::group(&s.ranks)),
                times: [times(n), times(lines.len())],
                lines: format!("{some}{more}"),
            })
        });
        each.collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer};
    use moonlet::System;
    use test_case::test_case;

    /// Two values of 6 cells are added up.
    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load a ← ext → a : {t:6, k:4/chip} f32
  chip:ld2: load b ← ext → b : {k:4/chip} f32
  chip:m1: matmul a[t, k/chip], b[k/chip] contract=k → c.p : {t:6} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce c.p group=chip op=sum order=[0 1] → c : {t:6} f32 ^  after(chip:m1)
  chip:m2: mul c[t], a[t, k/chip] → d : {t:6, k:4/chip} f32  after(nvswitch:ar1)
  chip:m3: matmul d[t, k/chip], b[k/chip] contract=k → e.p : {t:6} f32 +chip  after(chip:m2)
  nvswitch:ar2: all_reduce e.p group=chip op=sum order=[0 1] → e : {t:6} f32 ^  after(chip:m3)
  return e
";

    fn unknown(id: usize, of: &str) -> String {
        format!("aten::take(self=%0:float32[6,2]&0, index=?Tensor) -> %{id}:{of}&{id} @ f.py:{id}\n")
    }

    fn reduce(work: usize, id: usize) -> String {
        format!("begin {work} c10d::allreduce_(tensors=[%{id}]) group 0 [0,1] reduce sum @ f.py:9\nwaited {work}\n")
    }

    fn once(of: &str) -> String {
        unknown(5, of) + &reduce(0, 5)
    }

    const ONCE: &str = "`all_reduce` of 6 cells over the ranks [0, 1] is done once, and 2 times in the plan (`nvswitch:ar1`, `nvswitch:ar2`)";

    const NEVER: &str = "`all_reduce` of 6 cells over the ranks [0, 1] is done never, and 2 times in the plan (`nvswitch:ar1`, `nvswitch:ar2`)";

    /// The system returns `c` and `a`, in this order.
    #[test_case(&["result %5", "result %0"] => vec!["matches"]; "both")]
    #[test_case(&["result %0", "result %5"] => vec!["unclear", "`a`, and `c` in the plan", "`c`, and `a` in the plan"]; "in another order")]
    #[test_case(&["result %5"] => vec!["unclear", "the recording does not say which tensor is the result `a`"]; "one is missing")]
    #[test_case(&["result %5", "result %0", "result %0"] => vec!["unclear", "this is result number 3, but the plan returns 2"]; "one too many")]
    fn several_results(said: &[&str]) -> Vec<&'static str> {
        let system = SYSTEM.split_once("  chip:m2").unwrap().0.to_string() + "  return c, a\n";
        let log = |r: usize| {
            let run = format!("input a %0:float32[6,2]&0 at [0,{0}]\ninput b %1:float32[2]&1 at [{0}]\naten::mv(self=%0, vec=%1) -> %5:float32[6]&5 @ f.py:1\n", 2 * r) + &reduce(0, 5);
            (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
{run}{}finished
"#, said.iter().map(|l| format!("{l} @ f.py:20\n")).collect::<String>()))
        };
        let found = follow(&moonlet::System::parse("s", &system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap();
        let (answer, all) = match &found {
            Answer::Matches(_) | Answer::MatchesIf(..) => ("matches", String::new()),
            Answer::Different(all) => ("different", format!("{all:?}")),
            Answer::LooksEqual(all) => ("looks equal", format!("{all:?}")),
            Answer::Unclear(all) => ("unclear", format!("{all:?}")),
        };
        let texts = ["`a`, and `c` in the plan", "`c`, and `a` in the plan", "the recording does not say which tensor is the result `a`", "this is result number 3, but the plan returns 2"];
        std::iter::once(answer).chain(texts.into_iter().filter(|t| all.contains(t))).collect()
    }

    /// Nothing that is added up is known in any of them.
    #[test_case(once("float32[6]") => ("different", Some(ONCE.into())); "one is missing")]
    #[test_case(once("float32[1,6]") => ("different", Some(ONCE.into())); "another shape")]
    #[test_case(once("float32[6]") + &unknown(6, "float32[6]") + &reduce(1, 6) => ("unclear", None); "as many")]
    #[test_case(once("float32[12]") => ("unclear", Some(NEVER.into())); "both in one call")]
    #[test_case(once("float64[6]") => ("unclear", Some(ONCE.into())); "two numbers in the bytes of one")]
    #[test_case(once("float16[12]") => ("unclear", Some(NEVER.into())); "both in one call and a smaller type")]
    #[test_case(once("float8_e4m3fn[6]") => ("unclear", Some(ONCE.into())); "a type whose bytes are not known")]
    #[test_case(once("float32[6]") + "torch::numpy(self=%5) -> none @ f.py:3\n" => ("unclear", Some(ONCE.into())); "another library has the cells")]
    #[test_case(once("float32[6]") + "mine::send(self=%5) -> none @ f.py:3\n" => ("unclear", Some(ONCE.into())); "an operation from elsewhere")]
    #[test_case(once("float32[6]") + "begin 1 c10d::allreduce_coalesced_(tensors=[%5]) group 0 [0,1] reduce sum @ f.py:9\nwaited 1\n" => ("unclear", None); "a collective that is not known")]
    #[test_case([5, 6, 7].map(|k| unknown(k, "float32[6]") + &reduce(k, k)).concat() => ("unclear", Some(ONCE.replace("once", "3 times"))); "one more")]
    #[test_case(once("float32[6]") + &unknown(6, "float32[6]") + &reduce(1, 6).replace("0 [0,1]", "own [RANK]") => ("different", Some(ONCE.into())); "one more in a group of one rank")]
    #[test_case(once("float32[6]") + "begin 1 c10d::broadcast_(tensors=[%5], root_rank=0, root_tensor=0, config=none) group own [RANK] @ f.py:9\nwaited 1\n" => ("different", Some(ONCE.into())); "a broadcast in a group of one rank")]
    #[test_case(unknown(5, "float32[6]") + &reduce(0, 5).replace("0 [0,1]", "own [RANK]") => ("different", None); "only in a group of one rank")]
    fn what_a_number_says(run: String) -> (&'static str, Option<String>) {
        let log = |r: usize| {
            let inputs = format!("input a %0:float32[6,2]&0 at [0,{0}]\ninput b %1:float32[2]&1 at [{0}]\n", 2 * r);
            let run = run.replace("RANK", &r.to_string());
            (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
{inputs}{run}{}result %9 @ f.py:20
finished
"#, unknown(9, "float32[6]")))
        };
        let (answer, found) = match follow(&System::parse("s", SYSTEM).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => ("matches", vec![]),
            Answer::Different(f) => ("different", f),
            Answer::LooksEqual(f) => ("looks equal", f),
            Answer::Unclear(f) => ("unclear", f),
        };
        // a mistake for sure is said first, and otherwise what is not understood
        let at = found.iter().position(|f| f.text.contains(" is done "));
        assert!(at.is_none_or(|k| (k == 0) == found[k].sure), "{found:?}");
        (answer, at.map(|k| found[k].text.clone()))
    }

    /// Of two kinds of exchange none is known, and why is said first.
    #[test]
    fn several_numbers_are_one_line() {
        let system = SYSTEM.replace("  return e\n", r#"  chip:m4: matmul a[t, k/chip], b[k/chip] contract=k → u.p : {t:6} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar3: all_reduce u.p group=chip op=sum order=[0 1] → u : {t:6} f32 ^  after(chip:m4)
  nvswitch:ag1: all_gather b group=chip axis=k order=[0 1] → g : {k:4} f32 ^  after(chip:ld2)
  return e, u, g
"#);
        let log = |r: usize| {
            let inputs = format!("input a %0:float32[6,2]&0 at [0,{0}]\ninput b %1:float32[2]&1 at [{0}]\n", 2 * r);
            let results: String = [(6, "float32[6]"), (7, "float32[6]"), (8, "float32[4]")].iter().map(|(id, of)| unknown(*id, of) + &format!("result %{id} @ f.py:20\n")).collect();
            (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
{inputs}{}{}{results}finished
"#, unknown(5, "float64[12]"), reduce(0, 5)))
        };
        let Answer::Unclear(found) = follow(&System::parse("s", &system).unwrap(), &[log(0), log(1)], &moonlet::ops::known()).unwrap() else { panic!("it is unclear") };
        let at = found.iter().position(|f| f.text.contains("kinds of exchange are done another number of times than in the plan")).unwrap();
        assert!(at > 0 && found.iter().all(|f| !f.text.contains(" is done ")), "{found:?}");
    }
}
