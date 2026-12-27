//! A part of a sum that a rank uses before the ranks add up their parts, because it never does the `all_reduce` of the system.
//!
//! ```text
//! f.py:33   out = h @ down        every rank has only its part of this
//! f.py:39   x = x + out           and this reads it, which is where the values become wrong
//! ```
//!
//! What the log says of a missing call is only that it is not there. These two lines say where it belongs.

use crate::log::{Call, Tensor};
use crate::log::views::{VIEWS, only_views};
use crate::run::{Rank, Run, State};
use crate::run::end::NAMED;
use crate::system::{Exchange, Moves};
use moonlet_same::Id;
use std::collections::BTreeSet;

pub(super) struct Part {
    /// The first operation that made it.
    made: String,
    /// The first one that read it, and that did more than to give it another shape.
    read: Option<String>,
    /// Whether an exchange got it. Then it is not known here what is missing.
    sent: bool,
}

/// What to say of a sum that is never added up, and how to repair it.
pub(super) struct Unsummed {
    pub(super) place: String,
    pub(super) text: String,
    pub(super) help: String,
}

impl Rank {
    fn parts_in(&self, t: &Tensor) -> Vec<Id> {
        match self.states.get(&t.id) {
            Some(State::Is(all)) => all.iter().filter(|p| !p.sums.is_empty()).map(|p| p.of).collect(),
            _ => vec![],
        }
    }

    pub(super) fn reads_part(&mut self, call: &Call, t: &Tensor) {
        if !VIEWS.contains(&call.plain()) && !only_views(call.plain()) {
            self.uses_part(t, &call.place);
        }
    }

    pub(super) fn uses_part(&mut self, t: &Tensor, place: &str) {
        for id in self.parts_in(t) {
            if let Some(part) = self.parts.get_mut(&id).filter(|_| !place.is_empty()) {
                part.read.get_or_insert_with(|| place.into());
            }
        }
    }

    pub(super) fn sends_part(&mut self, t: &Tensor) {
        for id in self.parts_in(t) {
            self.parts.entry(id).or_insert_with(|| Part { made: String::new(), read: None, sent: true }).sent = true;
        }
    }

    pub(super) fn makes_part(&mut self, t: &Tensor, place: &str) {
        for id in self.parts_in(t) {
            self.parts.entry(id).or_insert_with(|| Part { made: place.into(), read: None, sent: false });
        }
    }
}

impl Run<'_> {
    /// `None` if the log does not show both lines.
    pub(super) fn unsummed(&self, r: usize, x: &Exchange) -> Option<Unsummed> {
        let part = self.ranks[r].parts.get(&x.of).filter(|p| x.moves == Moves::Reduce && !p.sent && !p.made.is_empty())?;
        let (made, read) = (&part.made, part.read.as_ref()?);
        let groups: BTreeSet<&Vec<usize>> = x.groups.iter().filter(|g| g.len() > 1).collect();
        let more = if groups.len() > NAMED { ", …" } else { "" };
        let over = groups.iter().take(NAMED).map(|g| format!("{g:?}")).collect::<Vec<_>>().join(", ");
        let used = if read == made { "the same line uses it".to_string() } else { format!("{read} uses it") };
        Some(Unsummed {
            place: made.clone(),
            text: format!("`{}` is only this rank's part of a sum, and {used} before an `{}` adds up the parts. The run never does that one, `{}` in the plan", x.reads, x.moves.name(), x.line),
            help: format!("add up what {made} makes with an `{}` over the ranks {over}{more}, before {}", x.moves.name(), if read == made { "it is used".to_string() } else { format!("{read} uses it") }),
        })
    }
    /// If the sum is the result itself, that is said of the same line, and this says why.
    pub(super) fn only_unsummed(&mut self, r: usize, made: &str) {
        self.found.iter_mut().filter(|f| f.is_part_at(made)).for_each(|f| f.finding.ranks.retain(|x| *x != r));
        self.found.retain(|f| !f.finding.ranks.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    const SYSTEM: &str = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:4/chip} f32
  chip:ld2: load b ← ext → b : {} f32 ^
  chip:e1: sum x[h/chip] over=h → s.p : {} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {} f32 ^  after(chip:e1)
  chip:e2: add s[], b[] → y : {} f32 ^  after(nvswitch:ar1, chip:ld2)
  return y
"#;

    fn said(run: &str) -> String {
        let log = |k: usize| (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[2]&0 at [{}]
input b %1:float32[]&1
aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %2:float32[]&2 @ f.py:1
{run}finished
"#, 2 * k));
        told(SYSTEM, &[log(0), log(1)]).split("; ").next().unwrap().into()
    }

    const REDUCE: &str = "begin 0 c10d::allreduce_(tensors=[%2]) group 0 [0,1] reduce sum @ f.py:2\nwaited 0\n";

    const ADD: &str = "aten::add(self=%2, other=%1, alpha=1) -> %3:float32[]&3 @ f.py:3\nresult %3 @ f.py:9\n";

    #[test_case(&[REDUCE, ADD].concat() => "matches"; "added up")]
    #[test_case(ADD => "different: rank 0 1, f.py:1: `s.p` is only this rank's part of a sum, and f.py:3 uses it before an `all_reduce` adds up the parts. The run never does that one, `nvswitch:ar1` in the plan"; "never added up")]
    #[test_case(&["aten::view(self=%2, size=[]) -> %4:float32[]&2 @ f.py:2\n", &ADD.replace("%2", "%4")].concat() => "different: rank 0 1, f.py:1: `s.p` is only this rank's part of a sum, and f.py:3 uses it before an `all_reduce` adds up the parts. The run never does that one, `nvswitch:ar1` in the plan"; "a view is no use of it")]
    #[test_case(&ADD.replace("f.py:3", "f.py:1") => "different: rank 0 1, f.py:1: `s.p` is only this rank's part of a sum, and the same line uses it before an `all_reduce` adds up the parts. The run never does that one, `nvswitch:ar1` in the plan"; "all in one line")]
    #[test_case(&[&REDUCE.replace("sum", "max"), ADD].concat() => "different: rank 0 1, f.py:2: `all_reduce` computes `max`, and `s` is a sum"; "an exchange that does something else with it")]
    fn a_part_of_a_sum(run: &str) -> String {
        said(run)
    }

    /// The missing `all_reduce` is the reason, so that the same line uses the part too early is not said again.
    #[test]
    fn a_part_that_is_used_in_the_line_of_the_result() {
        let line = ADD.replace("f.py:3", "f.py:1").replace("f.py:9", "f.py:1");
        let log = |k: usize| (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[2]&0 at [{}]
input b %1:float32[]&1
aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %2:float32[]&2 @ f.py:1
{line}finished
"#, 2 * k));
        let said = told(SYSTEM, &[log(0), log(1)]);
        assert!(said.contains("`s.p` is only this rank's part") && !said.contains("the ranks added up their parts"), "{said}");
    }

    /// Two sums, and neither is added up: the one that comes first in the log is said first.
    #[test]
    fn two_sums() {
        let system = SYSTEM.split("  chip:e2").next().unwrap().to_string()
            + r#"  chip:e3: mul x[h/chip], x[h/chip] → q : {h:4/chip} f32  after(chip:ld1)
  chip:e4: sum q[h/chip] over=h → t.p : {} f32 +chip  after(chip:e3)
  nvswitch:ar2: all_reduce t.p group=chip op=sum order=[0 1] → t : {} f32 ^  after(chip:e4)
  chip:e5: mul s[], t[] → y : {} f32 ^  after(nvswitch:ar1, nvswitch:ar2)
  return y
"#;
        let system = system.replace("  chip:ld2: load b ← ext → b : {} f32 ^\n", "");
        let log = |k: usize| (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[2]&0 at [{}]
aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %1:float32[]&1 @ f.py:1
aten::mul(self=%0, other=%0) -> %2:float32[2]&2 @ f.py:2
aten::sum(self=%2, dim=[0], keepdim=false, dtype=none) -> %3:float32[]&3 @ f.py:3
aten::mul(self=%1, other=%3) -> %4:float32[]&4 @ f.py:4
result %4 @ f.py:9
finished
"#, 2 * k));
        let said = told(&system, &[log(0), log(1)]);
        let places: Vec<&str> = said.split("rank 0 1, ").skip(1).map(|f| f.split(": ").next().unwrap()).collect();
        assert_eq!(places[..2], ["f.py:1", "f.py:3"], "{said}");
    }

    /// What two readers get from one wrong line is one mistake, but the line can also do two things that are wrong.
    #[test_case("aten::mul(self=%2, other=3) -> %4:float32[]&4 @ f.py:3\n", "%3" => 1; "one mistake")]
    #[test_case("aten::mul(self=%2, other=3) -> %4:float32[]&4 @ f.py:3\naten::mul(self=%2, other=5) -> %5:float32[]&5 @ f.py:3\n", "%5" => 2; "two in one line")]
    fn a_wrong_line_with_two_readers(line: &str, result: &str) -> usize {
        let wrong = [REDUCE, line, &ADD.replace("%2", "%4").replace("f.py:3", "f.py:4"), &format!("result {result} @ f.py:10\n")].concat();
        let log = |k: usize| (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[2]&0 at [{}]
input b %1:float32[]&1
aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %2:float32[]&2 @ f.py:1
{wrong}finished
"#, 2 * k));
        told(SYSTEM, &[log(0), log(1)]).matches(" comes from this").count()
    }
}
