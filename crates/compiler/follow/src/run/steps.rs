//! One exchange of a run for several steps of the system.
//!
//! ```text
//! the system   all_reduce y over the chips of a node, and then over the nodes      the run   all_reduce y over all ranks
//! ```
//!
//! That is another communication than in the system. If the levels were one, the system would have one step too, so the answer says how both can
//! be compared. It does not say so if that leads nowhere: if the run does another exchange over a part of the ranks, or if one level gives the ranks other pieces.

use moonlet::ValueName;
use std::collections::{BTreeSet, HashSet};
use crate::run::Run;
use crate::system::{Exchange, Program};

/// A call over more ranks than the line for which it was taken.
pub(super) struct Wide {
    pub(super) exchange: usize,
    pub(super) ranks: BTreeSet<usize>,
    /// What was said of it.
    pub(super) text: String,
}

impl Exchange {
    fn group(&self, r: usize) -> BTreeSet<usize> {
        self.groups[r].iter().copied().collect()
    }
}

impl Program {
    /// The lines that do together over `ranks` what the line `first` begins. Empty if there are none.
    fn steps(&self, first: usize, ranks: &BTreeSet<usize>) -> Vec<usize> {
        let x = &self.exchanges[first];
        let (mut met, mut steps, mut after) = (ranks.iter().map(|r| x.group(*r)).collect::<Vec<_>>(), vec![first], &x.after);
        for (k, y) in self.exchanges.iter().enumerate().skip(first + 1) {
            if met.iter().all(|m| m == ranks) {
                break;
            }
            if y.moves == x.moves && y.of == x.of && ranks.iter().all(|r| y.pieces[*r] == after[*r]) {
                met.iter_mut().for_each(|m| *m = m.iter().flat_map(|r| y.group(*r)).collect());
                steps.push(k);
                after = &y.after;
            }
        }
        if steps.len() > 1 && met.iter().all(|m| m == ranks) { steps } else { vec![] }
    }

    /// Whether every value would be in the same pieces if `ranks` were one level: each has all of an axis or one piece, in the order of the ranks.
    /// `between`: the lines that read what one level would not have.
    fn as_one_level(&self, ranks: &BTreeSet<usize>, between: &HashSet<usize>) -> bool {
        let gone = |name: &ValueName| between.iter().any(|k| self.exchanges[*k].reads == *name);
        self.names.values().flatten().filter(|(name, _)| !gone(name)).flat_map(|(_, ty)| &ty.axes).all(|a| {
            let numbers: Vec<usize> = ranks.iter().filter_map(|r| self.machine.piece(&a.split, *r).ok()).collect();
            numbers.windows(2).all(|n| n[0] == n[1]) || numbers.windows(2).all(|n| n[0] + 1 == n[1])
        })
    }
}

impl Run<'_> {
    /// Says how a run that does in one step what the system does in several can be compared.
    pub(super) fn say_one_level(&mut self) {
        let Some(n) = self.wide.first().map(|w| w.ranks.len()) else { return };
        let steps: Vec<Vec<usize>> = self.wide.iter().map(|w| self.program.steps(w.exchange, &w.ranks)).collect();
        let levels: BTreeSet<&BTreeSet<usize>> = self.wide.iter().map(|w| &w.ranks).collect();
        // a level has as many devices everywhere, one after the other
        let whole = levels.len() * n == self.ranks.len() && levels.iter().all(|l| l.len() == n && l.iter().zip(l.iter().skip(1)).all(|(a, b)| a + 1 == *b));
        if !whole || steps.iter().any(Vec::is_empty) {
            return;
        }
        let done: HashSet<usize> = steps.iter().flatten().copied().collect();
        let between: HashSet<usize> = steps.iter().flat_map(|s| &s[1..]).copied().collect();
        let inside = |x: &Exchange| levels.iter().any(|l| l.iter().any(|r| x.groups[*r].len() > 1 && x.group(*r).is_subset(l) && x.group(*r) != **l));
        let others = self.program.exchanges.iter().enumerate().any(|(k, x)| !done.contains(&k) && inside(x));
        let in_parts = self.ranks.iter().flat_map(|r| &r.started).any(|s| (2..n).contains(&s.group.ranks.len()));
        if others || in_parts || !levels.iter().all(|l| self.program.as_one_level(l, &between)) {
            return;
        }
        let first = &self.wide[0];
        if let Some((_, f)) = self.found.iter_mut().find(|(_, f)| f.text == first.text) {
            f.text += &format!(". The plan does this in {} steps, and the run in one over {n} ranks. To compare them, write these ranks as one level of the topology", steps[0].len());
        }
    }
}

#[cfg(test)]
mod tests {
    use test_case::test_case;
    use crate::run::tests::told;

    /// `y = x @ w` over four ranks, whose pieces of `hidden` have the numbers of `split`.
    fn system(split: &str) -> String {
        format!("\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {{tok:4, hidden:8/{split}}} f32
  chip:ld2: load w ← ext → w : {{hidden:8/{split}, ffn:3}} f32
  chip:m1: matmul x[tok, hidden/{split}], w[hidden/{split}, ffn] contract=hidden → y.p : {{tok:4, ffn:3}} f32 +node +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y.c1 : {{tok:4, ffn:3}} f32 +node ^chip  after(chip:m1)
  ib:ar2: all_reduce y.c1 group=node op=sum order=[0 1] → y : {{tok:4, ffn:3}} f32 ^  after(nvswitch:ar1)
  return y
")
    }

    /// The same, and then `z = y @ v`, which is added up over the two levels too.
    fn twice() -> String {
        system("(node·chip)").replace("  return y\n", "  chip:ld3: load v ← ext → v : {ffn:3, out:8/(node·chip)} f32
  chip:ld4: load u ← ext → u : {out:8/(node·chip), end:5} f32
  chip:m2: matmul y[tok, ffn], v[ffn, out/(node·chip)] contract=ffn → a : {tok:4, out:8/(node·chip)} f32  after(ib:ar2, chip:ld3)
  chip:m3: matmul a[tok, out/(node·chip)], u[out/(node·chip), end] contract=out → z.p : {tok:4, end:5} f32 +node +chip  after(chip:m2, chip:ld4)
  nvswitch:ar3: all_reduce z.p group=chip op=sum order=[0 1] → z.c3 : {tok:4, end:5} f32 +node ^chip  after(chip:m3)
  ib:ar4: all_reduce z.c3 group=node op=sum order=[0 1] → z : {tok:4, end:5} f32 ^  after(nvswitch:ar3)
  return z
")
    }

    fn sum(t: &str, number: usize, group: &str, line: usize) -> String {
        format!("begin {number} c10d::allreduce_(tensors=[!{t}]) group {group} reduce sum @ f.py:{line}\nwaited {number}\n")
    }

    const ALL: &str = "0 [0,1,2,3]";

    fn chips(r: usize) -> &'static str { ["1 [0,1]", "2 [2,3]"][r / 2] }
    fn nodes(r: usize) -> &'static str { ["3 [0,2]", "4 [1,3]"][r % 2] }

    fn first(r: usize, piece: usize, sums: &str) -> String {
        format!("moonlet log 1\nrank {r} of 4\ninput x %0:float32[4,2]&0 at [0,{0}]\ninput w %1:float32[2,3]&1 at [{0},0]\naten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1\n{sums}", 2 * piece)
    }

    fn second(r: usize, sums: &str) -> String {
        format!("aten::mm(self=%2, mat2=%3) -> %5:float32[4,2]&5 @ f.py:3\naten::mm(self=%5, mat2=%4) -> %6:float32[4,5]&6 @ f.py:4\n{sums}result %6\nfinished\n")
            .replacen("aten", &format!("input v %3:float32[3,2]&3 at [0,{0}]\ninput u %4:float32[2,5]&4 at [{0},0]\naten", 2 * r), 1)
    }

    fn answer(system: &str, log: impl Fn(usize) -> String) -> String {
        told(system, &[0, 1, 2, 3].map(|r| (r.to_string(), log(r))))
    }

    const HELP: &str = "The plan does this in 2 steps, and the run in one over 4 ranks. To compare them, write these ranks as one level of the topology";

    /// With `chip·node`, rank 1 has the piece 2, and one level would give it the piece 1.
    #[test_case("(node·chip)", [0, 1, 2, 3] => true; "the outer level counts most")]
    #[test_case("(chip·node)", [0, 2, 1, 3] => false; "the inner level counts most")]
    fn one_sum_over_all(split: &str, pieces: [usize; 4]) -> bool {
        let said = answer(&system(split), |r| first(r, pieces[r], &sum("%2", 0, ALL, 2)) + "result %2\nfinished\n");
        assert!(said.starts_with("different: rank 0 1 2 3, f.py:2: nvswitch:ar1 is over the ranks [0, 1, 2, 3], and over [0, 1] in the plan"), "{said}");
        said.contains(HELP)
    }

    #[test]
    fn the_steps_of_the_plan() {
        let said = answer(&system("(node·chip)"), |r| first(r, r, &(sum("%2", 0, chips(r), 2) + &sum("%2", 1, nodes(r), 2))) + "result %2\nfinished\n");
        assert!(said.starts_with("matches"), "{said}");
    }

    /// One level would have one step for both sums, so a run that does only the first one so fits neither plan.
    #[test_case(|_| sum("%6", 1, ALL, 5) => 1; "both in one step")]
    #[test_case(|r| sum("%6", 1, chips(r), 5) + &sum("%6", 2, nodes(r), 5) => 0; "the second one in two")]
    #[test_case(|_| String::new() => 0; "the second one left out")]
    fn two_sums(last: fn(usize) -> String) -> usize {
        let said = answer(&twice(), |r| first(r, r, &sum("%2", 0, ALL, 2)) + &second(r, &last(r)));
        assert!(said.starts_with("different"), "{said}");
        said.matches(HELP).count()
    }

    #[test]
    fn a_sum_that_is_done_again() {
        let said = answer(&system("(node·chip)"), |r| first(r, r, &(sum("%2", 0, ALL, 2) + &sum("%2", 1, nodes(r), 3))) + "result %2\nfinished\n");
        assert!(said.starts_with("different") && !said.contains(HELP), "{said}");
    }
}
