//! An `all_reduce` of what the system computes after it added up the parts.
//!
//! ```text
//! the system   all_reduce a.p, all_reduce b.p, y = a + b            the run   y.p = a.p + b.p, all_reduce y.p
//! the system   all_reduce a.p, y = a * w                            the run   y.p = a.p * w, all_reduce y.p
//! ```

use moonlet_same::Id;
use crate::piece::Piece;
use crate::piece::digit::Fixed;
use crate::run::Run;
use crate::system::{Exchange, Moves};

impl Run<'_> {
    /// `false` if the system does not get one of these `results` from sums that it adds up between the same ranks and that none of them did.
    pub(super) fn reduce_of_sum(&mut self, calls: &[(usize, usize)], results: &[Piece]) -> bool {
        let lines = results.iter().find_map(|a| self.sums_in(calls, a.of, &a.fixed));
        let Some(mut lines) = lines else { return false };
        lines.sort_unstable();
        lines.dedup();
        self.take(calls, lines[0]);
        calls.iter().for_each(|(r, _)| self.ranks[*r].done.extend(&lines));
        self.did_in_one(calls, &lines, if lines.len() > 1 { "one `all_reduce` of a sum" } else { "an `all_reduce` at a later step" });
        true
    }

    /// The exchanges after which these ranks have the value, if they can come after the steps that compute it from their results.
    fn sums_in(&self, calls: &[(usize, usize)], of: Id, piece: &Fixed) -> Option<Vec<usize>> {
        let step = self.program.step_of(of)?;
        let of_part = |k: &usize| {
            let (id, axes) = (step.reads[*k], self.program.axes(step.reads[*k]));
            let own: Fixed = piece.iter().filter(|(d, _)| axes.iter().any(|a| a.0 == d.axis)).map(|(d, n)| (d.clone(), *n)).collect();
            let fits = |x: &Exchange| x.moves == Moves::Reduce && x.of == id && calls.iter().all(|(r, _)| x.pieces[*r] == own);
            self.line(calls, fits).map(|k| vec![k]).or_else(|| self.lines_over(calls, fits)).or_else(|| self.sums_in(calls, id, &own))
        };
        // in a product only one of the two can be a part of a sum
        let mut groups = step.linear.iter().filter_map(|group| group.iter().map(of_part).collect::<Option<Vec<_>>>());
        let found = groups.next().filter(|_| groups.next().is_none())?;
        Some(found.concat())
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    /// `y = sum(x) + sum(z)` over two ranks, and `last` of it.
    fn system(last: &str) -> String {
        format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {{t:6/chip, h:4}} f32
  chip:ld2: load z ← ext → z : {{t:6/chip, h:4}} f32
  chip:ld3: load w ← ext → w : {{h:4}} f32 ^
  chip:e1: sum x[t/chip, h] over=t → a.p : {{h:4}} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce a.p group=chip op=sum order=[0 1] → a : {{h:4}} f32 ^  after(chip:e1)
  chip:e2: sum z[t/chip, h] over=t → b.p : {{h:4}} f32 +chip  after(chip:ld2)
  nvswitch:ar2: all_reduce b.p group=chip op=sum order=[0 1] → b : {{h:4}} f32 ^  after(chip:e2)
{last}
  return y
"#)
    }

    /// The program of both ranks: the two sums are `%3` and `%4`, and the result is `%9`.
    fn log(rank: usize, steps: &str) -> (String, String) {
        let at = 3 * rank;
        (rank.to_string(), format!(r#"moonlet recording 1
rank {rank} of 2
input x %0:float32[3,4]&0 at [{at},0]
input z %1:float32[3,4]&1 at [{at},0]
input w %2:float32[4]&2 at [0]
aten::sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:float32[4]&3 @ f.py:1
aten::sum(self=%1, dim=[0], keepdim=false, dtype=none) -> %4:float32[4]&4 @ f.py:2
{steps}
result %9 @ f.py:9
finished
"#))
    }

    const ADD: &str = "  chip:e3: add a[h], b[h] → y : {h:4} f32 ^  after(nvswitch:ar1, nvswitch:ar2)";
    const SCALED: &str = "  chip:e3: add a[h], b[h] → s : {h:4} f32 ^  after(nvswitch:ar1, nvswitch:ar2)\n  chip:e4: mul s[h], w[h] → y : {h:4} f32 ^  after(chip:e3, chip:ld3)";
    const CURVED: &str = "  chip:e3: silu a[h] → s : {h:4} f32 ^  after(nvswitch:ar1)\n  chip:e4: add s[h], b[h] → y : {h:4} f32 ^  after(chip:e3, nvswitch:ar2)";

    fn reduce(n: usize, line: usize) -> String {
        format!("begin {line} c10d::allreduce_(tensors=[!%{n}]) group 0 [0,1] reduce sum @ f.py:{line}\nwaited {line}")
    }

    fn add(a: usize, b: usize, out: usize, line: usize) -> String {
        format!("aten::add(self=%{a}, other=%{b}, alpha=1) -> %{out}:float32[4]&{out} @ f.py:{line}")
    }

    fn answer(last: &str, steps: &[String]) -> String {
        told(&system(last), &[0, 1].map(|r| log(r, &steps.join("\n"))))
    }

    #[test_case(ADD, &[add(3, 4, 9, 3), reduce(9, 4)]; "a sum")]
    #[test_case(SCALED, &[add(3, 4, 5, 3), "aten::mul(self=%5, other=%2) -> %9:float32[4]&9 @ f.py:4".into(), reduce(9, 5)]; "a product of a sum and a number of each cell")]
    #[test_case(SCALED, &[add(3, 4, 5, 3), reduce(5, 4), "aten::mul(self=%5, other=%2) -> %9:float32[4]&9 @ f.py:5".into()]; "a sum that is used later")]
    fn parts_can_be_added_before_the_ranks_add_them_up(last: &str, steps: &[String]) {
        let told = answer(last, steps);
        assert!(told.starts_with("matches") && told.contains("nvswitch:ar1") && told.contains("nvswitch:ar2"), "{told}");
    }

    #[test]
    fn a_part_can_be_multiplied_before_the_ranks_add_it_up() {
        let last = "  chip:e3: mul a[h], w[h] → s : {h:4} f32 ^  after(nvswitch:ar1, chip:ld3)\n  chip:e4: add s[h], b[h] → y : {h:4} f32 ^  after(chip:e3, nvswitch:ar2)";
        let told = answer(last, &["aten::mul(self=%3, other=%2) -> %5:float32[4]&5 @ f.py:3".into(), reduce(5, 4), reduce(4, 5), add(5, 4, 9, 6)]);
        assert!(told.starts_with("matches") && told.contains("an `all_reduce` at a later step, where the plan has the `all_reduce` `nvswitch:ar1`"), "{told}");
    }

    #[test_case(ADD, &[reduce(3, 3), add(3, 4, 9, 4), reduce(9, 5)]; "one part is whole already")]
    #[test_case(ADD, &[add(3, 4, 9, 3)]; "nobody adds up the parts")]
    #[test_case(ADD, &[add(3, 4, 9, 3), reduce(9, 4), reduce(9, 5)]; "the parts are added up twice")]
    #[test_case(ADD, &[add(3, 3, 9, 3), reduce(9, 4)]; "one part is there twice and the other is not")]
    #[test_case(CURVED, &["aten::silu(self=%3) -> %5:float32[4]&5 @ f.py:3".into(), add(5, 4, 9, 4), reduce(9, 5)]; "a curve between the sum and the exchange")]
    fn other_sums_are_still_different(last: &str, steps: &[String]) {
        let told = answer(last, steps);
        assert!(told.starts_with("different") && !told.contains("not understood") && !told.contains("waited"), "{told}");
    }

    #[test]
    fn a_part_that_is_used_alone_is_still_different() {
        let last = "  chip:e3: silu a[h] → s : {h:4} f32 ^  after(nvswitch:ar1)\n  chip:e4: add a[h], b[h] → t : {h:4} f32 ^  after(nvswitch:ar1, nvswitch:ar2)\n  chip:e5: add s[h], t[h] → y : {h:4} f32 ^  after(chip:e3, chip:e4)";
        let steps = |curved: usize| [add(3, 4, 5, 3), reduce(5, 4), format!("aten::silu(self=%{curved}) -> %6:float32[4]&6 @ f.py:5"), add(6, 5, 9, 6)];
        let told = answer(last, &steps(3));
        assert!(told.starts_with("different") && !told.contains("not understood") && !told.contains("waited"), "{told}");
    }

    const TWO_LEVELS: &str = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level rack = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {t:12/(node·chip), h:4} f32
  chip:ld2: load z ← ext → z : {t:12/(node·chip), h:4} f32
  chip:ld3: load w ← ext → w : {h:4} f32 ^
  chip:e1: sum x[t/(node·chip), h] over=t → a.p : {h:4} f32 +node +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce a.p group=chip op=sum order=[0 1] → a.c1 : {h:4} f32 +node ^chip  after(chip:e1)
  ib:ar2: all_reduce a.c1 group=node op=sum order=[0 1] → a : {h:4} f32 ^  after(nvswitch:ar1)
  chip:e2: sum z[t/(node·chip), h] over=t → b.p : {h:4} f32 +node +chip  after(chip:ld2)
  nvswitch:ar3: all_reduce b.p group=chip op=sum order=[0 1] → b.c3 : {h:4} f32 +node ^chip  after(chip:e2)
  ib:ar4: all_reduce b.c3 group=node op=sum order=[0 1] → b : {h:4} f32 ^  after(nvswitch:ar3)
  chip:e3: add a[h], b[h] → y : {h:4} f32 ^  after(ib:ar2, ib:ar4)
  return y
"#;

    /// Over all four ranks at once, or over the chips of a node and then over the nodes.
    #[test_case(|_| vec!["0 [0,1,2,3]"]; "in one step")]
    #[test_case(|r| vec![["1 [0,1]", "2 [2,3]"][r / 2], ["3 [0,2]", "4 [1,3]"][r % 2]]; "in two steps")]
    fn the_parts_of_two_levels(groups: fn(usize) -> Vec<&'static str>) {
        let logs = [0, 1, 2, 3].map(|r| {
            let sums = groups(r).iter().enumerate().map(|(n, g)| format!("begin {n} c10d::allreduce_(tensors=[!%9]) group {g} reduce sum @ f.py:4\nwaited {n}")).collect::<Vec<_>>();
            let (rank, log) = log(r, &[&[add(3, 4, 9, 3)][..], &sums].concat().join("\n"));
            (rank, log.replace("of 2", "of 4"))
        });
        let told = told(TWO_LEVELS, &logs);
        assert!(told.starts_with("matches") && ["nvswitch:ar1", "ib:ar2", "nvswitch:ar3", "ib:ar4"].iter().all(|l| told.contains(l)), "{told}");
    }
}
