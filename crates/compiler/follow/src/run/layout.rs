//! Whether the ranks have what they exchange in the same order in their memory, without gaps.
//!
//! ```text
//! y = m[:, :4]             the cells 0 1 2 3 . . 6 7 8 9 . .  of m
//! dist.all_reduce(y)       gloo adds up the first cells of the memory, 0 1 2 3 4 5 6 7
//! ```
//!
//! Gloo says nothing then, and the numbers are wrong. It is right if all ranks have their cells in one order, such as `w.t()` on every rank, and
//! for everything that is a copy: `all_gather`, and the functions of `torch.distributed._functional_collectives`. Of what is not understood here,
//! `reduce`, `broadcast`, `scatter`, `reduce_scatter` and `all_to_all_single` have the same mistake.

use crate::run::{Run, Started};

/// How far the next cell is in each dimension with several, or `None` if there are gaps. Without `strides`, the cells stand in their order.
fn steps(shape: &[usize], strides: Option<&[usize]>) -> Option<Vec<usize>> {
    let plain: Vec<usize> = (0..shape.len()).map(|k| shape[k + 1..].iter().product()).collect();
    let all: Vec<(usize, usize)> = strides.unwrap_or(&plain).iter().copied().zip(shape.iter().copied()).filter(|x| x.1 > 1).collect();
    let mut sorted = all.clone();
    sorted.sort_unstable();
    let mut next = 1;
    for (step, n) in sorted {
        if step != next {
            return None;
        }
        next *= n;
    }
    Some(all.into_iter().map(|x| x.0).collect())
}

impl Started {
    fn steps(&self) -> Option<Vec<usize>> {
        let t = self.sent.as_ref()?;
        steps(&t.shape, self.strides.iter().find(|s| s.0 == t.id).map(|s| &s.1[..]))
    }
}

impl Run<'_> {
    /// Whether this exchange can give wrong numbers because of where the cells are. A log that says nothing of it has nothing to look at.
    pub(super) fn scrambled(&self, calls: &[(usize, usize)]) -> bool {
        let all: Vec<&Started> = calls.iter().map(|(r, k)| &self.ranks[*r].started[*k]).collect();
        if all.len() < 2 || all[0].call.op != "c10d::allreduce_" || all.iter().all(|s| s.strides.is_empty()) {
            return false;
        }
        let first = all[0].steps();
        first.is_none() || all.iter().any(|s| s.steps() != first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::tests::told;
    use test_case::test_case;

    #[test_case(&[4, 6], &[6, 1] => Some(vec![6, 1]); "in their order")]
    #[test_case(&[4, 6], &[1, 4] => Some(vec![1, 4]); "turned")]
    #[test_case(&[4, 6], &[8, 1] => None; "gaps between the rows")]
    #[test_case(&[4, 6], &[12, 2] => None; "gaps between all cells")]
    #[test_case(&[4, 6], &[0, 1] => None; "one row that stands for all")]
    #[test_case(&[1, 6], &[99, 1] => Some(vec![1]); "one row")]
    #[test_case(&[4, 1], &[3, 1] => None; "one of several columns")]
    fn the_steps(shape: &[usize], strides: &[usize]) -> Option<Vec<usize>> {
        steps(shape, Some(strides))
    }

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4, hidden:4/chip} f32
  chip:ld2: load w ← ext → w : {hidden:4/chip, ffn:3} f32
  chip:m1: matmul x[tok, hidden/chip], w[hidden/chip, ffn] contract=hidden → y.p : {tok:4, ffn:3} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, ffn:3} f32 ^  after(chip:m1)
  return y
";

    /// What each rank says of the memory of `y`.
    #[test_case(["", ""] => "matches"; "nothing")]
    #[test_case([" strides %2=[1,4]", " strides %2=[1,4]"] => "matches"; "turned on both ranks")]
    #[test_case([" strides %2=[1,4]", ""] => "unclear"; "turned on one rank")]
    #[test_case([" strides %2=[5,1]", " strides %2=[5,1]"] => "unclear"; "gaps")]
    #[test_case(["", " strides %2=[5,1]"] => "unclear"; "gaps on one rank")]
    fn an_exchange(strides: [&str; 2]) -> String {
        let log = |k: usize| {
            let text = format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[4,2]&0 at [0,{0}]\ninput w %1:float32[2,3]&1 at [{0},0]
aten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1
begin 0 c10d::allreduce_(tensors=[!%2]) group 0 [0,1] reduce sum{1} @ f.py:2\nwaited 0\nresult %2\nfinished\n", 2 * k, strides[k]);
            (k.to_string(), text)
        };
        let said = told(SYSTEM, &[log(0), log(1)]);
        assert!(said == "matches" || said.contains(".contiguous()"), "{said}");
        said.split(':').next().unwrap().into()
    }
}
