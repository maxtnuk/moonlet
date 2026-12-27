//! Whether the ranks have what they exchange in the same order in their memory, without gaps.
//!
//! ```text
//! y = m[:, :4]             the cells 0 1 2 3 . . 6 7 8 9 . .  of m
//! dist.all_reduce(y)       gloo adds up the first cells of the memory, 0 1 2 3 4 5 6 7
//! ```
//!
//! Gloo says nothing then, and the numbers are wrong. It is right if all ranks have their cells in one order, such as `w.t()` on every rank, and
//! for everything that is a copy: `all_gather`, and the functions of `torch.distributed._functional_collectives`. Of what is not understood here,
//! `reduce` has the same mistake.
//!
//! A log from before the line had `strides` does not say that a tensor has gaps, and is taken to have none.

use crate::log::Tensor;
use crate::message::Message;
use crate::run::{Run, Started};

/// How far the next cell is in each dimension with several: `[1, 2]` for `w.t()` of 3 × 2 cells. `None` if there are gaps, as in `m[:, :4]`. Without
/// `strides`, the cells stand in their order.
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

/// The dimensions with several cells, from the one whose cells are nearest to each other. `None` if one row stands for several.
fn order(shape: &[usize], strides: Option<&[usize]>) -> Option<Vec<usize>> {
    let Some(strides) = strides else { return Some((0..shape.len()).rev().filter(|k| shape[*k] > 1).collect()) };
    let mut all: Vec<usize> = (0..shape.len()).filter(|k| shape[*k] > 1).collect();
    all.sort_by_key(|k| strides[*k]);
    all.iter().all(|k| strides[*k] > 0).then_some(all)
}

impl Started {
    fn strides_of(&self, t: &Tensor) -> Option<&[usize]> {
        self.strides.iter().find(|s| s.0 == t.id).map(|s| &s.1[..])
    }
}

impl Run<'_> {
    /// Whether this exchange can give wrong numbers because of where the cells are. A log that says nothing of it has nothing to look at.
    fn scrambled(&self, calls: &[(usize, usize)]) -> bool {
        let all: Vec<&Started> = calls.iter().map(|(r, k)| &self.ranks[*r].started[*k]).collect();
        // alone, only these two copy the memory as it is
        let copies = matches!(all[0].call.op.as_str(), "c10d::alltoall_base_" | "c10d::scatter_");
        if all.len() < 2 && !copies || all.iter().all(|s| s.strides.is_empty()) {
            return false;
        }
        let same = |all: Vec<Option<Vec<usize>>>| all[0].is_some() && all.iter().all(|x| *x == all[0]);
        let given = |s: &&Started| s.spread.iter().flat_map(|x| &x.sent).cloned().collect::<Vec<_>>();
        !match all[0].call.op.as_str() {
            "c10d::allreduce_" => same(all.iter().map(|s| s.sent.as_ref().and_then(|t| steps(&t.shape, s.strides_of(t)))).collect()),
            "c10d::broadcast_" => same(all.iter().map(|s| s.root.as_ref().and_then(|x| steps(&x.sent.shape, s.strides_of(&x.sent)))).collect()),
            // a scatter copies the bytes from one memory to the other
            "c10d::scatter_" => same(all.iter().flat_map(|s| s.scatter.iter().flat_map(|x| x.sent()).chain(&s.targets).map(|t| steps(&t.shape, s.strides_of(t))).collect::<Vec<_>>()).collect()),
            // this call copies what it is given into one tensor without gaps, which keeps the order of the dimensions
            "c10d::_reduce_scatter_base_" => same(all.iter().flat_map(|s| given(s).iter().map(|t| order(&t.shape, s.strides_of(t))).collect::<Vec<_>>()).collect()),
            // and this one copies in the order of the tensor that it writes to
            "c10d::reduce_scatter_" => {
                let made = all.iter().all(|s| s.targets.iter().all(|t| steps(&t.shape, s.strides_of(t)).is_some()));
                made && same(all.iter().flat_map(|s| given(s).iter().chain(&s.targets).map(|t| order(&t.shape, s.strides_of(t))).collect::<Vec<_>>()).collect())
            }
            "c10d::alltoall_base_" => all.iter().all(|s| s.targets.iter().all(|t| steps(&t.shape, s.strides_of(t)) == steps(&t.shape, None))),
            _ => true,
        }
    }

    pub(super) fn say_scrambled(&mut self, calls: &[(usize, usize)], places: &[String]) {
        if self.scrambled(calls) {
            let (r, k) = calls[0];
            let message = Message::from(format!("`{}` of a tensor that is not contiguous", self.ranks[r].started[k].name())).note("Gloo gives wrong numbers for it, without an error");
            calls.iter().zip(places).for_each(|(c, place)| self.say(false, c.0, place, message.clone()));
            self.repair(&message, "call it on `y.contiguous()`");
        }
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

    #[test_case(&[4, 6], None => Some(vec![1, 0]); "in their order")]
    #[test_case(&[4, 6], Some(&[8, 1]) => Some(vec![1, 0]); "with gaps")]
    #[test_case(&[4, 6], Some(&[1, 5]) => Some(vec![0, 1]); "turned, with gaps")]
    #[test_case(&[1, 6], Some(&[1, 2]) => Some(vec![1]); "one row")]
    #[test_case(&[4, 6], Some(&[0, 1]) => None; "one row that stands for all")]
    fn the_order(shape: &[usize], strides: Option<&[usize]>) -> Option<Vec<usize>> {
        order(shape, strides)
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
            let text = format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[4,2]&0 at [0,{0}]
input w %1:float32[2,3]&1 at [{0},0]
aten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1
begin 0 c10d::allreduce_(tensors=[!%2]) group 0 [0,1] reduce sum{1} @ f.py:2
waited 0
result %2
finished
"#, 2 * k, strides[k]);
            (k.to_string(), text)
        };
        let said = told(SYSTEM, &[log(0), log(1)]);
        assert!(said == "matches" || said.contains(" that is not contiguous"), "{said}");
        said.split(':').next().unwrap().into()
    }
}
