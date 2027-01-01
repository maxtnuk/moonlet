//! A collective in a group of one rank, which changes nothing.
//!
//! ```text
//! rows = dist.new_group([0])
//! dist.all_reduce(y, group=rows)                   y has the cells that it had
//! ```
//!
//! A program for several levels of devices does this if one of them has a single device. So it is followed like a copy, and no line of the system is
//! looked for. If the system has the exchange over several ranks, the run never does that, and [`Run::in_a_group_of_one`] says where it did this instead.

use std::rc::Rc;
use crate::compute::Lost;
use crate::log::Tensor;
use crate::ranks;
use crate::replay::Node;
use crate::run::{Run, Started, State};
use crate::system::{Exchange, Moves};
use crate::system::chains::Reader;

/// These of a single number are that number. `premul_sum` has a factor.
const SAME: [&str; 5] = ["sum", "avg", "min", "max", "product"];

/// What a rank has before such a call, and so afterwards.
pub(super) struct Kept {
    state: State,
    node: Option<usize>,
    tensor: Rc<Tensor>,
}

impl Started {
    /// The tensor that the rank gets back, if it is alone in the group. `None` also if it is not known that nothing else happens to it.
    fn kept(&self, r: usize) -> Option<Rc<Tensor>> {
        let reduces = self.moves == Some(Moves::Reduce) || self.spread.as_ref().is_some_and(|x| x.how.moves() == Moves::Reduce);
        if self.group.ranks != [r] || reduces && !self.reduce.as_deref().is_some_and(|how| SAME.contains(&how)) {
            return None;
        }
        let first = self.root.as_ref().map(|x| x.number).or(self.scatter.as_ref().map(|x| x.number)).unwrap_or(0);
        let sent: Vec<&Rc<Tensor>> = self.sent().chain(self.root.iter().map(|x| &x.sent)).collect();
        let ([t], 0) = (&sent[..], first) else { return None };
        let fits = self.targets.len() < 2 && self.targets.iter().all(|to| to.dtype == t.dtype);
        fits.then(|| (*t).clone())
    }

    /// The line of the system that this would be over several ranks.
    fn would_be(&self, x: &Exchange) -> bool {
        let moves = self.moves.or(self.spread.as_ref().map(|s| s.how.moves()));
        self.single && moves == Some(x.moves) && self.given.iter().flatten().any(|p| p.of == x.of)
    }
}

impl Run<'_> {
    /// To be asked before the call writes to its tensors.
    pub(super) fn kept(&mut self, r: usize, s: &Started) -> Option<Kept> {
        let tensor = s.kept(r)?;
        let rank = &self.ranks[r];
        let state = rank.step(&tensor).map_or_else(|| rank.read(&tensor, &s.call.place, self.program, Reader::Other).into(), State::Step);
        Some(Kept { state, node: self.node_of(r, &tensor), tensor })
    }

    /// The call `k` of rank `r` gives what the rank had, in the shape of the tensor that it writes to.
    pub(super) fn give_back(&mut self, r: usize, k: usize, Kept { state, node, tensor }: Kept) {
        let s = &self.ranks[r].started[k];
        // a tensor that is only known later: gathered cells have a first dimension
        let made = if s.moves == Some(Moves::Gather) && tensor.shape.is_empty() { vec![1] } else { tensor.shape.clone() };
        let shape = s.targets.first().map_or(made, |t| t.shape.clone());
        let place = s.call.place.clone();
        let (state, node) = if shape == tensor.shape {
            (state, node)
        } else {
            let other = || State::Lost(Lost::new(false, format!("the shape {shape:?} of what is gathered"), &place));
            let state = match state {
                State::Is(all) => Some(all.iter().filter_map(|p| p.viewed(&shape)).collect::<Vec<_>>()).filter(|all| !all.is_empty()).map_or_else(other, State::Is),
                State::Lost(e) => State::Lost(e),
                State::Step(_) | State::Waiting(_) => other(),
            };
            let out = Tensor { shape, ..(*tensor).clone() };
            (state, node.map(|n| self.node(Node::Gathered { parts: vec![n], out })))
        };
        let s = &mut self.ranks[r].started[k];
        (s.single, s.made, s.nodes) = (true, Some(vec![state]), vec![node]);
        self.say_scrambled(&[(r, k)], &[place]);
    }

    /// Where rank `r` did this exchange of the system in a group of its own, and what to say of it.
    pub(super) fn in_a_group_of_one(&self, r: usize, x: &Exchange) -> Option<(String, String)> {
        let s = self.ranks[r].started.iter().find(|s| s.would_be(x))?;
        Some((s.call.place.clone(), format!("`{}` of `{}` in a group of one rank, and `{}` is over the ranks {} in the plan", s.name(), x.reads, x.line, ranks::group(&x.groups[r]))))
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    const ONE: &str = "\
topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4, h:2} f32 ^
  chip:e1: silu x[tok, h] → y : {tok:4, h:2} f32 ^  after(chip:ld1)
  return y
";

    /// `call` reads `%1`, and the result is `%{out}`.
    fn alone(call: &str, group: &str, end: &str) -> String {
        let run = format!(r#"moonlet recording 1
rank 0 of 1
input x %0:float32[4,2]&0
aten::silu(self=%0) -> %1:float32[4,2]&1 @ f.py:1
begin 0 {call} group {group} @ f.py:2
{end}
finished
"#);
        told(ONE, &[("0".into(), run)])
    }

    const SUM: &str = "c10d::allreduce_(tensors=[%1])";
    const IN_PLACE: &str = "waited 0\nresult %1 @ f.py:3";
    const OTHER: &str = "waited 0\nresult %2 @ f.py:3";

    #[test_case(SUM, "0 [0] reduce sum", IN_PLACE => "matches"; "a sum")]
    #[test_case(SUM, "0 [0] reduce avg", IN_PLACE => "matches"; "a mean")]
    #[test_case(SUM, "0 [0] reduce min", IN_PLACE => "matches"; "the smallest")]
    #[test_case(SUM, "0 [0] reduce max", IN_PLACE => "matches"; "the largest")]
    #[test_case(SUM, "0 [0] reduce product", IN_PLACE => "matches"; "a product")]
    #[test_case(SUM, "0 [0] reduce premul_sum", IN_PLACE => "different"; "a sum with a factor")]
    #[test_case(SUM, "0 [0]", IN_PLACE => "different"; "a recording that does not say how")]
    #[test_case("c10d::allreduce_(tensors=[%1], config=?Options)", "0 [0] reduce sum", IN_PLACE => "unclear"; "an option that is not known")]
    #[test_case(SUM, "0 [0] reduce sum", "result %1 @ f.py:3" => "different"; "never waited")]
    #[test_case(SUM, "0 [0] reduce sum", "aten::silu(self=%1) -> %2:float32[4,2]&2 @ f.py:3\nwaited 0\nresult %1 @ f.py:3" => "matches"; "read before the wait, and not used")]
    #[test_case("c10d::_allgather_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%1)", "0 [0]", "aten::clone(self=%2, memory_format=none) -> %3:float32[4,2]&3 @ f.py:3\nwaited 0\nresult %3 @ f.py:3" => "different"; "read before the wait")]
    #[test_case(SUM, "0 [0] reduce sum", "aten::mul_(self=!%1, other=1) -> %1 @ f.py:3\nwaited 0\nresult %1 @ f.py:3" => "different"; "written before the wait")]
    #[test_case("c10d::broadcast_(tensors=[%1], root_rank=0, root_tensor=0, config=none)", "0 [0]", IN_PLACE => "matches"; "a broadcast")]
    #[test_case("c10d::broadcast_(tensors=[%1], root_rank=1, root_tensor=0, config=none)", "0 [0]", IN_PLACE => "unclear"; "a broadcast from nobody")]
    #[test_case("c10d::scatter_(output_tensors=[%2:float32[4,2]&2], input_tensors=[[%1]], root_rank=0, config=none)", "0 [0]", OTHER => "matches"; "a scatter")]
    #[test_case("c10d::allgather_(output_tensors=[[%2:float32[4,2]&2]], input_tensors=[%1])", "0 [0]", OTHER => "matches"; "a list of pieces")]
    #[test_case("c10d::allgather_(output_tensors=[[%2:float32[4,2]&2, %3:float32[4,2]&3]], input_tensors=[%1])", "0 [0]", OTHER => "unclear"; "a list with too many places")]
    #[test_case("c10d::_allgather_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%1)", "0 [0]", OTHER => "matches"; "pieces in one tensor")]
    #[test_case("c10d::_allgather_base_(output_tensor=%3:float32[1,4,2]&2, input_tensor=%1)", "0 [0]", "waited 0\naten::select(self=%3, dim=0, index=0) -> %2:float32[4,2]&2 @ f.py:3\nresult %2 @ f.py:3" => "matches"; "pieces along a new dimension")]
    #[test_case("c10d::_allgather_base_(output_tensor=%2:float32[2,4]&2, input_tensor=%1)", "0 [0]", OTHER => "different"; "pieces in another shape")]
    #[test_case("c10d::_allgather_base_(output_tensor=%2:float64[4,2]&2, input_tensor=%1)", "0 [0]", OTHER => "different"; "another type")]
    #[test_case("c10d::alltoall_(output_tensors=[%2:float32[4,2]&2], input_tensors=[%1])", "0 [0]", OTHER => "matches"; "an all_to_all of a list")]
    #[test_case("c10d::alltoall_base_(output=%2:float32[4,2]&2, input=%1)", "0 [0]", OTHER => "matches"; "an all_to_all of one tensor")]
    #[test_case("c10d::reduce_scatter_(output_tensors=[%2:float32[4,2]&2], input_tensors=[[%1]])", "0 [0] reduce sum", OTHER => "matches"; "a reduce_scatter of a list")]
    #[test_case("c10d::_reduce_scatter_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%1)", "0 [0] reduce avg", OTHER => "matches"; "a reduce_scatter of one tensor")]
    #[test_case("c10d::_reduce_scatter_base_(output_tensor=%2:float32[4,2]&2, input_tensor=%1)", "0 [0]", OTHER => "unclear"; "a reduce_scatter that does not say how")]
    #[test_case("_c10d_functional::all_reduce(input=%1)", "0 [0] reduce sum", "began 0 -> %2:float32[4,2]&2\nwaited 0\nresult %2 @ f.py:3" => "matches"; "a function that gives a new tensor")]
    #[test_case("_c10d_functional::all_gather_into_tensor(input=%1)", "0 [0]", "began 0 -> %2:float32[4,2]&2\nwaited 0\nresult %2 @ f.py:3" => "matches"; "a function that gathers")]
    #[test_case("c10d::alltoall_base_(output=%2:float32[4,2]&2, input=%1)", "0 [0] strides %2=[1,4]", OTHER => "unclear"; "an all_to_all into turned cells")]
    #[test_case(SUM, "0 [0] reduce sum strides %1=[3,1]", IN_PLACE => "matches"; "a sum of cells with gaps")]
    fn what_it_gives(call: &str, group: &str, end: &str) -> String {
        alone(call, group, end).split(':').next().unwrap().into()
    }

    const TWO: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4, h:4/chip} f32
  chip:e1: sum x[tok, h/chip] over=h → y.p : {tok:4} f32 +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4} f32 ^  after(chip:e1)
  return y
";

    /// Each rank is alone in the group `{k+1}`, and `0` has both.
    #[test_case(&["1", "0"] => "matches"; "alone before the sum")]
    #[test_case(&["0", "1"] => "matches"; "alone after the sum")]
    #[test_case(&["1"] => "different: rank 0 1, f.py:3: `all_reduce` of `y.p` in a group of one rank, and `nvswitch:ar1` is over the ranks [0, 1] in the plan; rank 0 1, f.py:3: the result at f.py:9 is `y.p`, before the ranks added up their parts"; "alone and not together")]
    #[test_case(&["0", "0"] => "different: rank 0 1, f.py:3: `all_reduce` of `y`, which every rank has whole, so it is counted 2 times"; "together twice")]
    fn next_to_an_exchange(groups: &[&str]) -> String {
        let log = |k: usize| {
            let calls: String = groups.iter().enumerate().map(|(n, g)| {
                let group = if *g == "0" { "0 [0,1]".to_string() } else { format!("{} [{k}]", k + 1) };
                format!("begin {n} c10d::allreduce_(tensors=[%1]) group {group} reduce sum @ f.py:3\nwaited {n}\n")
            }).collect();
            (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[4,2]&0 at [0,{}]
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %1:float32[4]&1 @ f.py:2
{calls}result %1 @ f.py:9
finished
"#, 2 * k))
        };
        told(TWO, &[log(0), log(1)])
    }

    /// The parts of the sum are gathered, and go through a group of one rank. Only a sum of them is the `all_reduce`.
    #[test_case("aten::sum(self=%4, dim=[0], keepdim=false, dtype=none) -> %5:float32[4]&5" => "matches"; "added up")]
    #[test_case("aten::select(self=%4, dim=0, index=0) -> %5:float32[4]&4" => "different"; "only the first")]
    fn between_a_gather_and_a_sum(last: &str) -> String {
        let log = |k: usize| (k.to_string(), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[4,2]&0 at [0,{}]
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %1:float32[4]&1 @ f.py:2
begin 0 c10d::allgather_(output_tensors=[[%2:float32[4]&2, %3:float32[4]&3]], input_tensors=[%1]) group 0 [0,1] @ f.py:3
waited 0
aten::stack(tensors=[%2, %3], dim=0) -> %4:float32[2,4]&4 @ f.py:4
begin 1 c10d::allreduce_(tensors=[%4]) group own [{k}] reduce sum @ f.py:5
waited 1
{last} @ f.py:6
result %5 @ f.py:9
finished
"#, 2 * k));
        let said = told(TWO, &[log(0), log(1)]);
        assert!(!said.contains("not understood"), "{said}");
        ["matches", "different"].into_iter().find(|a| said.starts_with(a)).map_or(said.clone(), Into::into)
    }
}
