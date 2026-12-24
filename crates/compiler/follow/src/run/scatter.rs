//! A `scatter`, which no system has: one rank hands each of the others its piece of an input.
//!
//! ```text
//! parts = list(load().chunk(2)) if rank == 0 else None
//! dist.scatter(own, parts, 0)                      afterwards each rank has the piece that the system lets it load
//! ```
//!
//! Only the pieces of an input are understood here. What else a program hands out in this way stays unknown.

use std::rc::Rc;
use crate::compute::Known;
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::run::{Run, State};
use crate::run::broadcast::Has;
use crate::system::chains::Reader;

/// What a rank brings to a `scatter`.
pub(super) struct Scatter {
    /// Who has the pieces, by its number in the group.
    number: usize,
    /// They are only there on that rank, one for each of the group.
    parts: Vec<Part>,
}

struct Part {
    known: Known,
    node: Option<usize>,
    tensor: Rc<Tensor>,
}

impl Scatter {
    pub(super) fn sent(&self) -> impl Iterator<Item = &Rc<Tensor>> {
        self.parts.iter().map(|p| &p.tensor)
    }
}

impl Call {
    /// The number of the rank that has the pieces, the pieces, and the tensor for the own one.
    pub(super) fn scatter(&self) -> Option<(usize, Vec<Rc<Tensor>>, Rc<Tensor>)> {
        if self.op != "c10d::scatter_" || *self.arg("config") != Arg::None {
            return None;
        }
        let (Arg::Number(number), [target]) = (self.arg("root_rank"), &self.tensors("output_tensors")[..]) else { return None };
        (*number >= 0.0).then(|| (*number as usize, self.tensors("input_tensors"), target.clone()))
    }
}

impl Run<'_> {
    pub(super) fn scatter(&mut self, r: usize, number: usize, sent: Vec<Rc<Tensor>>, place: &str) -> Scatter {
        let part = |tensor: Rc<Tensor>| Part { known: self.ranks[r].read(&tensor, place, self.program, Reader::Other), node: self.node_of(r, &tensor), tensor };
        Scatter { number, parts: sent.into_iter().map(part).collect() }
    }

    /// All ranks came to a `scatter`. `false` if it does not hand out pieces of an input.
    pub(super) fn meet_scatter(&mut self, calls: &[(usize, usize)], places: &[String]) -> bool {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let Some(all) = calls.iter().map(|c| of(c).scatter.as_ref()).collect::<Option<Vec<&Scatter>>>() else { return false };
        let number = all[0].number;
        if number >= calls.len() || all.iter().any(|x| x.number != number) || all[number].parts.len() != calls.len() {
            return false;
        }
        let parts = &all[number].parts;
        if parts.iter().zip(calls).any(|(p, c)| of(c).targets.iter().any(|t| t.shape != p.tensor.shape || t.dtype != p.tensor.dtype)) {
            return false;
        }
        // each part with one of its values that is an input
        let input = |p: &Piece| p.sums.is_empty() && self.program.loads.values().flatten().any(|(id, _)| *id == p.of);
        let Some(pieces) = parts.iter().map(|p| p.known.clone().ok().filter(|all| all.iter().any(input))).collect::<Option<Vec<Vec<Piece>>>>() else { return false };
        let nodes: Vec<Option<usize>> = parts.iter().map(|p| p.node).collect();
        let dtype = parts[0].tensor.dtype.clone();
        for (n, ((r, _), pieces)) in calls.iter().zip(&pieces).enumerate() {
            let own = pieces.iter().find_map(|p| Some((p, self.program.there(p, *r).filter(|has| *has != Has::Somewhere)?)));
            if let Some((p, _)) = own {
                self.handed_input("scatter", &[*r], calls.len() == self.ranks.len(), p, &dtype);
            } else {
                let name = self.program.name(&pieces[0]);
                self.say_of_value(false, *r, &places[n], format!("scatter of {name}, which gives this rank another piece than it loads in the system"));
            }
            self.ranks[*r].handed = true;
        }
        for (((r, k), pieces), node) in calls.iter().zip(pieces).zip(nodes) {
            let s = &mut self.ranks[*r].started[*k];
            (s.given, s.made, s.nodes) = (Ok(pieces.clone()), Some(vec![State::Is(pieces)]), vec![node]);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::run::tests::told;
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4/chip, h:2} f32
  chip:e1: scale x[tok/chip, h] by=0.5 → y.s : {tok:4/chip, h:2} f32  after(chip:ld1)
  nvswitch:ag1: all_gather y.s group=chip axis=tok order=[0 1] → y : {tok:4, h:2} f32 ^  after(chip:e1)
  return y
";

    const OWN: &str = "%5:float32[2,2]&5";

    /// Rank 0 cuts `x` into `%2`, which are the first rows, and `%3`.
    #[test_case("[[%2, %3]]", [0, 0], OWN, "" => "matches"; "each its piece")]
    #[test_case("[[%3, %2]]", [0, 0], OWN, "" => "different"; "each that of the other")]
    #[test_case("[[%2, %2]]", [0, 0], OWN, "" => "different"; "one rank the wrong piece")]
    #[test_case("[[%2]]", [0, 0], OWN, "" => "unclear"; "too few pieces")]
    #[test_case("[[%2, %3]]", [0, 1], OWN, "" => "unclear"; "two roots")]
    #[test_case("[[%2, %3]]", [2, 2], OWN, "" => "unclear"; "no such rank")]
    #[test_case("[[%2, %3]]", [0, 0], "%5:float64[2,2]&5", "" => "unclear"; "another type")]
    #[test_case("[[%2, %3]]", [0, 0], OWN, "aten::mul_(self=!%0, other=2.0) -> %0 @ g.py:1\n" => "unclear"; "a computed value")]
    fn handed_out(parts: &str, roots: [usize; 2], own: &str, before: &str) -> String {
        let log = |k: usize| {
            let cut = |id: usize| format!("aten::slice(self=%0, dim=0, start={}, end={}, step=1) -> %{id}:float32[2,2]&0 @ f.py:1\n", 2 * id - 4, 2 * id - 2);
            let (x, sent) = if k == 0 { (format!("input x %0:float32[4,2]&0 at [0,0]\n{before}{}{}", cut(2), cut(3)), parts) } else { (String::new(), "[]") };
            let text = format!("moonlet log 1\nrank {k} of 2\n{x}aten::zeros(size=[2, 2], dtype=none) -> {own} @ f.py:1
begin 0 c10d::scatter_(output_tensors=[%5], input_tensors={sent}, root_rank={}) group 0 [0,1] @ f.py:2\nwaited 0
aten::mul(self=%5, other=0.5) -> %6:float32[2,2]&6 @ f.py:3
begin 1 c10d::_allgather_base_(output_tensor=%7:float32[4,2]&7, input_tensor=%6) group 0 [0,1] @ f.py:4\nwaited 1\nresult %7\nfinished\n", roots[k]);
            (k.to_string(), text)
        };
        let said = told(SYSTEM, &[log(0), log(1)]);
        if said == "matchesscatter of x, of which every device loads its piece in the system" { "matches".into() } else { said.split(':').next().unwrap().into() }
    }
}
