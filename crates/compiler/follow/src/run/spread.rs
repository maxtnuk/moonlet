//! Collectives in which a rank has something for each of the others.
//!
//! ```text
//! reduce_scatter   rank 0 has the parts a0 b0, and rank 1 has a1 b1      rank 0 gets a0 + a1, and rank 1 gets b0 + b1
//! ```
//!
//! The system has another line in its place: `all_reduce` of the whole sum, of which each device then reads a piece. What each rank gets is worked
//! out from what the others gave it, so pieces in another order are other pieces, whatever the line is.

use std::rc::Rc;
use crate::compute::{Known, Lost};
use crate::compute::uneven::Span;
use crate::log::{Arg, Call, Tensor};
use crate::piece::Piece;
use crate::piece::digit::{Digit, Fixed};
use crate::replay::Node;
use crate::run::{Run, Started, State};
use crate::system::{Exchange, Moves};
use crate::system::chains::Reader;

type Tensors = Vec<Rc<Tensor>>;

/// What a rank gives, for each rank of the group in its order.
pub(super) struct Spread {
    parts: Vec<Part>,
    /// The tensors in which it is: one for each rank, or one for all, along its first dimension.
    pub(super) sent: Vec<Rc<Tensor>>,
}

struct Part {
    known: Known,
    node: Option<usize>,
    shape: Vec<usize>,
}

/// A `reduce_scatter` that a run did for an exchange of the system. An `all_gather` can follow, and both together are an `all_reduce`.
pub(super) struct Scattered {
    exchange: usize,
    ranks: Vec<usize>,
    gathered: bool,
}

impl Spread {
    /// Nothing is known of what it gives.
    pub(super) fn lose(&mut self, why: &Lost) {
        self.parts.iter_mut().for_each(|p| (p.known, p.node) = (Err(why.clone()), None));
    }

    /// The first part, or why one of them is not known.
    pub(super) fn first(&self) -> Known {
        self.parts.iter().find(|p| p.known.is_err()).unwrap_or(&self.parts[0]).known.clone()
    }
}

impl Call {
    /// What such a collective sends, and the tensors that it writes to, if they are among its arguments.
    pub(super) fn spread(&self) -> Option<(Tensors, Tensors)> {
        // an option that is not known could change what it does
        if *self.arg("config") != Arg::None {
            return None;
        }
        Some(match self.op.as_str() {
            "c10d::reduce_scatter_" => (self.tensors("input_tensors"), self.tensors("output_tensors")),
            "c10d::_reduce_scatter_base_" => (self.tensors("input_tensor"), self.tensors("output_tensor")),
            "_c10d_functional::reduce_scatter_tensor" => (self.tensors("input"), vec![]),
            _ => return None,
        })
    }
}

/// Whether the cells of a piece with the numbers `own` are all in the one with the numbers `of`, which has fewer digits or smaller ones.
fn within(own: &Fixed, of: &Fixed) -> bool {
    let has = |d: &Digit, n: usize| own.iter().any(|(o, k)| {
        let inside = o.axis == d.axis && d.inner.is_multiple_of(o.inner) && (o.inner * o.count).is_multiple_of(d.inner * d.count);
        inside && k / (d.inner / o.inner) % d.count == n
    });
    of.iter().all(|(d, n)| has(d, *n))
}

impl Run<'_> {
    /// What rank `r` gives to each of `n` ranks. `None` if the tensors cannot be divided so.
    pub(super) fn spread(&mut self, r: usize, sent: Vec<Rc<Tensor>>, n: usize, place: &str) -> Option<Spread> {
        let mut parts = vec![];
        for t in &sent {
            let known = self.ranks[r].read(t, place, self.program, Reader::Exchange(Moves::Reduce));
            let node = self.node_of(r, t);
            if sent.len() == n {
                parts.push(Part { known, node, shape: t.shape.clone() });
                continue;
            }
            let rows = *t.shape.first()?;
            if sent.len() != 1 || !rows.is_multiple_of(n) {
                return None;
            }
            let len = rows / n;
            for j in 0..n {
                let part = |all: Vec<Piece>| {
                    let own: Vec<Piece> = all.iter().filter_map(|p| p.taken(0, j * len, len, true)).collect();
                    if own.is_empty() { Err(Lost::new(false, format!("{}, whose rows cannot be divided over {n} ranks", self.program.name(&all[0])), place)) } else { Ok(own) }
                };
                let known = known.clone().and_then(part);
                let node = node.map(|of| self.node(Node::Rows { of, dim: 0, span: Span::new(j * len, len, rows, true) }));
                parts.push(Part { known, node, shape: [&[len], &t.shape[1..]].concat() });
            }
        }
        Some(Spread { parts, sent })
    }

    /// All ranks came to a `reduce_scatter`. `false` if their tensors do not fit each other.
    pub(super) fn meet_spread(&mut self, calls: &[(usize, usize)], places: &[String]) -> bool {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let Some(all) = calls.iter().map(|c| of(c).spread.as_ref()).collect::<Option<Vec<&Spread>>>() else { return false };
        let (name, how) = (of(&calls[0]).name().to_string(), of(&calls[0]).reduce.clone());
        let fits = calls.iter().enumerate().all(|(j, c)| {
            let to = &all[0].parts[j].shape;
            all.iter().all(|x| x.parts[j].shape == *to && x.sent[0].dtype == all[0].sent[0].dtype) && of(c).targets.iter().all(|t| t.shape == *to && t.dtype == all[0].sent[0].dtype)
        });
        let Some(how) = how.filter(|_| fits) else { return false };
        let mut made: Vec<(Known, Node, bool)> = vec![];
        for (j, place) in places.iter().enumerate() {
            let known = all.iter().map(|x| x.parts[j].known.clone()).collect::<Result<Vec<_>, Lost>>().and_then(|given| {
                let sum = |p: &Piece| Piece::reduced(&given.iter().map(|g| p.like(g, true)).collect::<Option<Vec<_>>>()?).ok();
                let sums: Vec<Piece> = if how == "sum" { given[0].iter().filter_map(sum).collect() } else { vec![] };
                if sums.is_empty() { Err(Lost::new(false, format!("{} of the ranks' pieces of {}", how, self.program.name(&given[0][0])), place)) } else { Ok(self.program.alike(sums)) }
            });
            let nodes = all.iter().map(|x| x.parts[j].node).collect::<Option<Vec<usize>>>();
            let out = Tensor { shape: all[0].parts[j].shape.clone(), ..(*all[0].sent[0]).clone() };
            made.push((known, Node::Reduced { how: how.clone(), parts: nodes.clone().unwrap_or_default(), out }, nodes.is_some()));
        }
        let cells: usize = all[0].parts.iter().map(|p| p.shape.iter().product::<usize>()).sum();
        if let Some(Err(e)) = made.iter().map(|m| &m.0).find(|k| k.is_err()) {
            let text = format!("{name} of something else than the system has: {}", e.because(&places[0]));
            calls.iter().zip(places).for_each(|(c, place)| self.say_of_value(false, c.0, place, text.clone()));
        } else {
            let sums: Vec<&Vec<Piece>> = made.iter().flat_map(|m| &m.0).collect();
            let fits = |x: &Exchange| x.moves == Moves::Reduce && x.cells == cells && sums.iter().all(|s| s.iter().any(|p| p.of == x.of && calls.iter().all(|c| within(&p.fixed, &x.pieces[c.0]))));
            if let Some(k) = self.line(calls, fits) {
                self.take(calls, k);
                let more = self.instead(calls, k, "reduce_scatter", |n| [n, n / calls.len()]);
                self.instead.extend(more);
                self.scattered.push(Scattered { exchange: k, ranks: calls.iter().map(|c| c.0).collect(), gathered: false });
            } else {
                // it can be one of several steps in the place of a line
                self.guessed = true;
                let text = format!("{name} of {}, for which the system has no all_reduce over these ranks", self.program.name(&sums[0][0]));
                calls.iter().zip(places).for_each(|(c, place)| self.say_of_value(false, c.0, place, text.clone()));
            }
        }
        for ((r, k), (known, node, computed)) in calls.iter().zip(made) {
            let node = computed.then(|| self.node(node));
            let s = &mut self.ranks[*r].started[*k];
            (s.made, s.nodes) = (Some(vec![State::from(known.map_err(|e| Lost { told: true, ..e }))]), vec![node]);
        }
        true
    }

    /// Whether this `all_gather` puts together what a `reduce_scatter` of the run gave these ranks.
    pub(super) fn gathers_scattered(&mut self, calls: &[(usize, usize)], all: &[Piece]) -> bool {
        let mut ranks: Vec<usize> = calls.iter().map(|c| c.0).collect();
        ranks.sort_unstable();
        let same = |x: &Scattered| {
            let mut own = x.ranks.clone();
            own.sort_unstable();
            !x.gathered && own == ranks && all.iter().any(|p| p.of == self.program.exchanges[x.exchange].of && p.sums.is_empty())
        };
        let Some(at) = self.scattered.iter().position(same) else { return false };
        self.scattered[at].gathered = true;
        self.and_a_gather(self.scattered[at].exchange, &ranks);
        true
    }
}

impl Started {
    /// The tensors that it reads.
    pub(super) fn sent(&self) -> impl Iterator<Item = &Rc<Tensor>> {
        self.sent.iter().chain(self.spread.iter().flat_map(|x| &x.sent))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::tests::told;
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4, hidden:4/chip} f32
  chip:ld2: load w ← ext → w : {hidden:4/chip, out:3} f32
  chip:m1: matmul x[tok, hidden/chip], w[hidden/chip, out] contract=hidden → y.p : {tok:4, out:3} f32 +chip  after(chip:ld1, chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:4, out:3} f32 ^  after(chip:m1)
  return y
";

    /// `then`: after the call, and before the wait.
    #[test_case("float32[2,3]", "none", "" => "matches"; "right")]
    #[test_case("float32[2,3]", "?Options", "" => "unclear"; "an option that is not known")]
    #[test_case("float32[3,3]", "none", "" => "unclear"; "another shape")]
    #[test_case("float64[2,3]", "none", "" => "unclear"; "another type")]
    #[test_case("float32[2,3]", "none", "aten::zero_(self=!%2) -> %2 @ g.py:1\n" => "different"; "written before the wait")]
    #[test_case("float32[2,3]", "none", "aten::copy_(self=!%3, src=%9:float32[2,3]&9, non_blocking=false) -> %3 @ f.py:2\n" => "unclear"; "an older log, with what gloo does")]
    fn a_reduce_scatter(own: &str, config: &str, then: &str) -> String {
        let log = |k: usize| {
            let text = format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[4,2]&0 at [0,{0}]\ninput w %1:float32[2,3]&1 at [{0},0]
aten::mm(self=%0, mat2=%1) -> %2:float32[4,3]&2 @ f.py:1
begin 0 c10d::_reduce_scatter_base_(output_tensor=%3:{own}&3, input_tensor=%2, config={config}) group 0 [0,1] reduce sum @ f.py:2\n{then}waited 0
begin 1 c10d::_allgather_base_(output_tensor=%4:float32[4,3]&4, input_tensor=%3) group 0 [0,1] @ f.py:3\nwaited 1\nresult %4\nfinished\n", 2 * k);
            (k.to_string(), text)
        };
        let said = told(SYSTEM, &[log(0), log(1)]);
        if said.starts_with("matches") { "matches".into() } else { said.split(':').next().unwrap().into() }
    }

    /// `tok` has 8 cells in two halves of two quarters: digit 4×2 says which half, and 2×2 which quarter of it.
    #[test_case(&[(2, 4, 3)], &[] => true; "all of it")]
    #[test_case(&[(2, 4, 3)], &[(4, 2, 1)] => true; "the last quarter in the second half")]
    #[test_case(&[(2, 4, 3)], &[(4, 2, 0)] => false; "the last quarter in the first half")]
    #[test_case(&[(2, 4, 1)], &[(2, 2, 1)] => true; "the last digit of its number")]
    #[test_case(&[(4, 2, 1)], &[(2, 4, 3)] => false; "a half in a quarter")]
    #[test_case(&[], &[(4, 2, 1)] => false; "all in a half")]
    fn a_piece_in_another(own: &[(usize, usize, usize)], of: &[(usize, usize, usize)]) -> bool {
        let fixed = |all: &[(usize, usize, usize)]| all.iter().map(|(inner, count, k)| (Digit::new("tok", *inner, *count), *k)).collect::<Fixed>();
        within(&fixed(own), &fixed(of))
    }
}
