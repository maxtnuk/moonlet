//! Collectives in which a rank has something for each of the others.
//!
//! ```text
//! reduce_scatter   rank 0 has the parts a0 b0, and rank 1 has a1 b1      rank 0 gets a0 + a1, and rank 1 gets b0 + b1
//! all_to_all       rank 0 has the rows a b, and rank 1 has c d           rank 0 gets a c, and rank 1 gets b d
//! ```
//!
//! The system can have an `all_to_all` too, or another line in its place: `all_reduce` of the whole sum, or `all_gather` of all rows, of which each
//! device then reads a piece. What each rank gets is worked out from what the others gave it, so pieces in another order are other pieces,
//! whatever the line is.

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

/// One tensor that a rank gets: what it is, and how to compute it. A part of a list is the same as what another rank gave.
type Got = (Known, Option<Node>, Option<usize>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum How {
    /// Each rank gets the sum of what the others have for it.
    Sum,
    /// Each rank gets all that the others have for it, in their order.
    Swap,
}

impl How {
    pub(super) fn name(self) -> &'static str {
        match self {
            How::Sum => "reduce_scatter",
            How::Swap => "all_to_all",
        }
    }

    /// The line of the system for which a run does this. It can also be one that is [alike](Moves::alike).
    pub(super) fn moves(self) -> Moves {
        match self {
            How::Sum => Moves::Reduce,
            How::Swap => Moves::Swap,
        }
    }
}

/// What a rank gives, for each rank of the group in its order.
pub(super) struct Spread {
    pub(super) how: How,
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
    pub(super) fn spread(&self) -> Option<(How, Tensors, Tensors)> {
        // an option that is not known could change what it does
        if *self.arg("config") != Arg::None {
            return None;
        }
        // another number of rows for each rank
        let uneven = ["output_split_sizes", "input_split_sizes"].iter().any(|a| if let Arg::List(all) = self.arg(a) { all.windows(2).any(|n| n[0] != n[1]) } else { *self.arg(a) != Arg::None });
        if uneven {
            return None;
        }
        Some(match self.op.as_str() {
            "c10d::alltoall_" => (How::Swap, self.tensors("input_tensors"), self.tensors("output_tensors")),
            "c10d::alltoall_base_" => (How::Swap, self.tensors("input"), self.tensors("output")),
            "_c10d_functional::all_to_all_single" => (How::Swap, self.tensors("input"), vec![]),
            "c10d::reduce_scatter_" => (How::Sum, self.tensors("input_tensors"), self.tensors("output_tensors")),
            "c10d::_reduce_scatter_base_" => (How::Sum, self.tensors("input_tensor"), self.tensors("output_tensor")),
            "_c10d_functional::reduce_scatter_tensor" => (How::Sum, self.tensors("input"), vec![]),
            _ => return None,
        })
    }
}

/// The shape of `n` tensors one after the other.
fn rows(shape: &[usize], n: usize) -> Vec<usize> {
    let mut shape = shape.to_vec();
    shape[0] *= n;
    shape
}

/// Whether the cells of a piece with the numbers `own` are all in the one with the numbers `of`, which has fewer digits or smaller ones.
pub(super) fn within(own: &Fixed, of: &Fixed) -> bool {
    let has = |d: &Digit, n: usize| own.iter().any(|(o, k)| {
        let inside = o.axis == d.axis && d.inner.is_multiple_of(o.inner) && (o.inner * o.count).is_multiple_of(d.inner * d.count);
        inside && k / (d.inner / o.inner) % d.count == n
    });
    of.iter().all(|(d, n)| has(d, *n))
}

impl Run<'_> {
    /// What rank `r` gives to each of `n` ranks. `None` if the tensors cannot be divided so.
    pub(super) fn spread(&mut self, r: usize, how: How, sent: Tensors, n: usize, place: &str) -> Option<Spread> {
        let mut parts = vec![];
        for t in &sent {
            let known = self.ranks[r].read(t, place, self.program, Reader::Exchange(how.moves()));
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
        Some(Spread { how, parts, sent })
    }

    fn fit(&self, calls: &[(usize, usize)], all: &[&Spread]) -> bool {
        let (how, elem) = (all[0].how, &all[0].sent[0].dtype);
        calls.iter().enumerate().all(|(j, (r, k))| {
            let from: Vec<&Vec<usize>> = all.iter().map(|x| &x.parts[j].shape).collect();
            let targets = &self.ranks[*r].started[*k].targets;
            let same = from.iter().all(|s| **s == *from[0]) && all.iter().all(|x| x.sent[0].dtype == *elem) && targets.iter().all(|t| t.dtype == *elem);
            same && match (how, &targets[..]) {
                (_, []) => true,
                (How::Sum, [t]) => t.shape == *from[0],
                (How::Swap, [t]) if all[0].sent.len() == 1 => t.shape == rows(from[0], from.len()),
                (How::Swap, all) => all.len() == from.len() && all.iter().all(|t| t.shape == *from[0]),
                _ => false,
            }
        })
    }

    /// What one rank has afterwards in one tensor. `own`: what each rank gives it. `first`: any tensor that is sent, for the type.
    fn received(&self, how: How, reduce: &str, own: &[&Part], first: &Tensor, place: &str) -> Got {
        let given = own.iter().map(|p| p.known.clone()).collect::<Result<Vec<_>, Lost>>();
        let nodes = own.iter().map(|p| p.node).collect::<Option<Vec<usize>>>();
        let shape = own[0].shape.clone();
        match how {
            How::Sum => {
                let known = given.and_then(|given| {
                    let sum = |p: &Piece| Piece::reduced(&given.iter().map(|g| p.like(g, true)).collect::<Option<Vec<_>>>()?).ok();
                    let sums: Vec<Piece> = if reduce == "sum" { given[0].iter().filter_map(sum).collect() } else { vec![] };
                    if sums.is_empty() { Err(Lost::new(false, format!("{reduce} of the ranks' pieces of {}", self.program.name(&given[0][0])), place)) } else { Ok(self.program.alike(sums)) }
                });
                (known, nodes.map(|parts| Node::Reduced { how: reduce.into(), parts, out: Tensor { shape, ..first.clone() } }), None)
            }
            How::Swap => {
                let known = given.and_then(|given| {
                    let row = |p: &Piece| if p.dims.is_empty() { p.viewed(&[1]) } else { Some(p.clone()) };
                    self.program.joined(&given, row, 0).map_err(|(_, why)| Lost::new(false, why, place))
                });
                (known, nodes.map(|parts| Node::Gathered { parts, out: Tensor { shape: rows(&shape, own.len()), ..first.clone() } }), None)
            }
        }
    }

    /// `false` if the tensors of the ranks do not fit each other.
    pub(super) fn meet_spread(&mut self, calls: &[(usize, usize)], places: &[String]) -> bool {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let Some(all) = calls.iter().map(|c| of(c).spread.as_ref()).collect::<Option<Vec<&Spread>>>() else { return false };
        let (how, reduce) = (all[0].how, of(&calls[0]).reduce.clone().unwrap_or_default());
        if !self.fit(calls, &all) {
            return false;
        }
        let first = (*all[0].sent[0]).clone();
        let lists = all[0].sent.len() > 1;
        let mut made: Vec<Vec<Got>> = vec![];
        for (j, place) in places.iter().enumerate() {
            let own: Vec<&Part> = all.iter().map(|x| &x.parts[j]).collect();
            if how == How::Swap && lists {
                made.push(own.iter().map(|p| (p.known.clone(), None, p.node)).collect());
                continue;
            }
            made.push(vec![self.received(how, &reduce, &own, &first, place)]);
        }
        let cells: usize = all[0].parts.iter().map(|p| p.shape.iter().product::<usize>()).sum();
        // for a sum, what it is afterwards, and otherwise what each rank gave
        let moved: Vec<(usize, &Known)> = match how {
            How::Sum => made.iter().flatten().flat_map(|m| calls.iter().map(move |c| (c.0, &m.0))).collect(),
            How::Swap => calls.iter().zip(&all).flat_map(|(c, x)| x.parts.iter().map(move |p| (c.0, &p.known))).collect(),
        };
        let same = |x: &Exchange| x.cells == cells && moved.iter().all(|(r, known)| known.iter().flatten().any(|p| p.of == x.of && within(&p.fixed, &x.pieces[*r])));
        // the part that rank r has for the rank j is of the piece that j has afterwards
        let lands = |x: &Exchange| calls.iter().enumerate().all(|(j, (to, _))| all.iter().all(|s| s.parts[j].known.iter().flatten().any(|p| p.of == x.of && within(&p.fixed, &x.after[*to]))));
        let own = |x: &Exchange| x.moves == how.moves() && same(x);
        let line = match how {
            How::Sum => self.line(calls, own),
            How::Swap => self.line(calls, |x| own(x) && lands(x)).or_else(|| self.line(calls, |x| x.moves == Moves::Gather && same(x))),
        };
        let astray = if how == How::Swap && line.is_none() { self.line(calls, own) } else { None };
        let text = if let Some(e) = made.iter().flatten().find_map(|m| m.0.as_ref().err()) {
            Some(format!("{} of something else than the plan has: {}", how.name(), e.because(&places[0])))
        } else if let Some(k) = line {
            self.take(calls, k);
            let n = calls.len();
            if self.program.exchanges[k].moves != Moves::Swap {
                let more = self.instead(calls, k, how.name(), |bytes| [bytes, if how == How::Sum { bytes / n } else { bytes }]);
                self.instead.extend(more);
            }
            if how == How::Sum {
                self.scattered.push(Scattered { exchange: k, ranks: calls.iter().map(|c| c.0).collect(), gathered: false });
            }
            None
        } else if let Some(k) = astray {
            self.take(calls, k);
            let x = &self.program.exchanges[k];
            Some(format!("{} gives other pieces of {} than in the plan", x.line, x.reads))
        } else {
            // it can be one of several steps in the place of a line
            self.guessed = true;
            let name = moved[0].1.as_ref().map_or_else(|e| e.why.clone(), |p| self.program.name(&p[0]));
            let lines = if how == How::Swap { "all_to_all or all_gather" } else { how.moves().name() };
            Some(format!("{} of {name}, for which the plan has no {lines} over these ranks", how.name()))
        };
        if let Some(text) = text {
            calls.iter().zip(places).for_each(|(c, place)| self.say_of_value(false, c.0, place, text.clone()));
        }
        for ((r, k), made) in calls.iter().zip(made) {
            let (mut states, mut nodes) = (vec![], vec![]);
            for (known, node, same) in made {
                states.push(State::from(known.map_err(|e| Lost { told: true, ..e })));
                nodes.push(node.map(|n| self.node(n)).or(same));
            }
            let s = &mut self.ranks[*r].started[*k];
            (s.made, s.nodes) = (Some(states), nodes);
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
    pub(super) fn sent(&self) -> impl Iterator<Item = &Rc<Tensor>> {
        self.sent.iter().chain(self.spread.iter().flat_map(|x| &x.sent)).chain(self.scatter.iter().flat_map(|x| x.sent()))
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

    const COLUMNS: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:4/chip, h:4} f32
  chip:e1: silu x[tok/chip, h] → a : {tok:4/chip, h:4} f32  after(chip:ld1)
  nvswitch:ag1: all_gather a group=chip axis=tok order=[0 1] → a.whole1 : {tok:4, h:4} f32 ^  after(chip:e1)
  chip:e2: softmax a.whole1[tok, h/chip] over=tok → b.s : {tok:4, h:4/chip} f32  after(nvswitch:ag1)
  nvswitch:ag2: all_gather b.s group=chip axis=h order=[0 1] → b : {tok:4, h:4} f32 ^  after(chip:e2)
  return b
";

    #[test_case("float32[4,2]", "none", "none" => "matches"; "right")]
    #[test_case("float32[4,2]", "[2, 2]", "[2, 2]" => "matches"; "equal sizes")]
    #[test_case("float32[4,2]", "[2, 2]", "[1, 3]" => "unclear"; "one size is another")]
    #[test_case("float32[4,2]", "?SymInt", "[2, 2]" => "unclear"; "a size that is not known")]
    #[test_case("float32[2,4]", "none", "none" => "unclear"; "another shape with as many cells")]
    #[test_case("float64[4,2]", "none", "none" => "unclear"; "another type")]
    fn an_all_to_all(own: &str, output: &str, input: &str) -> String {
        let (y, view) = if own.ends_with("[4,2]") { ("%5", "") } else { ("%10", "aten::view(self=%5, size=[4, 2]) -> %10:float32[4,2]&3 @ f.py:5\n") };
        let log = |k: usize| {
            let text = format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[2,4]&0 at [{0},0]
aten::silu(self=%0) -> %1:float32[2,4]&1 @ f.py:1
aten::split(self=%1, split_size=2, dim=1) -> [%2:float32[2,2]&1, %3:float32[2,2]&1] @ f.py:2
aten::cat(tensors=[%2, %3], dim=0) -> %4:float32[4,2]&2 @ f.py:3
begin 0 c10d::alltoall_base_(output=%5:{own}&3, input=%4, output_split_sizes={output}, input_split_sizes={input}, config=none) group 0 [0,1] @ f.py:4\nwaited 0
{view}aten::_softmax(self={y}, dim=0, half_to_float=false) -> %6:float32[4,2]&4 @ f.py:5
begin 1 c10d::allgather_(output_tensors=[[%7:float32[4,2]&5, %8:float32[4,2]&6]], input_tensors=[%6]) group 0 [0,1] @ f.py:6\nwaited 1
aten::cat(tensors=[%7, %8], dim=1) -> %9:float32[4,4]&7 @ f.py:7\nresult %9\nfinished\n", 2 * k);
            (k.to_string(), text)
        };
        let said = told(COLUMNS, &[log(0), log(1)]);
        if said.starts_with("matches") { "matches".into() } else { said.split(':').next().unwrap().into() }
    }

    const SWAP: (&str, &str) = ("ag1: all_gather a group=chip axis=tok order=[0 1] → a.whole1 : {tok:4, h:4} f32 ^", "aa1: all_to_all a group=chip from=tok to=h order=[0 1] → a.whole1 : {tok:4, h:4/chip} f32");

    /// Rank `k` has the rows `x[2k..2k + 2]`. `made`: the lines that make %1 of them, and `last`: those that make the result %11 of %9.
    fn exchanged(system: &str, made: &str, last: &str, swap: bool) -> String {
        let result = if last.is_empty() { "%9" } else { "%11" };
        let log = |k: usize| {
            let own = if swap {
                "aten::split(self=%1, split_size=2, dim=1) -> [%2:float32[2,2]&1, %3:float32[2,2]&1] @ f.py:2
aten::cat(tensors=[%2, %3], dim=0) -> %4:float32[4,2]&2 @ f.py:3
begin 0 c10d::alltoall_base_(output=%5:float32[4,2]&3, input=%4, output_split_sizes=none, input_split_sizes=none, config=none) group 0 [0,1] @ f.py:4\nwaited 0\n"
            } else {
                "begin 0 c10d::_allgather_base_(output_tensor=%4:float32[4,4]&3, input_tensor=%1) group 0 [0,1] @ f.py:4\nwaited 0
aten::slice(self=%4, dim=1, start=C, end=E, step=1) -> %5:float32[4,2]&3 @ f.py:4\n"
            };
            let text = format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[2,4]&0 at [{0},0]\n{made}{own}aten::_softmax(self=%5, dim=0, half_to_float=false) -> %6:float32[4,2]&4 @ f.py:5
begin 1 c10d::allgather_(output_tensors=[[%7:float32[4,2]&5, %8:float32[4,2]&6]], input_tensors=[%6]) group 0 [0,1] @ f.py:6\nwaited 1
aten::cat(tensors=[%7, %8], dim=1) -> %9:float32[4,4]&7 @ f.py:7\n{last}result {result}\nfinished\n", 2 * k);
            (k.to_string(), text.replace("start=C, end=E", &format!("start={}, end={}", 2 * k, 2 * k + 2)))
        };
        told(system, &[log(0), log(1)])
    }

    const SILU: &str = "aten::silu(self=%0) -> %1:float32[2,4]&1 @ f.py:1\n";
    const SCALED: (&str, &str) = ("silu x[tok/chip, h]", "scale x[tok/chip, h] by=0.25");

    /// The system has one of the two, and the run the other or the same.
    #[test_case(false, false; "a gather for a gather")]
    #[test_case(false, true; "a swap for a gather")]
    #[test_case(true, false; "a gather for a swap")]
    #[test_case(true, true; "a swap for a swap")]
    fn one_exchange_for_the_other(system: bool, run: bool) {
        let plan = |s: &str| if system { s.replace(SWAP.0, SWAP.1).replace("after(nvswitch:ag1)", "after(nvswitch:aa1)") } else { s.to_string() };
        let of = |made: &str| exchanged(&plan(COLUMNS), made, "", run);
        assert!(of(SILU).starts_with("matches"), "{}", of(SILU));
        // the same formula in another way is no mistake for sure
        let other = of("aten::sigmoid(self=%0) -> %10:float32[2,4]&10 @ f.py:1\naten::mul(self=%10, other=%0) -> %1:float32[2,4]&1 @ f.py:1\n");
        assert!(other.starts_with("unclear: "), "{other}");
        // the value before it, whose silu is never computed
        let early = of("aten::contiguous(self=%0) -> %1:float32[2,4]&0 @ f.py:1\n");
        assert!(early.starts_with("different: ") && early.contains("f.py:4: all_"), "{early}");
        let scaled = |by: &str, last: &str| exchanged(&plan(COLUMNS).replace(SCALED.0, SCALED.1), &format!("aten::mul(self=%0, other={by}) -> %1:float32[2,4]&1 @ f.py:1\n"), last, run);
        assert!(scaled("0.25", "").starts_with("matches"), "{}", scaled("0.25", ""));
        assert!(scaled("0.5", "").starts_with("different: "), "{}", scaled("0.5", ""));
        // now the cells of the result cannot show it, but the number is another one
        let hidden = scaled("0.5", "aten::unheard_of(self=%9) -> %11:float32[4,4]&11 @ f.py:8\n");
        assert!(run || hidden.starts_with("different: "), "{hidden}");
    }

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
