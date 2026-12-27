//! What a run computes, cell by cell, where it is not known which value of the system it is.
//!
//! The logs of all ranks are done once more with random inputs, but only from the last tensors on that are values of the system:
//!
//! ```text
//! a = x.sum(-1)          a part of the sum s, which the system has
//! b = F.relu(a)          no value of the system: computed from the cells of a
//! dist.all_reduce(b)     the cells of all ranks added up
//! result b               other numbers than relu(s): the run computes something else
//! ```
//!
//! If a cell differs by more than rounding explains, no other way to write the formula makes the run right. If none does, the results look equal, and
//! that proves nothing: an eps can be too small for these inputs, or a bound too large.

pub(crate) mod computed;
pub(crate) mod nan;

use moonlet::code;
use moonlet_same::Id;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use crate::cells::{Cell, Cells, rounding};
use crate::cells::arith::{Budget, differ, most};
use crate::cells::number::{elem, is_small, is_whole};
use crate::compute::uneven::Span;
use crate::log::{Arg, Call, Tensor};
use crate::log::views::View;
use crate::message::Message;
use crate::piece::Piece;
use crate::replay::nan::{Nan, NoNumber, written};
use crate::system::{Moves, Program};
use crate::system::filled::{Filled, Size, needed};

/// So many products and cells are computed for an answer. The layers of a real model are far more, and stay `unclear`.
const STEPS: usize = 1 << 24;

#[derive(Debug)]
pub(crate) enum Node {
    /// This piece of a value of the system.
    Known(Piece),
    /// The result of an operation with this number.
    Op { rank: usize, call: Rc<Call>, outs: Rc<Vec<Rc<Tensor>>>, which: usize, reads: Rc<HashMap<usize, usize>> },
    /// The tensors of the ranks, cell by cell in one.
    Reduced { how: String, parts: Vec<usize>, out: Tensor },
    /// One after the other.
    Gathered { parts: Vec<usize>, out: Tensor },
    /// Some rows of a tensor, and zeros after its last row.
    Rows { of: usize, dim: usize, span: Span },
    /// The first tensor of a memory, after a write to the cells that these views have of it.
    Written { rank: usize, into: usize, views: Vec<View>, value: usize, out: Rc<Tensor> },
}

/// A result of which it is not known whether it is this piece of the system.
pub(crate) struct Open {
    pub(crate) rank: usize,
    pub(crate) place: String,
    pub(crate) name: String,
    pub(crate) node: usize,
    pub(crate) want: Piece,
    /// How many cells of `want` are no padding, along each dimension. A run can have only these.
    pub(crate) kept: Vec<usize>,
}

impl Node {
    /// What a collective gives a rank. `None` if it is not known what one of them sent, or how they are put together.
    pub(crate) fn met(moves: Moves, how: Option<&str>, parts: &[Option<usize>], out: &Tensor) -> Option<Node> {
        let (parts, out) = (parts.iter().copied().collect::<Option<Vec<_>>>()?, out.clone());
        Some(match moves {
            Moves::Reduce => Node::Reduced { how: how?.to_string(), parts, out },
            Moves::Gather | Moves::Swap | Moves::Send => Node::Gathered { parts, out },
        })
    }

    fn reads(&self) -> Vec<usize> {
        match self {
            Node::Known(_) => vec![],
            Node::Rows { of, .. } => vec![*of],
            Node::Op { reads, .. } => reads.values().copied().collect(),
            Node::Reduced { parts, .. } | Node::Gathered { parts, .. } => parts.clone(),
            Node::Written { into, value, .. } => vec![*into, *value],
        }
    }
}

/// Arguments that have a number of the formula, and not one that says a dimension or a shape.
const NUMBERS: [&str; 7] = ["other", "value", "fill_value", "min", "max", "scale", "exponent"];

/// With more numbers than these in its text nothing is said of a run that also loads one.
const TRIED: usize = 16;

impl Node {
    /// Whether an input is compared with something. It can be a mask, which has only a few numbers, and `x ⊙ m` is `where(m > 0, x, 0)` only for these.
    fn compares(&self, program: &Program, nodes: &[Node]) -> bool {
        let Node::Op { call, outs, reads, .. } = self else { return false };
        let whole = |k: &usize| if let Node::Rows { of, .. } = &nodes[*k] { *of } else { *k };
        let input = |k: &usize| matches!(&nodes[whole(k)], Node::Known(p) if program.whole.all()[p.of].op == "input" && !is_whole(&program.whole.all()[p.of].elem));
        let op = call.op.rsplit("::").next().unwrap_or_default();
        outs[0].dtype == "bool" && !matches!(op, "bitwise_not" | "logical_not") && reads.values().any(input)
    }
}

impl Program {
    /// What an input without axes can be if the program also has it in its text, once for each number there. `None` if these are too many, or if it does
    /// not read the input at all.
    fn texts(&self, nodes: &[Node], from: usize) -> Option<Vec<f64>> {
        if !self.has_numbers {
            return Some(vec![]);
        }
        let all = needed(from, |k| nodes[k].reads());
        let alone: Vec<usize> = self.loads.values().flatten().filter(|(_, ty)| ty.axes.is_empty()).map(|l| l.0).collect();
        if !alone.iter().all(|id| all.iter().any(|k| matches!(&nodes[*k], Node::Known(p) if needed(p.of, |e| self.whole.all()[e].reads.clone()).contains(id)))) {
            return None;
        }
        let mut found: Vec<f64> = vec![];
        for k in &all {
            let Node::Op { call, .. } = &nodes[*k] else { continue };
            for (_, a) in call.args.iter().filter(|(n, _)| NUMBERS.contains(&n.as_str())) {
                if let Arg::Number(n) = a {
                    let n = n.abs();
                    found.extend([n, 1.0 / n].into_iter().filter(|n| n.is_finite() && *n > 0.0));
                }
            }
        }
        found.sort_by(f64::total_cmp);
        found.dedup();
        (found.len() <= TRIED).then_some(found)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Which cell, and what both have there.
    Different(String),
    /// The run has NaN where the plan has a number, with all inputs.
    NoNumber(NoNumber),
    /// With all inputs.
    Equal,
    /// It differs, but not for the whole numbers that the run had, or the run has nothing of an input that the plan reads there: what is so, and what
    /// to do.
    Numbers(Message, String),
    /// Both sides have numbers, and rounding could hide a difference.
    Hidden,
    Unknown,
}

/// Cells are only called equal if rounding cannot hide more than this, next to the largest one.
const HIDDEN: f64 = 1e-3;

/// As `HIDDEN`, but for each cell: next to the cell itself, or next to 1 if it is smaller. Beside a cell of -1e9, as masks have it, a cell of 3
/// could be anything.
const SEEN: f64 = 0.1;

/// How many sets of numbers of each size are tried, if the steps last. A few cells can all be negative by chance, and then not show a bound.
const ROUNDS: usize = 8;

/// NaN is only said of a run if it was there in so many sets: each size twice, because a mask is mostly 1 in one round and mostly 0 in the next one.
const LEAST: usize = 2 * Size::ALL.len();

fn sets() -> impl Iterator<Item = (Size, usize)> {
    (0..ROUNDS).flat_map(|round| Size::ALL.map(|size| (size, round)))
}

/// What shows for these inputs that the run is wrong: the first other cell, or a NaN that is there for all of them.
fn wrong(budget: &Budget, sets: impl Iterator<Item = (Size, usize)>, least: usize, mut verdict: impl FnMut((Size, usize)) -> Verdict) -> Option<Verdict> {
    let mut nans = vec![];
    for set in sets {
        match verdict(set) {
            Verdict::Different(text) => return Some(Verdict::Different(text)),
            Verdict::NoNumber(n) => nans.push(Some(n)),
            Verdict::Unknown if budget.was_short() => {}
            _ => nans.push(None),
        }
    }
    NoNumber::always(nans, least).map(Verdict::NoNumber)
}

impl Replay<'_> {
    pub(crate) fn compared(program: &Program, nodes: &[Node], open: &[Open]) -> Vec<Verdict> {
        let budget = Budget::new(STEPS);
        let replay = |set, number| Replay::new(program, nodes, &budget, Filled::new(program, set, number, &budget));
        let masks: Vec<bool> = open.iter().map(|o| needed(o.node, |n| nodes[n].reads()).iter().any(|n| nodes[*n].compares(program, nodes))).collect();
        let mut other: Vec<Option<String>> = vec![None; open.len()];
        // with which sizes the cells are equal
        let mut equal: Vec<Vec<Size>> = vec![vec![]; open.len()];
        let mut hidden = equal.clone();
        let mut nans: Vec<Vec<Option<NoNumber>>> = vec![vec![]; open.len()];
        for (size, round) in sets() {
            let mut all = replay((size, round), None);
            for (k, o) in open.iter().enumerate().filter(|(k, _)| !masks[*k]) {
                if other[k].is_none() {
                    let verdict = all.verdict(o);
                    if verdict != Verdict::Unknown || !budget.was_short() {
                        nans[k].push(if let Verdict::NoNumber(n) = &verdict { Some(n.clone()) } else { None });
                    }
                    match verdict {
                        Verdict::Different(text) => other[k] = Some(format!("{text}, for {}", size.text())),
                        Verdict::Equal => equal[k].push(size),
                        Verdict::Hidden => hidden[k].push(size),
                        Verdict::NoNumber(_) | Verdict::Numbers(..) | Verdict::Unknown => {}
                    }
                }
            }
        }
        open.iter().zip(other).zip(nans).zip(equal.iter().zip(&hidden)).map(|(((o, other), nans), (equal, hidden))| {
            let Some(seen) = other.map(Verdict::Different).or_else(|| NoNumber::always(nans, LEAST).map(Verdict::NoNumber)) else {
                let mut left = Size::ALL.iter().filter(|size| size.needed() && !equal.contains(size)).peekable();
                return if left.peek().is_none() {
                    Verdict::Equal
                } else if left.any(|size| hidden.contains(size)) {
                    Verdict::Hidden
                } else {
                    Verdict::Unknown
                };
            };
            let differs = |n: f64| wrong(&budget, sets(), LEAST, |set| replay(set, Some(n)).verdict(o)).is_some();
            if program.texts(nodes, o.node).is_some_and(|all| all.into_iter().all(differs)) { Replay::with_numbers_had(program, nodes, o, seen) } else { Verdict::Unknown }
        }).collect()
    }
}

impl<'a> Replay<'a> {
    fn new(program: &'a Program, nodes: &'a [Node], budget: &'a Budget, filled: Filled<'a>) -> Replay<'a> {
        Replay { program, nodes, budget, filled, cells: HashMap::new(), nans: HashMap::new() }
    }

    /// Whether it differs for all numbers that these inputs can have: the cache before the write, for the one after it.
    fn is_never_right(program: &Program, nodes: &[Node], o: &Open, inputs: &[Id]) -> bool {
        let budget = Budget::new(STEPS);
        let filled = |size| Filled::new(program, (size, 0), None, &budget);
        let Some(all) = filled(Size::Normal).all_numbers(inputs) else { return false };
        let once = || Size::ALL.into_iter().map(|size| (size, 0));
        all.iter().all(|had| wrong(&budget, once(), once().count(), |(size, _)| Replay::new(program, nodes, &budget, filled(size).with_numbers(had)).verdict(o)).is_some())
    }

    /// `seen` is what is wrong for random inputs. A program can have a whole number of an input in its text, `cache[3]` for `cache[slot]`, and then it is
    /// right for this one alone.
    fn with_numbers_had(program: &Program, nodes: &[Node], o: &Open, seen: Verdict) -> Verdict {
        let want = program.numbers_of(o.want.of);
        let known = needed(o.node, |k| nodes[k].reads()).into_iter().filter_map(|k| if let Node::Known(p) = &nodes[k] { Some(program.numbers_of(p.of)) } else { None });
        let run: BTreeSet<Id> = known.flatten().collect();
        if want.is_empty() {
            return seen;
        }
        let name = |id: &Id| program.had.get(id).map(|h| h.0.clone()).or_else(|| program.loads.iter().find(|(_, l)| l.iter().any(|l| program.input_of(l.0) == *id)).map(|l| l.0.clone()));
        let names = |ids: &mut dyn Iterator<Item = &Id>| ids.filter_map(name).map(code).collect::<Vec<_>>().join(" and ");
        if !want.union(&run).all(|id| program.had.contains_key(id)) {
            let left = names(&mut want.difference(&run));
            if left.is_empty() || Replay::is_never_right(program, nodes, o, &want.difference(&run).copied().collect::<Vec<_>>()) {
                return seen;
            }
            let message = Message::from(format!("`{}` does not depend on {left} here, and it does in the plan", o.name)).note(format!("the program can have {left} as a number"));
            return Verdict::Numbers(message, format!("write the cells of the inputs with `Recorder(folder, cells=True)`, or give the whole inputs: they say which number {left} had"));
        }
        let budget = Budget::new(STEPS);
        let (mut equal, mut nans) = (true, vec![]);
        for (size, round) in sets() {
            match Replay::new(program, nodes, &budget, Filled::new(program, (size, round), None, &budget).with_numbers(&program.had)).verdict(o) {
                Verdict::Different(text) => return Verdict::Different(format!("{text}, for {}", size.text())),
                Verdict::NoNumber(n) => nans.push(Some(n)),
                Verdict::Unknown if budget.was_short() => equal &= round > 0 || !size.needed(),
                verdict => {
                    nans.push(None);
                    equal &= verdict == Verdict::Equal || round > 0 || !size.needed();
                }
            }
        }
        if let Some(n) = NoNumber::always(nans, LEAST) {
            return Verdict::NoNumber(n);
        }
        let shown: Vec<String> = want.iter().map(|id| {
            let (name, table) = &program.had[id];
            let numbers: Vec<String> = table.cells.cells.iter().take(5).map(|c| c.0.to_string()).collect();
            match &numbers[..] {
                [one] => format!("`{name} = {one}`"),
                all if all.len() < 5 => format!("`{name} = [{}]`", all.join(", ")),
                _ => format!("the `{name}` of this run"),
            }
        }).collect();
        let (shown, all) = (shown.join(" and "), names(&mut want.iter()));
        let text = if equal { format!("`{}` is right for {shown} only: with another number it is not that of the plan", o.name) } else { format!("`{}` has other cells than in the plan, but maybe not for {shown}", o.name) };
        Verdict::Numbers(text.into(), format!("if the program has {all} as an `int`, use the tensor {all} there"))
    }
}

/// The verdict if no cell differs. If all are 0, or could be anything, that says nothing. `top`: the largest number.
fn alike(run: &[Cell], want: &[Cell], top: f64) -> Verdict {
    let mut verdict = if top > 0.0 { Verdict::Equal } else { Verdict::Unknown };
    for (a, b) in run.iter().zip(want) {
        let (hidden, own) = (4.0 * (a.1 + b.1), a.0.abs().max(b.0.abs()).max(top.min(1.0)));
        if a.0.is_nan() || b.0.is_nan() || !hidden.is_finite() {
            return Verdict::Unknown;
        }
        if hidden > HIDDEN * top || hidden > SEEN * own {
            verdict = Verdict::Hidden;
        } else if differ(*a, *b, own) && verdict == Verdict::Equal {
            verdict = Verdict::Unknown;
        }
    }
    verdict
}

/// Where the cell number `k` is.
fn index(mut k: usize, shape: &[usize]) -> Vec<usize> {
    let mut at = vec![];
    for n in shape.iter().rev() {
        at.insert(0, k % n);
        k /= n;
    }
    at
}

pub(crate) struct Replay<'a> {
    program: &'a Program,
    nodes: &'a [Node],
    budget: &'a Budget,
    filled: Filled<'a>,
    cells: HashMap<usize, Option<Cells>>,
    /// `None` for a node of which no NaN is known.
    nans: HashMap<usize, Option<Nan>>,
}

impl Replay<'_> {
    fn verdict(&mut self, o: &Open) -> Verdict {
        let Some(run) = self.of(o.node) else { return self.no_number(o).map_or(Verdict::Unknown, Verdict::NoNumber) };
        let Some(want) = self.wanted(o, &run.shape) else { return Verdict::Unknown };
        if o.kept.contains(&0) && run.cells.iter().all(|c| *c == (0.0, 0.0)) {
            // this rank has nothing but padding
            return Verdict::Equal;
        }
        let top = most(&run.cells).max(most(&want.cells));
        let far = |k: &usize| (run.cells[*k].0 - want.cells[*k].0).abs();
        let Some(k) = (0..run.cells.len()).filter(|k| differ(run.cells[*k], want.cells[*k], top)).max_by(|a, b| far(a).total_cmp(&far(b))) else {
            return alike(&run.cells, &want.cells, top);
        };
        let at = index(k, &run.shape);
        let shown = |n: f64| if n.is_finite() { format!("{:.4}", n).trim_end_matches('0').trim_end_matches('.').to_string() } else { n.to_string() };
        let (a, b) = (run.cells[k].0, want.cells[k].0);
        // small ones would look the same
        let (a, b) = if shown(a) == shown(b) || a.abs().max(b.abs()) < 0.01 { (format!("{a:.4e}"), format!("{b:.4e}")) } else { (shown(a), shown(b)) };
        Verdict::Different(format!("cell {at:?} of `{}` is {a}, and {b} in the plan", o.name))
    }

    /// The cells of the plan, with or without padding, as many as the run has.
    fn wanted(&self, o: &Open, shape: &[usize]) -> Option<Cells> {
        let want = self.filled.piece(&o.want)?;
        // dimensions of one cell say nothing
        let long = |shape: &[usize]| shape.iter().copied().filter(|n| *n > 1).collect::<Vec<_>>();
        let short = || Cells::new(&o.kept, |i| want.at(&i));
        [Some(want.clone()), short()].into_iter().flatten().find(|w| long(shape) == long(&w.shape))
    }

    fn rows(&self, x: &Cells, dim: usize, span: &Span) -> Option<Cells> {
        x.lines(dim, self.budget, |l| Some((span.start..span.start + span.len).map(|k| l.get(k).copied().unwrap_or((0.0, 0.0))).collect()))
    }

    /// Which cells of the first tensor these views of it have. The views of the numbers of the cells say that.
    fn placed(&self, rank: usize, views: &[View], first: &Tensor) -> Option<Cells> {
        let mut at = Cells::of(first.shape.clone(), (0..first.shape.iter().product()).map(|k: usize| (k as f64, 0.0)).collect());
        for v in views {
            let of = v.of()?.id;
            at = self.op(rank, &v.call, &v.outs, v.which, &|t| (t.id == of).then(|| at.clone()))?;
        }
        Some(at)
    }

    fn of(&mut self, node: usize) -> Option<Cells> {
        let nodes = self.nodes;
        for k in needed(node, |k| if self.cells.contains_key(&k) { vec![] } else { nodes[k].reads() }) {
            if !self.cells.contains_key(&k) {
                let made = self.made(&nodes[k]);
                self.cells.insert(k, made);
            }
        }
        self.cells[&node].clone()
    }

    fn made(&self, node: &Node) -> Option<Cells> {
        let read = |k: &usize| self.cells.get(k).cloned().flatten();
        match node {
            Node::Known(p) => self.filled.piece(p),
            Node::Rows { of, dim, span } => self.rows(&read(of)?, *dim, span),
            Node::Op { rank, call, outs, which, reads } => self.op(*rank, call, outs, *which, &|t| read(reads.get(&t.id)?)),
            Node::Reduced { how, parts, out } => {
                // how a small type goes round there is not known
                if is_small(elem(&out.dtype)) || out.dtype == "bool" {
                    return None;
                }
                let (digit, all) = (rounding(elem(&out.dtype))?, parts.iter().map(read).collect::<Option<Vec<_>>>()?);
                let op = match how.as_str() {
                    "sum" | "avg" => "add",
                    "max" => "maximum",
                    "min" => "minimum",
                    _ => return None,
                };
                let (first, rest) = all.split_first()?;
                let sum = rest.iter().try_fold(first.clone(), |x, y| x.both_within(op, digit, &first.shape, y, self.budget))?;
                let n = Cells::of(vec![], vec![(all.len() as f64, 0.0)]);
                (if how == "avg" { sum.both_within("div", digit, &first.shape, &n, self.budget)? } else { sum }).reshaped(&out.shape)
            }
            Node::Gathered { parts, out } => {
                let all = parts.iter().map(read).collect::<Option<Vec<_>>>()?;
                let cells: Vec<Cell> = all.iter().flat_map(|c| c.cells.iter().copied()).collect();
                self.budget.take(cells.len())?;
                Cells::of(vec![cells.len()], cells).reshaped(&out.shape)
            }
            Node::Written { rank, into, views, value, out } => {
                let (into, value) = (read(into)?, read(value)?);
                let at = self.placed(*rank, views, out).filter(|_| into.shape == out.shape)?;
                self.budget.take(into.cells.len())?;
                written(&into, &at, &value)
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{follow, Answer, Finding};
    use test_case::test_case;

    /// Both ranks run the same lines. START is the first cell of the piece, and T the type.
    pub(crate) fn answer(elem: &str, chips: usize, system: &str, run: &[&str]) -> Answer {
        let system = format!(r#"topology
  level chip device
  level node = chip × {chips}  nvswitch bw=900

program
{system}"#).replace("ELEM", elem);
        let float = match elem {
            "f64" => "float64",
            "bf16" => "bfloat16",
            "f16" => "float16",
            _ => "float32",
        };
        let end = if run.contains(&KILLED) { "" } else { "finished\n" };
        let lines: String = run.iter().filter(|l| **l != KILLED).map(|l| if ["input", "begin", "waited", "result", "aten", "read"].iter().any(|w| l.starts_with(w)) { format!("{l}\n") } else { format!("aten::{l} @ f.py:1\n") }).collect();
        let log = |r: usize| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of {chips}
{lines}{end}"#).replace("START", &(3 * r).to_string()).replace(":T[", &format!(":{float}[")));
        follow(&moonlet::System::parse("f", &system).unwrap(), &(0..chips).map(log).collect::<Vec<_>>(), &moonlet::ops::known()).unwrap()
    }

    pub(crate) fn said(elem: &str, chips: usize, system: &str, run: &[&str]) -> String {
        let all = |found: Vec<Finding>| found.iter().map(crate::message::tests::said).collect::<Vec<_>>().join("; ");
        match answer(elem, chips, system, run) {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches".into(),
            Answer::Different(found) => format!("different: {}", all(found)),
            Answer::LooksEqual(found) => format!("looks equal: {}", all(found)),
            Answer::Unclear(found) => format!("unclear: {}", all(found)),
        }
    }

    pub(crate) fn word(said: &str) -> &str {
        said.split(':').next().unwrap()
    }

    /// `x ⊙ m` for a mask that has the whole numbers 0 and 1 in the system, and is `bool` in the run.
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["_to_copy(self=%1, dtype=?dtype) -> %3:T[6]&3", "mul(self=%0, other=%3) -> %9:T[6]&9"] => "matches"; "as numbers")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["mul(self=%0, other=%1) -> %9:T[6]&9"] => "looks equal"; "as it is")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["bitwise_not(self=%1) -> %3:bool[6]&3", "masked_fill(self=%0, mask=%3, value=0) -> %9:T[6]&9"] => "looks equal"; "what is false is hidden")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["masked_fill(self=%0, mask=%1, value=0) -> %9:T[6]&9"] => "different"; "what is true is hidden")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["eq(self=%1, other=0) -> %3:bool[6]&3", "masked_fill(self=%0, mask=%3, value=0) -> %9:T[6]&9"] => "looks equal"; "compared with 0")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["add(self=%1, other=%1, alpha=1) -> %3:bool[6]&3", "_to_copy(self=%3, dtype=?dtype) -> %4:T[6]&4", "mul(self=%0, other=%4) -> %9:T[6]&9"] => "looks equal"; "true and true is true")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["_to_copy(self=%1, dtype=?dtype) -> %2:int64[6]&2", "add(self=%2, other=%2, alpha=1) -> %3:int64[6]&3", "_to_copy(self=%3, dtype=?dtype) -> %4:T[6]&4", "mul(self=%0, other=%4) -> %9:T[6]&9"] => "different"; "1 and 1 is 2")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["add(self=%1, other=%1, alpha=1) -> %3:bool[6]&3", "_to_copy(self=%3, dtype=?dtype) -> %4:int32[6]&4", "bitwise_xor(self=%1, other=%1) -> %5:bool[6]&5", "_to_copy(self=%5, dtype=?dtype) -> %6:int32[6]&6", "add(self=%4, other=%6, alpha=1) -> %7:int32[6]&7", "mul(self=%7, other=%0) -> %9:T[6]&9"] => "unclear"; "true and true, and a 0 that is not known")]
    #[test_case("scale c[t] by=2 → y : {t:6} ELEM ^", "bool", &["add(self=%1, other=%1, alpha=1) -> %3:bool[6]&3", "_to_copy(self=%3, dtype=?dtype) -> %9:T[6]&9"] => "different"; "true and true is no 2")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["bitwise_xor(self=%1, other=%1) -> %3:bool[6]&3", "masked_fill(self=%0, mask=%3, value=0) -> %9:T[6]&9"] => "unclear"; "an operation that is not known")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "float64", &["_to_copy(self=%1, dtype=?dtype) -> %3:T[6]&3", "mul(self=%0, other=%3) -> %9:T[6]&9"] => "different"; "another type")]
    #[test_case("mul c[t], x[t] → y : {t:6} ELEM ^", "bool", &["_to_copy(self=%1, dtype=?dtype) -> %3:T[6]&3", "mul(self=%3, other=%3) -> %4:T[6]&4", "mul(self=%0, other=%4) -> %9:T[6]&9"] => "looks equal"; "the square of 0 and 1")]
    #[test_case("softmax b[t] over=t → y : {t:6} ELEM ^", "bool", &["bitwise_not(self=%1) -> %3:bool[6]&3", "masked_fill(self=%0, mask=%3, value=-inf) -> %4:T[6]&4", "softmax(self=%4, dim=0, dtype=none) -> %9:T[6]&9"] => "looks equal"; "hidden in a softmax")]
    #[test_case("softmax b[t] over=t → y : {t:6} ELEM ^", "bool", &["_to_copy(self=%1, dtype=?dtype) -> %3:T[6]&3", "add(self=%0, other=%3, alpha=1) -> %4:T[6]&4", "softmax(self=%4, dim=0, dtype=none) -> %9:T[6]&9"] => "different"; "added as 0 and 1")]
    fn truths(last: &str, dtype: &str, run: &[&str]) -> String {
        let after = if last.contains("b[t]") { "chip:e3" } else { "chip:e1" };
        let system = format!(r#"  chip:ld1: load x ← ext → x : {{t:6}} ELEM ^
  chip:ld2: load m ← ext → m : {{t:6}} i32 ^
  chip:e1: convert m[t] → c : {{t:6}} ELEM ^  after(chip:ld2)
  chip:e2: log c[t] → l : {{t:6}} ELEM ^  after(chip:e1)
  chip:e3: add x[t], l[t] → b : {{t:6}} ELEM ^  after(chip:ld1, chip:e2)
  chip:e4: {last}  after({after}, chip:ld1)
  return y
"#);
        let mask = format!("input m %1:{dtype}[6]&1 at [0]");
        word(&said("f32", 1, &system, &[&[X, &mask], run, &[END]].concat())).into()
    }

    const COPY: &str = "_to_copy(self=%1, dtype=?dtype) -> %9:T[6]&9";

    /// `c` and its square are two values of the system, and one if the mask is 0 and 1.
    #[test_case("bool", "" => "looks equal"; "a mask")]
    #[test_case("int64", "" => "different"; "numbers")]
    #[test_case("bool", "layer:2=0, " => "looks equal"; "an entry of a mask")]
    #[test_case("int64", "layer:2=0, " => "different"; "an entry of numbers")]
    fn a_value_instead_of_its_square(dtype: &str, entry: &str) -> String {
        let name = if entry.is_empty() { "m" } else { "m@0" };
        let load = if entry.is_empty() { "load m".into() } else { format!("load m[{entry}t]") };
        let system = format!(r#"  chip:ld1: {load} ← ext → {name} : {{t:6}} i32 ^
  chip:e1: convert {name}[t] → c : {{t:6}} f32 ^  after(chip:ld1)
  chip:e2: mul c[t], c[t] → y : {{t:6}} f32 ^  after(chip:e1)
  return y
"#);
        word(&said("f32", 1, &system, &[&format!("input {name} %1:{dtype}[6]&1 at [0]"), COPY, END])).into()
    }

    /// The sum of `bool` over the ranks is whether one of them has it, and not how many.
    #[test_case("gt(self=%1, other=0) -> %3:bool[1]&3" => "unclear"; "whether")]
    #[test_case("_to_copy(self=%1, dtype=?dtype) -> %3:int64[1]&3" => "looks equal"; "how many")]
    fn a_sum_over_the_ranks(made: &str) -> String {
        let system = r#"  chip:ld1: load m ← ext → m : {t:2/chip} i32
  chip:e1: convert m[t/chip] → c : {t:2/chip} f32  after(chip:ld1)
  chip:e2: sum c[t/chip] over=t → l : {} f32 +chip  after(chip:e1)
  nvswitch:ar1: all_reduce l group=chip op=sum order=[0 1] → y : {} f32 ^  after(chip:e2)
  return y
"#;
        let dtype = if made.contains("bool") { "bool" } else { "int64" };
        let run = ["input m %1:bool[1]&1", made, &format!("view(self=%3, size=[]) -> %2:{dtype}[]&3"), "begin 0 c10d::allreduce_(tensors=[%2]) group 0 [0,1] reduce sum @ f.py:2", "waited 0", "_to_copy(self=%2, dtype=?dtype) -> %9:T[]&9", END];
        word(&said("f32", 2, system, &run)).into()
    }

    /// A row of `t`, or the sum of `x` up to it, behind a softmax. The first answer is without the numbers of the run, and the second one is with `ids = 3`.
    #[test_case(true, "slice(self=%0, dim=0, start=3, end=4, step=1) -> %9:float32[1,4]&0" => ["unclear"; 2]; "the row of an int")]
    #[test_case(true, "slice(self=%0, dim=0, start=2, end=3, step=1) -> %9:float32[1,4]&0" => ["unclear", "different"]; "another row")]
    #[test_case(true, "slice(self=%0, dim=0, start=3, end=4, step=1) -> %3:float32[1,4]&0\naten::relu(self=%3) -> %4:float32[1,4]&4\naten::neg(self=%3) -> %5:float32[1,4]&5\naten::relu(self=%5) -> %6:float32[1,4]&6\naten::sub(self=%4, other=%6, alpha=1) -> %9:float32[1,4]&9" => ["unclear"; 2]; "and steps that no rule knows")]
    #[test_case(true, "neg(self=%0) -> %3:float32[5,4]&3\naten::slice(self=%3, dim=0, start=3, end=4, step=1) -> %9:float32[1,4]&3" => ["different"; 2]; "what no row is")]
    #[test_case(true, "_local_scalar_dense(self=%1) -> 3\naten::slice(self=%0, dim=0, start=3, end=4, step=1) -> %9:float32[1,4]&0" => ["unclear"; 2]; "a number that is read from the tensor")]
    #[test_case(true, "index_select(self=%0, dim=0, index=%1) -> %9:float32[1,4]&9" => ["matches"; 2]; "the tensor")]
    #[test_case(true, "add(self=%1, other=1, alpha=1) -> %3:int64[1]&3\naten::index_select(self=%0, dim=0, index=%3) -> %9:float32[1,4]&9" => ["different"; 2]; "the row after that of the tensor")]
    #[test_case(false, "slice(self=%0, dim=1, start=0, end=4, step=1) -> %3:float32[1,4]&0\naten::softmax(self=%3, dim=-1, dtype=none) -> %4:float32[1,4]&4\naten::slice(self=%2, dim=0, start=0, end=4, step=1) -> %5:float32[4,4]&2\naten::mm(self=%4, mat2=%5) -> %9:float32[1,4]&9" => ["unclear"; 2]; "the places up to an int")]
    #[test_case(false, "slice(self=%0, dim=1, start=0, end=3, step=1) -> %3:float32[1,3]&0\naten::softmax(self=%3, dim=-1, dtype=none) -> %4:float32[1,3]&4\naten::slice(self=%2, dim=0, start=0, end=3, step=1) -> %5:float32[3,4]&2\naten::mm(self=%4, mat2=%5) -> %9:float32[1,4]&9" => ["unclear", "different"]; "one place too few")]
    fn a_number_in_the_text(row: bool, run: &str) -> [String; 2] {
        let named = with_an_int(row, true, run);
        // the same if the program does not name the input, but then the cells are only compared with its numbers
        if !run.contains("%1") && !run.contains("neg(self=%0)") {
            let unnamed = with_an_int(row, false, run);
            assert_eq!(named.clone().map(|s| word(&s).to_string()), unnamed.map(|s| word(&s).to_string()));
        }
        named.map(|s| word(&s).to_string())
    }

    fn with_an_int(row: bool, named: bool, run: &str) -> [String; 2] {
        let head = r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load ids ← ext → ids : {tok:1} i32 ^
"#;
        let system = moonlet::System::parse("f", &(head.to_string() + if row {
            "  chip:ld2: load t ← ext → t : {v:5, h:4} f32 ^\n  chip:e1: lookup t[v, h], ids[tok] axis=v → y : {tok:1, h:4} f32 ^  after(chip:ld1, chip:ld2)\n  return y\n"
        } else {
            r#"  chip:ld2: load x ← ext → x : {tok:1, v:5} f32 ^
  chip:ld3: load w ← ext → w : {v:5, h:4} f32 ^
  chip:e1: position axis=v → q : {v:5} i32 ^
  chip:e2: causal_inf x[tok, v], ids[tok], q[v] → m : {tok:1, v:5} f32 ^  after(chip:ld1, chip:ld2, chip:e1)
  chip:e3: softmax m[tok, v] over=v → p : {tok:1, v:5} f32 ^  after(chip:e2)
  chip:e4: matmul p[tok, v], w[v, h] contract=v → y : {tok:1, h:4} f32 ^  after(chip:e3, chip:ld3)
  return y
"#
        })).unwrap();
        let inputs = if row { "input t %0:float32[5,4]&0 at [0,0]\n" } else { "input x %0:float32[1,5]&0 at [0,0]\ninput w %2:float32[5,4]&2 at [0,0]\n" };
        let ids = if named { "input ids %1:int64[1]&1 at [0]\naten::ge(self=%1, other=0) -> %20:bool[1]&20 @ f.py:1\n" } else { "" };
        let run: String = format!("aten::{run}").lines().map(|l| format!("{l} @ f.py:1\n")).collect();
        let logs = [("rank0.rec".to_string(), format!(r#"moonlet recording 1
torch 2.16.0
rank 0 of 1
{inputs}{ids}{run}result %9 @ f.py:2
finished
"#))];
        let known = moonlet::ops::known();
        let had = crate::inputs::of_whole_numbers(&system, &known).unwrap().into_iter().map(|i| (i, vec![3.0])).collect();
        [vec![], had].map(|had| match crate::follow_with(&system, &logs, &known, had).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches:".to_string(),
            Answer::LooksEqual(f) => format!("looks equal: {f:?}"),
            Answer::Different(f) => format!("different: {f:?}"),
            Answer::Unclear(f) => format!("unclear: {}", f.iter().flat_map(|f| [Some(crate::message::tests::said(f)), f.help.clone()]).flatten().collect::<Vec<_>>().join("; ")),
        })
    }

    /// Each rank has a half of the row, and gathers it.
    #[test_case("start=3, end=4", "cat(tensors=[%4, %5], dim=1) -> %6:float32[1,4]&6" => ["unclear"; 2]; "the row of an int")]
    #[test_case("start=2, end=3", "cat(tensors=[%4, %5], dim=1) -> %6:float32[1,4]&6" => ["unclear", "different"]; "another row")]
    #[test_case("start=3, end=4", "cat(tensors=[%5, %4], dim=1) -> %7:float32[1,4]&7 @ f.py:3\naten::slice(self=%7, dim=1, start=0, end=2, step=1) -> %8:float32[1,2]&7 @ f.py:3\naten::slice(self=%7, dim=1, start=2, end=4, step=1) -> %9:float32[1,2]&7 @ f.py:3\naten::cat(tensors=[%9, %8], dim=1) -> %6:float32[1,4]&6" => ["unclear"; 2]; "joined in another order and back")]
    fn a_row_that_is_gathered(row: &str, join: &str) -> [&'static str; 2] {
        let system = moonlet::System::parse("f", r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load ids ← ext → ids : {tok:1} i32 ^
  chip:ld2: load t ← ext → t : {v:5, h:4/chip} f32
  chip:e1: lookup t[v, h/chip], ids[tok] axis=v → p : {tok:1, h:4/chip} f32  after(chip:ld1, chip:ld2)
  nvswitch:ag1: all_gather p group=chip axis=h order=[0 1] → y : {tok:1, h:4} f32 ^  after(chip:e1)
  return y
"#).unwrap();
        let logs = [0, 1].map(|r| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
input t %0:float32[5,2]&0 at [0,{}]
input ids %1:int64[1]&1 at [0]
aten::slice(self=%0, dim=0, {row}, step=1) -> %2:float32[1,2]&0 @ f.py:1
aten::clone(self=%2, memory_format=none) -> %3:float32[1,2]&3 @ f.py:1
begin 0 c10d::allgather_(output_tensors=[[%4:float32[1,2]&4, %5:float32[1,2]&5]], input_tensors=[%3]) group 0 [0,1] @ f.py:2
waited 0
aten::{join} @ f.py:3
result %6 @ f.py:4
finished
"#, 2 * r)));
        let known = moonlet::ops::known();
        let had = crate::inputs::of_whole_numbers(&system, &known).unwrap().into_iter().map(|i| (i, vec![3.0])).collect();
        [vec![], had].map(|had| match crate::follow_with(&system, &logs, &known, had).unwrap() {
            Answer::Unclear(_) => "unclear",
            Answer::Different(_) => "different",
            other => panic!("{other:?}"),
        })
    }

    #[test]
    fn what_is_said_of_a_number_in_the_text() {
        let row = "slice(self=%0, dim=0, start=3, end=4, step=1) -> %9:float32[1,4]&0";
        let [without, with] = with_an_int(true, true, row);
        assert!(without.ends_with("`y` does not depend on `ids` here, and it does in the plan\n  note: the program can have `ids` as a number; write the cells of the inputs with `Recorder(folder, cells=True)`, or give the whole inputs: they say which number `ids` had"), "{without}");
        assert!(with.ends_with("`y` is right for `ids = 3` only: with another number it is not that of the plan; if the program has `ids` as an `int`, use the tensor `ids` there"), "{with}");
        let [without, _] = with_an_int(true, false, row);
        assert!(without.contains("the recording does not say which tensor is the input `ids`, or the run does not read it; if the program has `ids` as a number, record a tensor `ids`, or give the whole inputs"), "{without}");
    }

    /// `k` is written to a cache at an int, and the cache or this row of it is returned. The first answer is without the numbers of the run, and the
    /// second one is with `slot = 3`.
    #[test_case("y", "slice(self=%0, dim=0, start=3, end=4, step=1) -> %3:float32[1,4]&0\naten::copy_(self=!%3, src=%2, non_blocking=false) -> %3", 0 => ["unclear"; 2]; "written at an int")]
    #[test_case("y", "slice(self=%0, dim=0, start=2, end=3, step=1) -> %3:float32[1,4]&0\naten::copy_(self=!%3, src=%2, non_blocking=false) -> %3", 0 => ["unclear", "different"]; "written at another one")]
    #[test_case("r", "index_copy_(self=!%0, dim=0, index=%1, source=%2) -> %0\naten::slice(self=%0, dim=0, start=3, end=4, step=1) -> %3:float32[1,4]&0", 3 => ["different", "unclear"]; "read at an int")]
    #[test_case("r", "index_copy_(self=!%0, dim=0, index=%1, source=%2) -> %0\naten::slice(self=%0, dim=0, start=2, end=3, step=1) -> %3:float32[1,4]&0", 3 => ["different"; 2]; "read at another one")]
    #[test_case("r", "relu(self=%0) -> %3:float32[5,4]&3", 2 => ["looks equal"; 2]; "what was written is what is read")]
    #[test_case("r", "relu(self=%2) -> %3:float32[1,4]&3", 3 => ["different"; 2]; "something else than what was written")]
    fn a_place_of_a_cache(result: &str, run: &str, made: usize) -> [&'static str; 2] {
        let system = moonlet::System::parse("f", &format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load c ← ext → c : {{v:5, h:4}} f32 ^
  chip:ld2: load slot ← ext → slot : {{tok:1}} i32 ^
  chip:ld3: load k ← ext → k : {{tok:1, h:4}} f32 ^
  chip:e1: update c[v, h], slot[tok], k[tok, h] axis=v → y : {{v:5, h:4}} f32 ^  after(chip:ld1, chip:ld2, chip:ld3)
  chip:e2: lookup y[v, h], slot[tok] axis=v → r : {{tok:1, h:4}} f32 ^  after(chip:e1)
  return {result}
"#)).unwrap();
        let run: String = format!("aten::{run}").lines().map(|l| format!("{l} @ f.py:1\n")).collect();
        let log = format!(r#"moonlet recording 1
torch 2.16.0
rank 0 of 1
input c %0:float32[5,4]&0 at [0,0]
input slot %1:int64[1]&1 at [0]
input k %2:float32[1,4]&2 at [0,0]
{run}result %{made} @ f.py:2
finished
"#);
        let known = moonlet::ops::known();
        let had = crate::inputs::of_whole_numbers(&system, &known).unwrap().into_iter().map(|i| (i, vec![3.0])).collect();
        [vec![], had].map(|had| match crate::follow_with(&system, &[("rank0.rec".into(), log.clone())], &known, had).unwrap() {
            Answer::Matches(_) | Answer::MatchesIf(..) => "matches",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Different(_) => "different",
            Answer::Unclear(_) => "unclear",
        })
    }

    /// Each rank adds 1 to its part of a sum, and 2 is taken away after it. That is right in the end, so the answer rests on the other result.
    #[test_case(3.0 => "unclear"; "the row of an int")]
    #[test_case(2.0 => "different"; "another row")]
    fn a_number_before_the_sum(ids: f64) -> &'static str {
        let system = moonlet::System::parse("f", r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load ids ← ext → ids : {tok:1} i32 ^
  chip:ld2: load t ← ext → t : {v:5, h:4/chip} f32
  chip:e1: lookup t[v, h/chip], ids[tok] axis=v → r : {tok:1, h:4/chip} f32  after(chip:ld1, chip:ld2)
  chip:e2: sum t[v, h/chip] over=h → y.p : {v:5} f32 +chip  after(chip:ld2)
  nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {v:5} f32 ^  after(chip:e2)
  return y, r
"#).unwrap();
        let logs = [0, 1].map(|r| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
input t %0:float32[5,2]&0 at [0,{}]
input ids %1:int64[1]&1 at [0]
aten::slice(self=%0, dim=0, start=3, end=4, step=1) -> %2:float32[1,2]&0 @ f.py:1
aten::sum(self=%0, dim=[1], keepdim=false, dtype=none) -> %3:float32[5]&3 @ f.py:1
aten::add(self=%3, other=1, alpha=1) -> %4:float32[5]&4 @ f.py:1
begin 0 c10d::allreduce_(tensors=[%4]) group 0 [0,1] reduce sum @ f.py:2
waited 0
aten::sub(self=%4, other=2, alpha=1) -> %5:float32[5]&5 @ f.py:3
result %5 @ f.py:4
result %2 @ f.py:4
finished
"#, 2 * r)));
        let known = moonlet::ops::known();
        let had = crate::inputs::of_whole_numbers(&system, &known).unwrap().into_iter().map(|i| (i, vec![ids])).collect();
        match crate::follow_with(&system, &logs, &known, had).unwrap() {
            Answer::Unclear(_) => "unclear",
            Answer::Different(_) => "different",
            other => panic!("{other:?}"),
        }
    }

    /// A mask of `bool` is no number that a program has in its text, also if it hides nothing in this run.
    #[test]
    fn a_mask_that_is_forgotten() {
        let system = r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {t:6} f32 ^
  chip:ld2: load m ← ext → m : {t:6} i32 ^
  chip:e1: convert m[t] → c : {t:6} f32 ^  after(chip:ld2)
  chip:e2: mul x[t], c[t] → y : {t:6} f32 ^  after(chip:ld1, chip:e1)
  return y
"#;
        let (system, known) = (moonlet::System::parse("f", system).unwrap(), moonlet::ops::known());
        let log = r#"moonlet recording 1
torch 2.16.0
rank 0 of 1
input x %0:float32[6]&0 at [0]
input m %1:bool[6]&1 at [0]
aten::bitwise_not(self=%1) -> %2:bool[6]&2 @ f.py:1
result %0 @ f.py:2
finished
"#;
        for had in [vec![], crate::inputs::of_whole_numbers(&system, &known).unwrap().into_iter().map(|i| (i, vec![1.0; 6])).collect()] {
            let said = crate::follow_with(&system, &[("rank0.rec".into(), log.into())], &known, had).unwrap();
            assert!(matches!(said, Answer::Different(_)), "{said:?}");
        }
    }

    /// The mask is `bool` on rank 0, and numbers on rank 1.
    #[test]
    fn a_mask_of_two_types() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load m ← ext → m : {t:6} i32 ^
  chip:e1: convert m[t] → y : {t:6} f32 ^  after(chip:ld1)
  return y
"#;
        let log = |r: usize, dtype: &str| (format!("rank{r}.rec"), format!(r#"moonlet recording 1
torch 2.16.0
rank {r} of 2
input m %1:{dtype}[6]&1 at [0]
aten::_to_copy(self=%1, dtype=?dtype) -> %9:float32[6]&9 @ f.py:1
{END}
finished
"#));
        let said = follow(&moonlet::System::parse("f", system).unwrap(), &[log(0, "bool"), log(1, "int64")], &moonlet::ops::known()).unwrap();
        assert!(matches!(said, Answer::Unclear(_)), "{said:?}");
    }

    /// The log just ends.
    const KILLED: &str = "killed";

    const X: &str = "input x %0:T[6]&0 at [0]";

    const END: &str = "result %9 @ f.py:9";

    /// One device that computes `y` from `x`, and the lines of the run between the input and the result.
    fn alone(elem: &str, lines: &[&str], run: &[&str]) -> String {
        let mut text = "  chip:ld1: load x ← ext → x : {t:6} ELEM ^\n".to_string();
        for (k, l) in lines.iter().enumerate() {
            text += &format!("  chip:e{}: {l} ELEM ^  after({})\n", k + 1, if k == 0 { "chip:ld1".into() } else { format!("chip:e{k}") });
        }
        said(elem, 1, &(text + "  return y\n"), &[&[X], run, &[END]].concat())
    }

    #[test_case("f32", &["abs(self=%0) -> %9:T[6]&9"] => "different"; "the root of the square is not x")]
    #[test_case("f32", &["neg(self=%0) -> %3:T[6]&3", "relu(self=%0) -> %4:T[6]&4", "relu(self=%3) -> %5:T[6]&5", "sub(self=%4, other=%5, alpha=1) -> %9:T[6]&9"] => "looks equal"; "another way to write it")]
    #[test_case("f32", &["add(self=%0, other=100000000.0, alpha=1) -> %3:T[6]&3", "abs(self=%3) -> %4:T[6]&4", "sub(self=%4, other=100000003.0, alpha=1) -> %9:T[6]&9"] => "unclear"; "a number that f32 does not have")]
    #[test_case("f64", &["add(self=%0, other=100000000.0, alpha=1) -> %3:T[6]&3", "abs(self=%3) -> %4:T[6]&4", "sub(self=%4, other=100000003.0, alpha=1) -> %9:T[6]&9"] => "different"; "and f64 has")]
    #[test_case("f32", &["exp(self=%0) -> %3:T[6]&3", "log(self=%3) -> %9:T[6]&9"] => "unclear"; "numbers that become too large on the way")]
    #[test_case("f32", &["erfinv(self=%0) -> %9:T[6]&9"] => "unclear"; "an operation that is not known")]
    #[test_case("f32", &["ge(self=%0, other=0) -> %3:bool[6]&3", "where(condition=%3, self=%0, other=%0) -> %4:T[6]&4", "abs(self=%4) -> %9:T[6]&9"] => "unclear"; "an input that can be a mask")]
    fn the_same_as_x(elem: &str, run: &[&str]) -> String {
        word(&alone(elem, &["maximum x[t], x[t] → y : {t:6}"], run)).into()
    }

    /// `x − x[k] ⊙ w[k]` for a triangle of zeros or of ones, a window of one cell, and a wait.
    #[test_case(&["zeros(size=[6, 6], dtype=none) -> %3:T[6,6]&3", "view(self=%0, size=[6, 1]) -> %4:T[6,1]&0", "linalg_solve_triangular(self=%3, B=%4, upper=false, left=true, unitriangular=true) -> %5:T[6,1]&5"] => "looks equal"; "nothing to solve")]
    #[test_case(&["ones(size=[6, 6], dtype=none) -> %3:T[6,6]&3", "view(self=%0, size=[6, 1]) -> %4:T[6,1]&0", "linalg_solve_triangular(self=%3, B=%4, upper=false, left=true, unitriangular=true) -> %5:T[6,1]&5"] => "different"; "a triangle of ones")]
    #[test_case(&["ones(size=[6, 6], dtype=none) -> %3:T[6,6]&3", "view(self=%0, size=[1, 6]) -> %4:T[1,6]&0", "linalg_solve_triangular(self=%3, B=%4, upper=false, left=false, unitriangular=true) -> %5:T[1,6]&5"] => "unclear"; "from the right")]
    #[test_case(&["ones(size=[1, 1, 1], dtype=none) -> %3:T[1,1,1]&3", "view(self=%0, size=[1, 1, 6]) -> %4:T[1,1,6]&0", "convolution(input=%4, weight=%3, bias=none, stride=[1], padding=[0], dilation=[1], transposed=false, output_padding=[0], groups=1) -> %5:T[1,1,6]&5"] => "looks equal"; "a window of one cell")]
    #[test_case(&["ones(size=[1, 1, 1], dtype=none) -> %3:T[1,1,1]&3", "ones(size=[1], dtype=none) -> %6:T[1]&6", "view(self=%0, size=[1, 1, 6]) -> %4:T[1,1,6]&0", "convolution(input=%4, weight=%3, bias=%6, stride=[1], padding=[0], dilation=[1], transposed=false, output_padding=[0], groups=1) -> %5:T[1,1,6]&5"] => "different"; "a window with a bias")]
    #[test_case(&["ones(size=[1, 1, 1], dtype=none) -> %3:T[1,1,1]&3", "view(self=%0, size=[1, 1, 6]) -> %4:T[1,1,6]&0", "convolution(input=%4, weight=%3, bias=none, stride=[1], padding=[0], dilation=[1], transposed=true, output_padding=[0], groups=1) -> %5:T[1,1,6]&5"] => "unclear"; "a window that is transposed")]
    #[test_case(&["view(self=%0, size=[6, 1]) -> %3:T[6,1]&0", "abs(self=%3) -> %4:T[6,1]&4", "wait_tensor(tensor=%4) -> %5:T[6,1]&4"] => "different"; "a wait after something else")]
    fn sums_of_products(run: &[&str]) -> String {
        word(&alone("f32", &["maximum x[t], x[t] → y : {t:6}"], &[run, &["view(self=%5, size=[6]) -> %9:T[6]&5"]].concat())).into()
    }

    /// `max(x, 0)`, and a cell of -1e9 before the others, as masks have it.
    #[test_case(&["neg(self=%0) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "add(self=%0, other=%4, alpha=1) -> %5:T[6]&5"], "-1000000000.0" => "looks equal"; "the same")]
    #[test_case(&["abs(self=%0) -> %5:T[6]&5"], "-1000000000.0" => "unclear"; "another function")]
    #[test_case(&["sigmoid(self=%0) -> %5:T[6]&5"], "-1000000000.0" => "unclear"; "a function that is far off")]
    #[test_case(&["sigmoid(self=%0) -> %3:T[6]&3", "relu(self=%0) -> %4:T[6]&4", "add(self=%3, other=%4, alpha=1) -> %6:T[6]&6", "add(self=%6, other=1000000000.0, alpha=1) -> %7:T[6]&7", "sub(self=%7, other=1000000000.0, alpha=1) -> %5:T[6]&5"], "-1000000000.0" => "unclear"; "another function that lost its digits")]
    #[test_case(&["neg(self=%0) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "add(self=%0, other=%4, alpha=1) -> %5:T[6]&5"], "-10.0" => "looks equal"; "the same beside a small number")]
    #[test_case(&["abs(self=%0) -> %5:T[6]&5"], "-10.0" => "different"; "another function beside a small number")]
    #[test_case(&["neg(self=%0) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "add(self=%0, other=%4, alpha=1) -> %5:T[6]&5"], "-3.4028234663852886e38" => "looks equal"; "the same beside the smallest number")]
    #[test_case(&["sigmoid(self=%0) -> %5:T[6]&5"], "-3.4028234663852886e38" => "unclear"; "another function beside the smallest number")]
    fn beside_a_mask(run: &[&str], hides: &str) -> String {
        let system = format!("  chip:ld1: load x ← ext → x : {{t:6}} ELEM ^
  chip:e1: clamp_min x[t] by=0 → a : {{t:6}} ELEM ^  after(chip:ld1)
  chip:e2: position axis=t → p : {{t:6}} i32 ^
  chip:e3: clamp_max p[t] by=1 → q : {{t:6}} i32 ^  after(chip:e2)
  chip:e4: convert q[t] → r : {{t:6}} ELEM ^  after(chip:e3)
  chip:e5: offset r[t] by=-1 → s : {{t:6}} ELEM ^  after(chip:e4)
  chip:e6: scale s[t] by={} → u : {{t:6}} ELEM ^  after(chip:e5)
  chip:e7: add a[t], u[t] → y : {{t:6}} ELEM ^  after(chip:e1, chip:e6)
  return y
", hides.trim_start_matches('-'));
        let fill = format!("masked_fill(self=%12, mask=%11, value={hides}) -> %13:T[6]&13");
        let mask = ["arange(end=6, dtype=none) -> %10:int64[6]&10", "eq(self=%10, other=0) -> %11:bool[6]&11", "zeros(size=[6], dtype=none) -> %12:T[6]&12", &fill, "add(self=%5, other=%13, alpha=1) -> %9:T[6]&9"];
        word(&said("f32", 1, &system, &[&[X], run, &mask, &[END]].concat())).into()
    }

    /// For negative inputs all cells are 0 behind the wrong bound, and `topk` has the same value more than once.
    #[test_case("min=0" => "different"; "a bound that the system does not have")]
    #[test_case("min=-1000" => "looks equal"; "the bound of the system")]
    fn the_largest_of_equal_cells(bound: &str) -> String {
        let run = [&format!("clamp(self=%0, {bound}, max=none) -> %3:T[6]&3"), "neg(self=%3) -> %4:T[6]&4", "neg(self=%4) -> %5:T[6]&5", "topk(self=%5, k=1, dim=-1, largest=true, sorted=true) -> [%6:T[1]&6, %7:int64[1]&7]", "squeeze(self=%6, dim=-1) -> %8:T[]&6", "alias(self=%8) -> %9:T[]&6"];
        word(&alone("f32", &["clamp_min x[t] by=-1000 → a : {t:6}", "amax a[t] over=t → y : {}"], &run)).into()
    }

    /// Norms, of which the system has the formula, and mistakes in them. The last line of the system makes y.
    #[test_case("sum a[t] over=t → b : {}", "sqrt b[] → y : {}", "linalg_vector_norm(self=%0, ord=2.0, dim=none, keepdim=false, dtype=none)" => "matches"; "of all cells")]
    #[test_case("sum a[t] over=t → b : {}", "sqrt b[] → y : {}", "norm(self=%0, p=2, dim=[0], keepdim=false)" => "looks equal"; "by the older name")]
    #[test_case("sum a[t] over=t → b : {}", "sqrt b[] → y : {}", "linalg_vector_norm(self=%0, ord=1, dim=none, keepdim=false, dtype=none)" => "different"; "another order")]
    #[test_case("sum a[t] over=t → b : {}", "sqrt b[] → y : {}", "linalg_vector_norm(self=%0, ord=3, dim=none, keepdim=false, dtype=none)" => "unclear"; "an order that is not known")]
    #[test_case("sqrt a[t] → c : {t:6}", "sum c[t] over=t → y : {}", "linalg_vector_norm(self=%0, ord=1, dim=[-1], keepdim=false, dtype=none)" => "looks equal"; "the first order")]
    #[test_case("sqrt a[t] → c : {t:6}", "amax c[t] over=t → y : {}", "linalg_vector_norm(self=%0, ord=inf, dim=[0], keepdim=false, dtype=none)" => "looks equal"; "the largest cell")]
    fn norms(second: &str, last: &str, run: &str) -> String {
        word(&alone("f32", &["mul x[t], x[t] → a : {t:6}", second, last], &[&format!("{run} -> %9:T[]&9")])).into()
    }

    /// The gradient of an entry goes back to its place.
    #[test_case("dim=0, index=1" => "looks equal"; "the second row")]
    #[test_case("dim=-2, index=-1" => "looks equal"; "counted from the end")]
    #[test_case("dim=0, index=0" => "different"; "the first one")]
    fn the_gradient_of_a_row(at: &str) -> String {
        let system = r#"  chip:ld1: load g ← ext → g : {h:3} ELEM ^
  chip:ld2: load w ← ext → w : {r:2, h:3} ELEM ^
  chip:e1: select w[r, h] axis=r index=1 → a : {h:3} ELEM ^  after(chip:ld2)
  chip:e2: matmul g[h], a[h] contract=h → y : {} ELEM ^  after(chip:ld1, chip:e1)
  return y
"#;
        let back = format!("select_backward(grad_output=%0, input_sizes=[2, 3], {at}) -> %3:T[2,3]&3");
        word(&said("f32", 1, system, &["input g %0:T[3]&0 at [0]", "input w %1:T[2,3]&1 at [0,0]", &back, "mul(self=%3, other=%1) -> %4:T[2,3]&4", "sum(self=%4, dtype=none) -> %9:T[]&9", END])).into()
    }

    /// Which cell is the largest or the smallest one, of a value that the system writes in another way.
    #[test_case("argmax(self=%4, dim=-1, keepdim=false) -> %9:int64[2]&9" => "looks equal"; "in each row")]
    #[test_case("argmin(self=%3, dim=1, keepdim=false) -> %9:int64[2]&9" => "looks equal"; "the smallest of the negative")]
    #[test_case("argmin(self=%4, dim=1, keepdim=false) -> %9:int64[2]&9" => "different"; "the smallest")]
    #[test_case("argmax(self=%0, dim=1, keepdim=false) -> %9:int64[2]&9" => "different"; "without the size")]
    fn where_the_largest_is(last: &str) -> String {
        let system = r#"  chip:ld1: load x ← ext → x : {t:2, h:4} ELEM ^
  chip:e1: mul x[t, h], x[t, h] → a : {t:2, h:4} ELEM ^  after(chip:ld1)
  chip:e2: sqrt a[t, h] → b : {t:2, h:4} ELEM ^  after(chip:e1)
  chip:e3: topk b[t, h] over=h k=best:1 → v : {t:2, best:1} ELEM ^, id : {t:2, best:1} i32 ^  after(chip:e2)
  chip:e4: select id[t, best] axis=best index=0 → y : {t:2} i32 ^  after(chip:e3)
  return y
"#;
        word(&said("f32", 1, system, &["input x %0:T[2,4]&0 at [0,0]", "abs(self=%0) -> %4:T[2,4]&4", "neg(self=%4) -> %3:T[2,4]&3", last, END])).into()
    }

    /// The largest of many cells is only negative if all of them are.
    #[test_case("abs(self=%3) -> %4:T[]&4", "mul(self=%3, other=%4) -> %9:T[]&9" => "different"; "x · |x| for x · x")]
    #[test_case("abs(self=%3) -> %4:T[]&4", "mul(self=%4, other=%4) -> %9:T[]&9" => "looks equal"; "|x| · |x|")]
    fn the_square_of_the_largest(abs: &str, last: &str) -> String {
        let system = r#"  chip:ld1: load x ← ext → x : {t:64} ELEM ^
  chip:e1: amax x[t] over=t → a : {} ELEM ^  after(chip:ld1)
  chip:e2: mul a[], a[] → y : {} ELEM ^  after(chip:e1)
  return y
"#;
        word(&said("f32", 1, system, &["input x %0:T[64]&0 at [0]", "amax(self=%0, dim=[0], keepdim=false) -> %3:T[]&3", abs, last, END])).into()
    }

    /// `x + 1e6 - 1e6` in another order loses digits, and the run is not wrong because of that.
    #[test_case("sub(self=%4, other=1000000.0, alpha=1) -> %9:T[6]&9" => "unclear"; "digits that are lost")]
    #[test_case("sub(self=%4, other=999000.0, alpha=1) -> %9:T[6]&9" => "different"; "more than that")]
    fn large_numbers_that_go_away(last: &str) -> String {
        word(&alone("f32", &["silu x[t] → y : {t:6}"], &["silu(self=%0) -> %3:T[6]&3", "add(self=%3, other=1000000.0, alpha=1) -> %5:T[6]&5", "abs(self=%5) -> %4:T[6]&4", last])).into()
    }

    /// Mistakes that ordinary numbers do not show.
    #[test_case(&["mul x[t], x[t] → a : {t:6}", "sqrt a[t] → y : {t:6}"], &["mul(self=%0, other=%0) -> %3:T[6]&3", "add(self=%3, other=0.000000001, alpha=1) -> %4:T[6]&4", "abs(self=%4) -> %5:T[6]&5", "sqrt(self=%5) -> %9:T[6]&9"], "near 0.001"; "an eps")]
    #[test_case(&["clamp_max x[t] by=1000 → y : {t:6}"], &["abs(self=%0) -> %3:T[6]&3", "neg(self=%3) -> %4:T[6]&4", "maximum(self=%0, other=%4) -> %9:T[6]&9"], "near 1000"; "a bound")]
    fn other_sizes(lines: &[&str], run: &[&str], size: &str) {
        let said = alone("f32", lines, run);
        assert!(said.starts_with("different: ") && said.contains("cell [") && said.contains(&format!("in the plan, for random inputs {size}")), "{said}");
    }

    /// `abs(y) - 2 · relu(-y)` is `y`, which no rule here knows.
    const AGAIN: [&str; 5] = ["neg(self=%6) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "mul(self=%4, other=2) -> %5:T[6]&5", "abs(self=%6) -> %7:T[6]&7", "sub(self=%7, other=%5, alpha=1) -> %9:T[6]&9"];

    /// The two best of four experts for each token. The run puts them in the order of their numbers, which is right if it does so with both results.
    #[test_case("sort(self=%4, dim=-1, descending=false) -> [%5:int64[3,2]&5, %6:int64[3,2]&6]", "gather(self=%3, dim=-1, index=%6, sparse_grad=false) -> %7:T[3,2]&7" => "looks equal"; "both")]
    #[test_case("sort(self=%4, dim=-1, descending=false) -> [%5:int64[3,2]&5, %6:int64[3,2]&6]", "clone(self=%3, memory_format=none) -> %7:T[3,2]&7" => "different"; "only the numbers")]
    #[test_case("sort(self=%4, dim=-1, descending=true) -> [%5:int64[3,2]&5, %6:int64[3,2]&6]", "gather(self=%3, dim=-1, index=%6, sparse_grad=false) -> %7:T[3,2]&7" => "looks equal"; "both the other way round")]
    #[test_case("sort(self=%4, dim=-1, descending=true) -> [%8:int64[3,2]&8, %6:int64[3,2]&6]\naten::sort(self=%4, dim=-1, descending=false) -> [%5:int64[3,2]&5, %9:int64[3,2]&9]", "gather(self=%3, dim=-1, index=%6, sparse_grad=false) -> %7:T[3,2]&7" => "different"; "each in another order")]
    fn the_best_ones_in_another_order(sort: &str, scores: &str) -> String {
        let system = r#"  chip:ld1: load x ← ext → x : {t:3, e:4} ELEM ^
  chip:ld2: load w ← ext → w : {e:4} ELEM ^
  chip:e1: topk x[t, e] over=e k=best:2 → v : {t:3, best:2} ELEM ^, id : {t:3, best:2} i32 ^  after(chip:ld1)
  chip:e2: lookup w[e], id[t, best] axis=e → b : {t:3, best:2} ELEM ^  after(chip:e1, chip:ld2)
  chip:e3: mul b[t, best], v[t, best] → m : {t:3, best:2} ELEM ^  after(chip:e2, chip:e1)
  chip:e4: sum m[t, best] over=best → y : {t:3} ELEM ^  after(chip:e3)
  return y
"#;
        let run = [
            "input x %0:T[3,4]&0 at [0,0]", "input w %1:T[4]&1 at [0]", "topk(self=%0, k=2, dim=-1, largest=true, sorted=true) -> [%3:T[3,2]&3, %4:int64[3,2]&4]", &sort.replace("\n", " @ f.py:1\n"), scores,
            "index(self=%1, indices=[%5]) -> %10:T[3,2]&10", "mul(self=%10, other=%7) -> %11:T[3,2]&11", "sum(self=%11, dim=[1], keepdim=false, dtype=none) -> %9:T[3]&9".replace("%9", "%20").as_str(), "result %20 @ f.py:9",
        ].map(String::from);
        word(&said("f32", 1, system, &run.each_ref().map(|l| l.as_str()))).into()
    }

    /// Equal cells are only worth a word if they could have been others.
    #[test_case("f32", &["silu x[t] → y : {t:6}"], "silu(self=%0)" => "looks equal"; "equal cells")]
    #[test_case("f32", &["silu x[t] → y : {t:6}"], "cos(self=%0)" => "different"; "others")]
    #[test_case("f32", &["scale x[t] by=0 → y : {t:6}"], "mul(self=%0, other=0)" => "unclear"; "only zeros")]
    #[test_case("bf16", &["silu x[t] → y : {t:6}"], "silu(self=%0)" => "unclear"; "a type with few digits")]
    #[test_case("f32", &["sqrt x[t] → y : {t:6}"], "sqrt(self=%0)" => "unclear"; "no numbers for some of the inputs")]
    fn equal_cells(elem: &str, lines: &[&str], first: &str) -> String {
        word(&alone(elem, lines, &[&[format!("{first} -> %6:T[6]&6").as_str()][..], &AGAIN].concat())).into()
    }

    #[test_case(&[(2.0, 1e-7), (3.0, 1e-7)], &[(2.0, 0.0), (3.0, 0.0)] => Verdict::Equal; "equal")]
    #[test_case(&[(0.0, 0.0)], &[(0.0, 0.0)] => Verdict::Unknown; "only zeros")]
    #[test_case(&[(2.0, 1e-7), (3.0, 5.0)], &[(2.0, 0.0), (4.0, 0.0)] => Verdict::Hidden; "one that could be anything")]
    #[test_case(&[(-1e9, 0.0), (3.0, 1.0)], &[(-1e9, 0.0), (3.0, 0.0)] => Verdict::Hidden; "beside a large one")]
    #[test_case(&[(-1e9, 0.0), (3.0, 0.0)], &[(-1e9, 0.0), (3.1, 0.0)] => Verdict::Unknown; "another one beside a large one, which rounding does not hide")]
    #[test_case(&[(-1e9, 0.0), (3.0, 1.0), (3.0, 0.0)], &[(-1e9, 0.0), (3.0, 0.0), (3.1, 0.0)] => Verdict::Hidden; "one of each")]
    #[test_case(&[(3.0, 5.0), (f64::NAN, 0.0)], &[(3.0, 0.0), (1.0, 0.0)] => Verdict::Unknown; "no number in the run")]
    #[test_case(&[(3.0, 5.0), (1.0, f64::INFINITY)], &[(3.0, 0.0), (1.0, 0.0)] => Verdict::Unknown; "a cell of which nothing is known")]
    fn no_other_cell(run: &[Cell], want: &[Cell]) -> Verdict {
        alike(run, want, most(run).max(most(want)))
    }

    /// What rounding hides is only said if nothing else keeps the answer open. The help of the first line, and that of the rounding.
    #[test_case("add(self=%0, other=1000000000.0, alpha=1)", "sub(self=%4, other=1000000005.0, alpha=1)" => ["", "compare it again with `f64` in the plan and in the program, or with smaller sizes: rounding hides less there"]; "a sum that is too large, after a line that is not known")]
    #[test_case("mul(self=%0, other=0)", "mul(self=%4, other=0)" => [""; 2]; "only zeros")]
    #[test_case("sqrt(self=%0)", "square(self=%4)" => [""; 2]; "no number for some of the inputs")]
    #[test_case("erfinv(self=%0)", "abs(self=%4)" => [""; 2]; "an operation that is not known")]
    fn what_rounding_hides(first: &str, last: &str) -> [String; 2] {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM ^\n  chip:e1: scale x[t] by=BY → y : {t:6} ELEM ^  after(chip:ld1)\n  return y\n".replace("BY", if first.ends_with("other=0)") { "0" } else { "1" });
        let run = [X, &format!("{first} -> %3:T[6]&3"), "abs(self=%3) -> %4:T[6]&4", &format!("{last} -> %9:T[6]&9"), END];
        let Answer::Unclear(found) = answer("f32", 1, &system, &run) else { panic!("it is unclear") };
        let hidden = found.iter().find(|f| f.text.contains("rounding could hide"));
        assert!(hidden.is_none_or(|f| f.text == "the cells of `y` were computed, and rounding could hide a difference" && f != &found[0]), "{found:?}");
        [found.first(), hidden].map(|f| f.and_then(|f| f.help.clone()).unwrap_or_default())
    }

    /// The product is a line that the plan does not have, and may be right or not. If it is not rounding that keeps the answer open, the help would be no way out.
    #[test_case("add(self=%3, other=1000000000000000.0, alpha=1) -> %4:T[6]&4", "sub(self=%4, other=1000000000000000.0, alpha=1)" => (Some("compare f.py:1 with the plan first: it can be the mistake".into()), true); "before the rounding")]
    #[test_case("cumsum(self=%3, dim=0, dtype=none) -> %4:T[6]&4\nadd(self=%4, other=1000000000000000.0, alpha=1) -> %5:T[6]&5", "sub(self=%5, other=1000000000000000.0, alpha=1)" => (Some("compare f.py:1 with the plan first: it can be the mistake".into()), true); "before a line that is not known and the rounding")]
    #[test_case("neg(self=%3) -> %4:T[6]&4", "sqrt(self=%4)" => (None, false); "before the root of negative numbers")]
    fn a_line_to_look_at(second: &str, last: &str) -> (Option<String>, bool) {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM ^\n  chip:e1: scale x[t] by=2 → y : {t:6} ELEM ^  after(chip:ld1)\n  return y\n";
        let last = format!("{last} -> %9:T[6]&9");
        let run: Vec<&str> = [X, "mul(self=%0, other=%0) -> %3:T[6]&3"].into_iter().chain(second.lines()).chain([&last[..], END]).collect();
        let said = answer("f32", 1, system, &run);
        let Answer::Unclear(found) = said else { panic!("{said:?}") };
        assert!(found[0].text.starts_with("`mul` of `x` and `x`"), "{found:?}");
        (found[0].help.clone(), found.iter().any(|f| f.text.contains("rounding could hide")))
    }

    /// What these numbers miss, and why equal cells are no proof.
    #[test_case("0.000000000001" => "looks equal"; "an eps that is too small to see")]
    #[test_case("0.000000001" => "different"; "a larger one")]
    fn an_eps_that_is_left_out(eps: &str) -> String {
        let lines = ["mul x[t], x[t] → a : {t:6}", &format!("offset a[t] by={eps} → b : {{t:6}}"), "sqrt b[t] → y : {t:6}"];
        word(&alone("f32", &lines, &["abs(self=%0) -> %9:T[6]&9"])).into()
    }

    /// Equal cells do not help if something else is not known.
    #[test_case(&[END] => "looks equal"; "the result")]
    #[test_case(&["view(self=%9, size=[2, 3]) -> %8:T[2,3]&9", "result %8 @ f.py:9"] => "unclear"; "the result in another shape")]
    #[test_case(&[END, "result %0 @ f.py:9"] => "different"; "another result that has other cells")]
    #[test_case(&[END, "result %20:T[6]&20 @ f.py:9"] => "unclear"; "another result that the recording does not explain")]
    #[test_case(&[END, KILLED] => "unclear"; "how the run ended")]
    #[test_case(&[] => "unclear"; "no result")]
    fn what_else_is_not_known(end: &[&str]) -> String {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM ^\n  chip:e1: silu x[t] → y : {t:6} ELEM ^  after(chip:ld1)\n  return y\n";
        word(&said("f32", 1, system, &[&[X, "silu(self=%0) -> %6:T[6]&6"][..], &AGAIN, end].concat())).into()
    }

    /// The cell with its place, and what both have there.
    #[test]
    fn what_is_said() {
        let said = alone("f32", &["maximum x[t], x[t] → y : {t:6}"], &["abs(self=%0) -> %3:T[6]&3", "neg(self=%3) -> %9:T[6]&9"]);
        assert!(said.starts_with("different: ") && said.contains("cell [") && said.contains("] of `y` is -") && said.contains(" in the plan, for random inputs"), "{said}");
    }

    const ABS: &str = "abs(self=%0) -> %9:T[6]&9";

    /// With other inputs the program would have read another number, and maybe done something else.
    #[test_case(&[ABS] => "different"; "nothing read")]
    #[test_case(&["_local_scalar_dense(self=%0) -> 1.5", ABS] => "unclear"; "a number that comes from the input")]
    #[test_case(&["ones(size=[], dtype=none) -> %7:T[]&7", "_local_scalar_dense(self=%7) -> 1.0", ABS] => "different"; "one that does not")]
    fn numbers_that_are_read(run: &[&str]) -> String {
        word(&alone("f32", &["maximum x[t], x[t] → y : {t:6}"], run)).into()
    }

    /// An input that the run does not have can be a number in its text.
    #[test_case(&[X, "input w %1:T[6]&1 at [0]", ABS, END] => "different"; "both inputs")]
    #[test_case(&[X, ABS, END] => "unclear"; "only one")]
    fn inputs(run: &[&str]) -> String {
        word(&said("f32", 1, r#"  chip:ld1: load x ← ext → x : {t:6} ELEM ^
  chip:ld2: load w ← ext → w : {t:6} ELEM ^
  chip:e1: maximum x[t], w[t] → y : {t:6} ELEM ^  after(chip:ld1, chip:ld2)
  return y
"#, run)).into()
    }

    /// A product of n × n × n steps.
    #[test_case(8 => "different"; "small")]
    #[test_case(300 => "unclear"; "more than what is computed")]
    fn the_limit(n: usize) -> String {
        let system = format!(r#"  chip:ld1: load x ← ext → x : {{a:{n}, b:{n}}} ELEM ^
  chip:ld2: load w ← ext → w : {{b:{n}, c:{n}}} ELEM ^
  chip:e1: matmul x[a, b], w[b, c] contract=b → y : {{a:{n}, c:{n}}} ELEM ^  after(chip:ld1, chip:ld2)
  return y
"#);
        let run = ["input x %0:T[N,N]&0 at [0,0]", "input w %1:T[N,N]&1 at [0,0]", "abs(self=%0) -> %3:T[N,N]&3", "mm(self=%3, mat2=%1) -> %9:T[N,N]&9", END].map(|l| l.replace('N', &n.to_string()));
        word(&said("f32", 1, &system, &run.each_ref().map(|l| l.as_str()))).into()
    }

    /// The run has only operations that the system does not have. That says nothing if no cell can be computed.
    #[test_case(8 => "different"; "other cells")]
    #[test_case(300 => "unclear"; "more than what is computed")]
    fn another_product(n: usize) -> String {
        let system = format!(r#"  chip:ld1: load x ← ext → x : {{a:{n}, b:{n}}} ELEM ^
  chip:ld2: load w ← ext → w : {{b:{n}, c:{n}}} ELEM ^
  chip:e1: matmul x[a, b], w[b, c] contract=b → y : {{a:{n}, c:{n}}} ELEM ^  after(chip:ld1, chip:ld2)
  return y
"#);
        let run = ["input x %0:T[N,N]&0 at [0,0]", "input w %1:T[N,N]&1 at [0,0]", "mm(self=%1, mat2=%0) -> %9:T[N,N]&9", END].map(|l| l.replace('N', &n.to_string()));
        word(&said("f32", 1, &system, &run.each_ref().map(|l| l.as_str()))).into()
    }

    /// `x @ w` over two cells as a sum of two products. The system has none of these operations.
    #[test_case("%3", "%4" => "looks equal"; "the same")]
    #[test_case("%4", "%3" => "different"; "each with the weight of the other")]
    fn a_product_by_hand(first: &str, second: &str) -> String {
        let system = r#"  chip:ld1: load x ← ext → x : {a:3, b:2} ELEM ^
  chip:ld2: load w ← ext → w : {b:2} ELEM ^
  chip:e1: matmul x[a, b], w[b] contract=b → y : {a:3} ELEM ^  after(chip:ld1, chip:ld2)
  return y
"#;
        let run = [
            "input x %0:T[3,2]&0 at [0,0]", "input w %1:T[2]&1 at [0]", "select(self=%0, dim=1, index=0) -> %3:T[3]&0", "select(self=%0, dim=1, index=1) -> %4:T[3]&0",
            "select(self=%1, dim=0, index=0) -> %5:T[]&1", "select(self=%1, dim=0, index=1) -> %6:T[]&1", &format!("mul(self={first}, other=%5) -> %7:T[3]&7"),
            &format!("mul(self={second}, other=%6) -> %8:T[3]&8"), "add(self=%7, other=%8, alpha=1) -> %9:T[3]&9", END,
        ];
        word(&said("f32", 1, system, &run)).into()
    }

    /// With inputs of one size, `x² + 16` is larger than w · 0.5 in every cell.
    #[test]
    fn inputs_of_other_sizes() {
        let system = r#"  chip:ld1: load x ← ext → x : {t:6} ELEM ^
  chip:ld2: load w ← ext → w : {t:6} ELEM ^
  chip:e1: mul x[t], x[t] → a : {t:6} ELEM ^  after(chip:ld1)
  chip:e2: offset a[t] by=16 → b : {t:6} ELEM ^  after(chip:e1)
  chip:e3: maximum b[t], w[t] → y : {t:6} ELEM ^  after(chip:e2, chip:ld2)
  return y
"#;
        let said = said("f32", 1, system, &[X, "input w %1:T[6]&1 at [0]", "mul(self=%0, other=%0) -> %3:T[6]&3", "add(self=%3, other=16, alpha=1) -> %4:T[6]&4", "abs(self=%4) -> %9:T[6]&9", END]);
        assert!(said.starts_with("different: ") && said.contains("cell [") && said.contains("some are large and others small"), "{said}");
    }

    /// A write through a view changes the first tensor too.
    #[test_case("%9:T[6]&9", "%9" => "different"; "the tensor itself")]
    #[test_case("%8:T[6]&9", "%8" => "different"; "another one on the same memory")]
    fn written(t: &str, name: &str) -> String {
        let write = format!("abs_(self=!{name}) -> {name}");
        let first = "abs(self=%0) -> %9:T[6]&9";
        let view = format!("view(self=%9, size=[6]) -> {t}");
        let run: Vec<&str> = if name == "%9" { vec![first, &write] } else { vec![first, &view, &write] };
        word(&alone("f32", &["maximum x[t], x[t] → y : {t:6}"], &run)).into()
    }

    /// The run has x in %3, and writes to a part of it. The system has the first two cells twice as large.
    #[test_case(&["slice(self=%3, dim=0, start=0, end=2, step=1) -> %4:T[2]&3", "mul_(self=!%4, other=2) -> %4"] => "looks equal"; "a slice")]
    #[test_case(&["slice(self=%3, dim=0, start=4, end=6, step=1) -> %4:T[2]&3", "mul_(self=!%4, other=2) -> %4"] => "different"; "another slice")]
    #[test_case(&["view(self=%3, size=[3, 2]) -> %4:T[3,2]&3", "t(self=%4) -> %5:T[2,3]&3", "select(self=%5, dim=1, index=0) -> %6:T[2]&3", "add_(self=!%6, other=%6, alpha=1) -> %6"] => "looks equal"; "a row of a view")]
    #[test_case(&["view(self=%3, size=[3, 2]) -> %4:T[3,2]&3", "slice(self=%3, dim=0, start=0, end=2, step=1) -> %5:T[2]&3", "mul_(self=!%5, other=6) -> %5", "select(self=%4, dim=0, index=0) -> %6:T[2]&3", "div_(self=!%6, other=3) -> %6"] => "looks equal"; "through one view and then another")]
    #[test_case(&["slice(self=%3, dim=0, start=0, end=2, step=1) -> %4:T[2]&3", "mul(self=%4, other=2) -> %5:T[2]&5", "zero_(self=!%3) -> %3", "add_(self=!%3, other=%0, alpha=1) -> %3", "copy_(self=!%4, src=%5, non_blocking=false) -> %4"] => "looks equal"; "a view that is older than what is written to all")]
    #[test_case(&["slice(self=%3, dim=0, start=0, end=2, step=1) -> %4:T[2]&3", "fill_(self=!%4, value=0.5) -> %4"] => "different"; "a number")]
    #[test_case(&["unfold(self=%3, dimension=0, size=2, step=5) -> %4:T[1,2]&3", "mul_(self=!%4, other=2) -> %4"] => "unclear"; "cells that are not known")]
    fn a_part_that_is_written(run: &[&str]) -> String {
        let system = r#"  chip:ld1: load x ← ext → x : {t:6} ELEM ^
  chip:p1: position axis=t → p : {t:6} i32 ^
  chip:e1: clamp_max p[t] by=2 → q : {t:6} i32 ^  after(chip:p1)
  chip:e2: scale q[t] by=-1 → m : {t:6} i32 ^  after(chip:e1)
  chip:e3: offset m[t] by=2 → k : {t:6} i32 ^  after(chip:e2)
  chip:e4: clamp_max k[t] by=1 → o : {t:6} i32 ^  after(chip:e3)
  chip:e5: offset o[t] by=1 → f : {t:6} i32 ^  after(chip:e4)
  chip:e6: convert f[t] → g : {t:6} ELEM ^  after(chip:e5)
  chip:e7: mul x[t], g[t] → y : {t:6} ELEM ^  after(chip:ld1, chip:e6)
  return y
"#;
        word(&said("f32", 1, system, &[&[X, "clone(self=%0, memory_format=none) -> %3:T[6]&3"][..], run, &["clone(self=%3, memory_format=none) -> %9:T[6]&9", END]].concat())).into()
    }

    /// The program of the system: a sum over the ranks, and what follows.
    const SUM: &str = r#"  chip:ld1: load x ← ext → x : {t:6/chip} ELEM
  chip:e1: sum x[t/chip] over=t → s.p : {} ELEM +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {} ELEM ^  after(chip:e1)
  chip:e2: silu s[] → y : {} ELEM ^  after(nvswitch:ar1)
  return y
"#;

    const PIECE: &str = "input x %0:T[3]&0 at [START]";

    #[test_case(&["sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:T[]&3", "silu(self=%3) -> %9:T[]&9"], "sum" => "different"; "silu before the sum")]
    #[test_case(&["sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:T[]&3", "abs(self=%3) -> %9:T[]&9"], "max" => "different"; "the largest one")]
    #[test_case(&["sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:T[]&3", "abs(self=%3) -> %9:T[]&9"], "product" => "unclear"; "a way to put them together that is not known")]
    fn before_the_ranks_meet(run: &[&str], how: &str) -> String {
        let begin = format!("begin 0 c10d::allreduce_(tensors=[%9]) group 0 [0,1] reduce {how} @ f.py:2");
        word(&said("f32", 2, SUM, &[&[PIECE], run, &[&begin, "waited 0", END]].concat())).into()
    }

    /// After the ranks met, a wrong part can still become right, so only the result says something.
    #[test_case("0.5", "mul(self=%5, other=2) -> %9:T[]&9" => "looks equal"; "half, and twice at the end")]
    #[test_case("0.5", "mul(self=%5, other=3) -> %9:T[]&9" => "different"; "half, and three times at the end")]
    fn after_the_ranks_met(by: &str, last: &str) -> String {
        let part = format!("mul(self=%3, other={by}) -> %4:T[]&4");
        let run = ["sum(self=%0, dim=[0], keepdim=false, dtype=none) -> %3:T[]&3", &part, "abs(self=%4) -> %6:T[]&6", "neg(self=%6) -> %7:T[]&7", "minimum(self=%4, other=%7) -> %8:T[]&8",
            "maximum(self=%4, other=%8) -> %5:T[]&5"];
        let end = ["begin 0 c10d::allreduce_(tensors=[%5]) group 0 [0,1] reduce sum @ f.py:2", "waited 0", last, END];
        let system = SUM.replace("  chip:e2: silu s[] → y : {} ELEM ^  after(nvswitch:ar1)\n  return y\n", "  chip:e2: maximum s[], s[] → y : {} ELEM ^  after(nvswitch:ar1)\n  return y\n");
        word(&said("f32", 2, &system, &[&[PIECE][..], &run, &end].concat())).into()
    }
}
