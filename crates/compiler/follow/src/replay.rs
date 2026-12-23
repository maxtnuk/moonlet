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

use crate::arith::{best, highest, both, differ, largest, lines, most, product, softmax, summed, taken, Budget};
use crate::compute::{elem, is_whole, Computer, Lost, Step};
use crate::filled::{needed, Filled, Size};
use crate::ir::{Moves, Program};
use crate::log::{Arg, Call, Tensor};
use crate::made::{rounded, rounding, Cell, Cells};
use crate::piece::Piece;
use crate::views::View;
use std::collections::HashMap;
use std::rc::Rc;

/// So many products and cells are computed for an answer. The layers of a real model are far more, and stay `unclear`.
const STEPS: usize = 1 << 24;

/// A tensor of a rank, at one time.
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
    /// The cells of it along each dimension that are no padding. A run can have only these.
    pub(crate) kept: Vec<usize>,
}

impl Node {
    /// What a collective gives a rank. `None` if it is not known what one of them sent, or how they are put together.
    pub(crate) fn met(moves: Moves, how: Option<&str>, parts: &[Option<usize>], out: &Tensor) -> Option<Node> {
        let (parts, out) = (parts.iter().copied().collect::<Option<Vec<_>>>()?, out.clone());
        Some(match moves {
            Moves::Reduce => Node::Reduced { how: how?.to_string(), parts, out },
            Moves::Gather | Moves::Send => Node::Gathered { parts, out },
        })
    }

    fn reads(&self) -> Vec<usize> {
        match self {
            Node::Known(_) => vec![],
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

/// Whether an input is compared with something. It can be a mask, which has only a few numbers, and `x ⊙ m` is `where(m > 0, x, 0)` only for these.
fn compares(program: &Program, nodes: &[Node], node: &Node) -> bool {
    let Node::Op { call, outs, reads, .. } = node else { return false };
    let input = |k: &usize| matches!(&nodes[*k], Node::Known(p) if program.whole.all()[p.of].op == "input" && !is_whole(&program.whole.all()[p.of].elem));
    let op = call.op.rsplit("::").next().unwrap_or_default();
    outs[0].dtype == "bool" && !matches!(op, "bitwise_not" | "logical_not") && reads.values().any(input)
}

/// What an input without axes can be if the program also has it in its text, once for each number there. `None` if these are too many, or if it does
/// not read the input at all.
fn texts(program: &Program, nodes: &[Node], from: usize) -> Option<Vec<f64>> {
    if !program.has_numbers {
        return Some(vec![]);
    }
    let all = needed(from, |k| nodes[k].reads());
    let alone: Vec<usize> = program.loads.values().flatten().filter(|(_, ty)| ty.axes.is_empty()).map(|l| l.0).collect();
    if !alone.iter().all(|id| all.iter().any(|k| matches!(&nodes[*k], Node::Known(p) if needed(p.of, |e| program.whole.all()[e].reads.clone()).contains(id)))) {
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

/// What the cells of a result say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Which cell, and what both have there.
    Different(String),
    /// With all inputs.
    Equal,
    Unknown,
}

/// Cells are only called equal if rounding cannot hide more than this, next to the largest one.
const HIDDEN: f64 = 1e-3;

/// So many times numbers of each size are tried, as long as the steps last. A few cells can be negative by chance, and then not show a bound.
const ROUNDS: usize = 8;

/// The cells of each result, next to those of the system.
pub(crate) fn compared(program: &Program, nodes: &[Node], open: &[Open]) -> Vec<Verdict> {
    let budget = Budget::new(STEPS);
    let replay = |set, number| Replay { program, nodes, budget: &budget, filled: Filled::new(program, set, number, &budget), cells: HashMap::new() };
    let sets = || (0..ROUNDS).flat_map(|round| Size::ALL.map(|size| (size, round)));
    let masks: Vec<bool> = open.iter().map(|o| needed(o.node, |n| nodes[n].reads()).iter().any(|n| compares(program, nodes, &nodes[*n]))).collect();
    let mut other: Vec<Option<String>> = vec![None; open.len()];
    // with which sizes the cells are equal
    let mut equal: Vec<Vec<Size>> = vec![vec![]; open.len()];
    for (size, round) in sets() {
        let mut all = replay((size, round), None);
        for (k, o) in open.iter().enumerate().filter(|(k, _)| !masks[*k]) {
            if other[k].is_none() {
                match all.verdict(o) {
                    Verdict::Different(text) => other[k] = Some(format!("{text}, for {}", size.text())),
                    Verdict::Equal => equal[k].push(size),
                    Verdict::Unknown => {}
                }
            }
        }
    }
    open.iter().zip(other).zip(equal).map(|((o, other), equal)| {
        let Some(text) = other else {
            return if Size::ALL.iter().all(|size| !size.needed() || equal.contains(size)) { Verdict::Equal } else { Verdict::Unknown };
        };
        let differs = |n: f64| sets().any(|set| matches!(replay(set, Some(n)).verdict(o), Verdict::Different(_)));
        if texts(program, nodes, o.node).is_some_and(|all| all.into_iter().all(differs)) { Verdict::Different(text) } else { Verdict::Unknown }
    }).collect()
}

struct Replay<'a> {
    program: &'a Program,
    nodes: &'a [Node],
    budget: &'a Budget,
    filled: Filled<'a>,
    cells: HashMap<usize, Option<Cells>>,
}

impl Replay<'_> {
    fn verdict(&mut self, o: &Open) -> Verdict {
        let (Some(run), Some(want)) = (self.of(o.node), self.filled.piece(&o.want)) else { return Verdict::Unknown };
        // dimensions of one cell say nothing
        let long = |c: &Cells| c.shape.iter().copied().filter(|n| *n > 1).collect::<Vec<_>>();
        let short = || Cells::new(&o.kept, |i| want.at(&i));
        let Some(want) = [Some(want.clone()), short()].into_iter().flatten().find(|w| long(&run) == long(w)) else { return Verdict::Unknown };
        if o.kept.contains(&0) && run.cells.iter().all(|c| *c == (0.0, 0.0)) {
            // this rank has nothing but padding
            return Verdict::Equal;
        }
        let top = most(&run.cells).max(most(&want.cells));
        let far = |k: &usize| (run.cells[*k].0 - want.cells[*k].0).abs();
        let Some(k) = (0..run.cells.len()).filter(|k| differ(run.cells[*k], want.cells[*k], top)).max_by(|a, b| far(a).total_cmp(&far(b))) else {
            // if all cells are 0, or could be anything, that they are equal says nothing
            let close = run.cells.iter().zip(&*want.cells).all(|(a, b)| 4.0 * (a.1 + b.1) <= HIDDEN * top);
            return if close && top > 0.0 { Verdict::Equal } else { Verdict::Unknown };
        };
        let (mut rest, mut at) = (k, vec![]);
        for n in run.shape.iter().rev() {
            at.insert(0, rest % n);
            rest /= n;
        }
        let shown = |n: f64| if n.is_finite() { format!("{:.4}", n).trim_end_matches('0').trim_end_matches('.').to_string() } else { n.to_string() };
        let (a, b) = (run.cells[k].0, want.cells[k].0);
        // small ones would look the same
        let (a, b) = if shown(a) == shown(b) || a.abs().max(b.abs()) < 0.01 { (format!("{a:.4e}"), format!("{b:.4e}")) } else { (shown(a), shown(b)) };
        Verdict::Different(format!("cell {at:?} of {} is {a}, and {b} in the system", o.name))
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
            Node::Op { rank, call, outs, which, reads } => self.op(*rank, call, outs, *which, &|t| read(reads.get(&t.id)?)),
            Node::Reduced { how, parts, out } => {
                let (digit, all) = (rounding(elem(&out.dtype))?, parts.iter().map(read).collect::<Option<Vec<_>>>()?);
                let op = match how.as_str() {
                    "sum" | "avg" => "add",
                    "max" => "maximum",
                    "min" => "minimum",
                    _ => return None,
                };
                let (first, rest) = all.split_first()?;
                let sum = rest.iter().try_fold(first.clone(), |x, y| both(op, digit, &first.shape, &x, y, self.budget))?;
                let n = Cells::of(vec![], vec![(all.len() as f64, 0.0)]);
                (if how == "avg" { both("div", digit, &first.shape, &sum, &n, self.budget)? } else { sum }).reshaped(&out.shape)
            }
            Node::Gathered { parts, out } => {
                let all = parts.iter().map(read).collect::<Option<Vec<_>>>()?;
                let cells: Vec<Cell> = all.iter().flat_map(|c| c.cells.iter().copied()).collect();
                self.budget.take(cells.len())?;
                Cells::of(vec![cells.len()], cells).reshaped(&out.shape)
            }
            Node::Written { rank, into, views, value, out } => {
                let (into, value) = (read(into)?, read(value)?);
                // the views of the numbers of the cells say which cells they are
                let mut at = Cells::of(out.shape.clone(), (0..into.cells.len()).map(|k| (k as f64, 0.0)).collect());
                for v in views {
                    let of = v.of()?.id;
                    at = self.op(*rank, &v.call, &v.outs, v.which, &|t| (t.id == of).then(|| at.clone()))?;
                }
                self.budget.take(into.cells.len())?;
                let mut cells = into.cells.to_vec();
                at.cells.iter().zip(&*value.cells).for_each(|(k, c)| cells[k.0 as usize] = *c);
                (into.shape == out.shape && at.shape == value.shape).then(|| Cells::of(into.shape, cells))
            }
        }
    }

    /// One result of an operation. `read` has the cells of its operands.
    fn op(&self, rank: usize, call: &Call, outs: &[Rc<Tensor>], which: usize, read: &dyn Fn(&Tensor) -> Option<Cells>) -> Option<Cells> {
        let out = &outs[which];
        self.budget.take(out.shape.iter().product())?;
        let step = |t: &Tensor| Some(Step::Made(read(t)?));
        let get = |_: &Tensor| Err(Lost { why: String::new(), place: String::new(), sure: false, told: false, way: false, back: None });
        let computer = Computer { program: self.program, call, rank, get: &get, step: &step, weighs: false };
        let made = computed(&computer, outs, which, self.budget).or_else(|| computer.made(out)).or_else(|| {
            let Some(Step::Constant(n)) = computer.constant(out) else { return None };
            Cells::new(&out.shape, |_| (n, rounded(n, rounding(elem(&out.dtype)).unwrap_or(0.0))))
        })?;
        (made.shape == out.shape && made.is_known(is_whole(elem(&out.dtype)))).then_some(made)
    }
}

/// What `made.rs` does not know, because it is not done with numbers that have no input in them.
fn computed(c: &Computer, outs: &[Rc<Tensor>], which: usize, budget: &Budget) -> Option<Cells> {
    let (out, op) = (&outs[which], c.op().trim_end_matches('_'));
    let (shape, digit) = (&out.shape[..], rounding(elem(&out.dtype))?);
    let arg = |a: &str| c.call.arg(a);
    let read = |a: &str| c.cells(arg(a).tensor()?);
    let operand = |a: &str| if let Arg::Number(n) = arg(a) { Some(Cells::text(*n, digit)) } else { read(a) };
    let one = |n: f64| Cells::text(n, digit);
    let place = |d: &Arg, x: &Cells| Some(d.whole()?.rem_euclid(x.shape.len().max(1) as i64) as usize);
    let dim = |x: &Cells| place(arg("dim"), x);
    // several, or all of them if there is none
    let dims = |x: &Cells| match arg("dim") {
        Arg::List(all) if !all.is_empty() => all.iter().map(|d| place(d, x)).collect::<Option<Vec<_>>>(),
        Arg::List(_) | Arg::None => Some((0..x.shape.len()).collect()),
        d => Some(vec![place(d, x)?]),
    };
    let over = |x: Cells, f: &dyn Fn(&[Cell]) -> Option<Cell>| {
        let all = dims(&x)?;
        all.into_iter().try_fold(x, |x, d| lines(&x, d, budget, |l| Some(vec![f(l)?])))?.reshaped(shape)
    };
    let mm = |x: &str, y: &str, [a, b, o]: [&[usize]; 3]| product((&read(x)?, a), (&read(y)?, b), o, digit, budget);
    match op {
        "mm" => mm("self", "mat2", [&[0, 2], &[2, 1], &[0, 1]]),
        "bmm" => mm("self", "mat2", [&[3, 0, 2], &[3, 2, 1], &[3, 0, 1]]),
        "mv" => mm("self", "vec", [&[0, 2], &[2], &[0]]),
        "dot" => mm("self", "tensor", [&[2], &[2], &[]]),
        "addmm" if [arg("alpha"), arg("beta")] == [&Arg::Number(1.0); 2] => both("add", digit, shape, &read("self")?, &mm("mat1", "mat2", [&[0, 2], &[2, 1], &[0, 1]])?, budget),
        "add" | "sub" if let Arg::Number(n) = arg("alpha") && *n != 1.0 => {
            let y = operand("other")?;
            both(op, digit, shape, &read("self")?, &both("mul", digit, &y.shape, &y, &one(*n), budget)?, budget)
        }
        "flip" => {
            let x = read("self")?;
            let Arg::List(all) = arg("dims") else { return None };
            all.iter().map(|d| place(d, &x)).collect::<Option<Vec<_>>>()?.into_iter().try_fold(x, |x, d| lines(&x, d, budget, |l| Some(l.iter().rev().copied().collect())))
        }
        "softmax" | "_softmax" | "_safe_softmax" => {
            let x = read("self")?;
            lines(&x, dim(&x)?, budget, |l| Some(softmax(l, digit)))
        }
        "sum" => over(read("self")?, &|l| Some(summed(l, digit))),
        "mean" => over(read("self")?, &|l| crate::arith::cell("div", digit, summed(l, digit), (l.len() as f64, 0.0))),
        "amax" => over(read("self")?, &largest),
        "amin" => over(both("mul", 0.0, &read("self")?.shape, &read("self")?, &one(-1.0), budget)?, &largest).and_then(|x| both("mul", 0.0, shape, &x, &one(-1.0), budget)),
        "max" if outs.len() == 1 && *arg("other") == Arg::None => over(read("self")?, &largest),
        "max" if outs.len() == 2 => {
            let x = read("self")?;
            if which == 0 { over(x, &largest) } else { lines(&x, dim(&x)?, budget, |l| best(l, 1))?.reshaped(shape) }
        }
        "argmax" | "argmin" => {
            let mut x = read("self")?;
            if op == "argmin" {
                x = both("mul", 0.0, &x.shape, &x, &one(-1.0), budget)?;
            }
            // without a dimension the cells are counted in one line
            let (x, d) = if *arg("dim") == Arg::None { (x.reshaped(&[x.cells.len()])?, 0) } else { let d = dim(&x)?; (x, d) };
            lines(&x, d, budget, |l| best(l, 1))?.reshaped(shape)
        }
        "linalg_vector_norm" | "norm" => {
            let (x, order) = (read("self")?, arg(if op == "norm" { "p" } else { "ord" }));
            match order {
                Arg::Number(2.0) => {
                    let sum = over(both("mul", digit, &x.shape, &x, &x, budget)?, &|l| Some(summed(l, digit)))?;
                    both("sqrt", digit, shape, &sum, &one(0.0), budget)
                }
                Arg::Number(1.0) => over(both("abs", digit, &x.shape, &x, &one(0.0), budget)?, &|l| Some(summed(l, digit))),
                Arg::Number(f64::INFINITY) => over(both("abs", digit, &x.shape, &x, &one(0.0), budget)?, &largest),
                _ => None,
            }
        }
        // the gradient of an entry: 0 for all others
        "select_backward" => {
            let (x, d) = (read("grad_output")?, arg("dim").whole()?.rem_euclid(shape.len().max(1) as i64) as usize);
            let at = arg("index").whole()?.rem_euclid(*shape.get(d)? as i64) as usize;
            budget.take(shape.iter().product())?;
            Cells::new(shape, |mut i| if i.remove(d) == at { x.at(&i) } else { (0.0, 0.0) })
        }
        "topk" if [arg("largest"), arg("sorted")] == [&Arg::Bool(true); 2] => {
            let (x, k) = (read("self")?, arg("k").whole()? as usize);
            lines(&x, dim(&x)?, budget, |l| if which == 0 { highest(l, k) } else { best(l, k) })
        }
        "silu" | "sqrt" | "abs" | "log" => both(op, digit, shape, &read("self")?, &one(0.0), budget),
        "rsqrt" => both("div", digit, shape, &one(1.0), &both("sqrt", digit, shape, &read("self")?, &one(0.0), budget)?, budget),
        "square" => both("mul", digit, shape, &read("self")?, &read("self")?, budget),
        "maximum" | "minimum" => both(op, digit, shape, &read("self")?, &read("other")?, budget),
        "relu" => both("maximum", digit, shape, &read("self")?, &one(0.0), budget),
        "clamp" | "clamp_min" | "clamp_max" => {
            let mut x = read("self")?;
            for (a, op) in [("min", "maximum"), ("max", "minimum")] {
                if *arg(a) != Arg::None {
                    x = both(op, digit, shape, &x, &operand(a)?, budget)?;
                }
            }
            Some(x)
        }
        "lt" | "le" | "gt" | "ge" => {
            let (x, y) = (read("self")?, operand("other")?);
            let top = most(&x.cells).max(most(&y.cells));
            Cells::new(shape, |i| {
                let (a, b) = (x.at(&i), y.at(&i));
                // two numbers that are close can be the same in the run, or the other one larger
                let open = a.1 + b.1 > 0.0 && !differ(a, b, top);
                let holds = match op {
                    "lt" => a.0 < b.0,
                    "le" => a.0 <= b.0,
                    "gt" => a.0 > b.0,
                    _ => a.0 >= b.0,
                };
                (if open { f64::NAN } else { f64::from(holds) }, 0.0)
            })
        }
        "bitwise_or" | "logical_or" if out.dtype == "bool" => both("maximum", 0.0, shape, &read("self")?, &read("other")?, budget),
        "bitwise_and" | "logical_and" if out.dtype == "bool" => both("mul", 0.0, shape, &read("self")?, &read("other")?, budget),
        "copy" if arg("self").tensor()?.dtype == arg("src").tensor()?.dtype => {
            let x = read("src")?;
            Cells::new(shape, |i| x.at(&i))
        }
        "constant_pad_nd" => {
            let (x, Arg::List(pads), Arg::Number(value)) = (read("self")?, arg("pad"), arg("value")) else { return None };
            // before and after, the last dimension first
            let mut before = vec![0; shape.len()];
            for (d, k) in pads.iter().step_by(2).enumerate() {
                before[shape.len().checked_sub(d + 1)?] = k.whole()?;
            }
            let there = |i: &[usize]| i.iter().zip(&before).zip(&x.shape).map(|((i, b), n)| usize::try_from(*i as i64 - b).ok().filter(|k| k < n)).collect::<Option<Vec<_>>>();
            Cells::new(shape, |i| there(&i).map_or((*value, rounded(*value, digit)), |i| x.at(&i)))
        }
        "embedding" => taken(&read("weight")?, 0, &read("indices")?, budget),
        "index_select" => taken(&read("self")?, dim(&read("self")?)?, &read("index")?, budget),
        "index" => {
            let Arg::List(all) = arg("indices") else { return None };
            let given: Vec<usize> = (0..all.len()).filter(|k| all[*k] != Arg::None).collect();
            let [k] = given[..] else { return None };
            // a mask says which cells, and not where they are
            let at = all[k].tensor().filter(|t| is_whole(elem(&t.dtype)))?;
            taken(&read("self")?, k, &c.cells(at)?, budget)
        }
        "split" | "split_with_sizes" | "unbind" | "narrow" => {
            let x = read("self")?;
            let d = dim(&x)?;
            let long = |t: &Tensor| if op == "unbind" { 1 } else { t.shape[d] };
            let start = if op == "narrow" { arg("start").whole()?.rem_euclid(x.shape[d] as i64) as usize } else { outs[..which].iter().map(|t| long(t)).sum() };
            let end = start + long(out);
            lines(&x, d, budget, |l| Some(l.get(start..end)?.to_vec()))?.reshaped(shape)
        }
        _ if op.starts_with("_scaled_dot_product_") && !op.ends_with("backward") && which == 0 => attention(c, digit, budget),
        _ => None,
    }
}

/// `softmax(q @ k.T · scale) @ v`.
fn attention(c: &Computer, digit: f64, budget: &Budget) -> Option<Cells> {
    let read = |a: &str| c.cells(c.call.arg(a).tensor()?);
    let (q, k, v) = (read("query")?, read("key")?, read("value")?);
    let n = q.shape.len();
    if n < 2 || k.shape.len() != n || v.shape.len() != n || !matches!(c.call.arg("dropout_p"), Arg::None | Arg::Number(0.0)) {
        return None;
    }
    let scale = match c.call.arg("scale") {
        Arg::Number(s) => *s,
        Arg::None => (*q.shape.last()? as f64).powf(-0.5),
        _ => return None,
    };
    // of the last two dimensions: n, n + 1 are the tokens of the query and of the key, and n + 2 what is summed over
    let labels = |a: usize, b: usize| (0..n - 2).chain([a, b]).collect::<Vec<_>>();
    let scores = product((&q, &labels(n, n + 2)), (&k, &labels(n + 1, n + 2)), &labels(n, n + 1), digit, budget)?;
    let shape = scores.shape.clone();
    let mut scores = both("mul", digit, &shape, &scores, &Cells::text(scale, digit), budget)?;
    let hidden = match (c.call.arg("attn_mask"), c.call.arg("is_causal")) {
        (Arg::None, Arg::Bool(true)) => Some(c.causal(&shape)?),
        (Arg::None, _) => None,
        (Arg::Tensor { tensor, .. }, _) if tensor.dtype == "bool" => Some(c.attention_mask("attn_mask")?),
        _ => {
            scores = both("add", digit, &shape, &scores, &read("attn_mask")?, budget)?;
            None
        }
    };
    if let Some(h) = hidden {
        scores = Cells::new(&shape, |i| if h.at(&i).0 != 0.0 { (f64::NEG_INFINITY, 0.0) } else { scores.at(&i) })?;
    }
    let p = lines(&scores, n - 1, budget, |l| Some(softmax(l, digit)))?;
    product((&p, &labels(n, n + 1)), (&v, &labels(n + 1, n + 2)), &labels(n, n + 2), digit, budget)
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer, Finding};
    use test_case::test_case;

    /// Both ranks run the same lines. START is the first cell of the piece, and T the type.
    fn said(elem: &str, chips: usize, system: &str, run: &[&str]) -> String {
        let system = format!("topology\n  level chip device\n  level node = chip × {chips}  nvswitch bw=900\n\nprogram\n{system}").replace("ELEM", elem);
        let float = match elem {
            "f64" => "float64",
            "bf16" => "bfloat16",
            "f16" => "float16",
            _ => "float32",
        };
        let end = if run.contains(&KILLED) { "" } else { "finished\n" };
        let lines: String = run.iter().filter(|l| **l != KILLED).map(|l| if ["input", "begin", "waited", "result", "aten", "read"].iter().any(|w| l.starts_with(w)) { format!("{l}\n") } else { format!("aten::{l} @ f.py:1\n") }).collect();
        let log = |r: usize| (format!("rank{r}.log"), format!("moonlet log 1\ntorch 2.16.0\nrank {r} of {chips}\n{lines}{end}").replace("START", &(3 * r).to_string()).replace(":T[", &format!(":{float}[")));
        let all = |found: Vec<Finding>| found.iter().map(|f| f.text.as_str()).collect::<Vec<_>>().join("; ");
        match follow(&moonlet::System::parse("f", &system).unwrap(), &(0..chips).map(log).collect::<Vec<_>>(), &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) => "matches".into(),
            Answer::Different(found) => format!("different: {}", all(found)),
            Answer::LooksEqual(found) => format!("looks equal: {}", all(found)),
            Answer::Unclear(found) => format!("unclear: {}", all(found)),
        }
    }

    fn word(said: &str) -> &str {
        said.split(':').next().unwrap()
    }

    /// The log just ends.
    const KILLED: &str = "killed";
    const X: &str = "input x %0:T[6]&0 at [0]";
    const END: &str = "result %9 @ f.py:9";

    /// One device that computes `y` from `x`, and the lines of the run between the input and the result.
    fn alone(elem: &str, lines: &[&str], run: &[&str]) -> String {
        let mut text = "  chip:ld1: load x ← ext → x : {t:6} ELEM\n".to_string();
        for (k, l) in lines.iter().enumerate() {
            text += &format!("  chip:e{}: {l} ELEM  after({})\n", k + 1, if k == 0 { "chip:ld1".into() } else { format!("chip:e{k}") });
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

    /// For negative inputs all cells are 0 behind the wrong bound, and `topk` has the same value more than once.
    #[test_case("min=0" => "different"; "a bound that the system does not have")]
    #[test_case("min=-1000" => "looks equal"; "the bound of the system")]
    fn the_largest_of_equal_cells(bound: &str) -> String {
        let run = [&format!("clamp(self=%0, {bound}, max=none) -> %3:T[6]&3"), "neg(self=%3) -> %4:T[6]&4", "neg(self=%4) -> %5:T[6]&5", "topk(self=%5, k=1, dim=-1, largest=true, sorted=true) -> [%6:T[1]&6, %7:int64[1]&7]", "squeeze(self=%6, dim=-1) -> %8:T[]&6", "alias(self=%8) -> %9:T[]&6"];
        word(&alone("f32", &["clamp_min x[t] by=-1000 → a : {t:6}", "amax a[t] over=t → y : {}"], &run)).into()
    }

    /// Norms, of which the system has the formula, and mistakes in them. The last line of the system makes y.
    #[test_case("sum a[t] over=t → b : {}", "sqrt b[] → y : {}", "linalg_vector_norm(self=%0, ord=2.0, dim=none, keepdim=false, dtype=none)" => "looks equal"; "of all cells")]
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
        let system = "  chip:ld1: load g ← ext → g : {h:3} ELEM\n  chip:ld2: load w ← ext → w : {r:2, h:3} ELEM\n  chip:e1: select w[r, h] axis=r index=1 → a : {h:3} ELEM  after(chip:ld2)
  chip:e2: matmul g[h], a[h] contract=h → y : {} ELEM  after(chip:ld1, chip:e1)\n  return y\n";
        let back = format!("select_backward(grad_output=%0, input_sizes=[2, 3], {at}) -> %3:T[2,3]&3");
        word(&said("f32", 1, system, &["input g %0:T[3]&0 at [0]", "input w %1:T[2,3]&1 at [0,0]", &back, "mul(self=%3, other=%1) -> %4:T[2,3]&4", "sum(self=%4, dtype=none) -> %9:T[]&9", END])).into()
    }

    /// Which cell is the largest or the smallest one, of a value that the system writes in another way.
    #[test_case("argmax(self=%4, dim=-1, keepdim=false) -> %9:int64[2]&9" => "looks equal"; "in each row")]
    #[test_case("argmin(self=%3, dim=1, keepdim=false) -> %9:int64[2]&9" => "looks equal"; "the smallest of the negative")]
    #[test_case("argmin(self=%4, dim=1, keepdim=false) -> %9:int64[2]&9" => "different"; "the smallest")]
    #[test_case("argmax(self=%0, dim=1, keepdim=false) -> %9:int64[2]&9" => "different"; "without the size")]
    fn where_the_largest_is(last: &str) -> String {
        let system = "  chip:ld1: load x ← ext → x : {t:2, h:4} ELEM\n  chip:e1: mul x[t, h], x[t, h] → a : {t:2, h:4} ELEM  after(chip:ld1)\n  chip:e2: sqrt a[t, h] → b : {t:2, h:4} ELEM  after(chip:e1)
  chip:e3: topk b[t, h] over=h k=best:1 → v : {t:2, best:1} ELEM, id : {t:2, best:1} i32  after(chip:e2)\n  chip:e4: select id[t, best] axis=best index=0 → y : {t:2} i32  after(chip:e3)\n  return y\n";
        word(&said("f32", 1, system, &["input x %0:T[2,4]&0 at [0,0]", "abs(self=%0) -> %4:T[2,4]&4", "neg(self=%4) -> %3:T[2,4]&3", last, END])).into()
    }

    /// The largest of many cells is only negative if all of them are.
    #[test_case("abs(self=%3) -> %4:T[]&4", "mul(self=%3, other=%4) -> %9:T[]&9" => "different"; "x · |x| for x · x")]
    #[test_case("abs(self=%3) -> %4:T[]&4", "mul(self=%4, other=%4) -> %9:T[]&9" => "looks equal"; "|x| · |x|")]
    fn the_square_of_the_largest(abs: &str, last: &str) -> String {
        let system = "  chip:ld1: load x ← ext → x : {t:64} ELEM\n  chip:e1: amax x[t] over=t → a : {} ELEM  after(chip:ld1)\n  chip:e2: mul a[], a[] → y : {} ELEM  after(chip:e1)\n  return y\n";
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
        assert!(said.starts_with("different: cell [") && said.contains(&format!("in the system, for random inputs {size}")), "{said}");
    }

    /// `abs(y) - 2 · relu(-y)` is `y`, which no rule here knows.
    const AGAIN: [&str; 5] = ["neg(self=%6) -> %3:T[6]&3", "relu(self=%3) -> %4:T[6]&4", "mul(self=%4, other=2) -> %5:T[6]&5", "abs(self=%6) -> %7:T[6]&7", "sub(self=%7, other=%5, alpha=1) -> %9:T[6]&9"];

    /// Equal cells are only worth a word if they could have been others.
    #[test_case("f32", &["silu x[t] → y : {t:6}"], "silu(self=%0)" => "looks equal"; "equal cells")]
    #[test_case("f32", &["silu x[t] → y : {t:6}"], "cos(self=%0)" => "different"; "others")]
    #[test_case("f32", &["scale x[t] by=0 → y : {t:6}"], "mul(self=%0, other=0)" => "unclear"; "only zeros")]
    #[test_case("bf16", &["silu x[t] → y : {t:6}"], "silu(self=%0)" => "unclear"; "a type with few digits")]
    #[test_case("f32", &["sqrt x[t] → y : {t:6}"], "sqrt(self=%0)" => "unclear"; "no numbers for some of the inputs")]
    fn equal_cells(elem: &str, lines: &[&str], first: &str) -> String {
        word(&alone(elem, lines, &[&[format!("{first} -> %6:T[6]&6").as_str()][..], &AGAIN].concat())).into()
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
    #[test_case(&[END, "result %20:T[6]&20 @ f.py:9"] => "unclear"; "another result that the log does not explain")]
    #[test_case(&[END, KILLED] => "unclear"; "how the run ended")]
    #[test_case(&[] => "unclear"; "no result")]
    fn what_else_is_not_known(end: &[&str]) -> String {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM\n  chip:e1: silu x[t] → y : {t:6} ELEM  after(chip:ld1)\n  return y\n";
        word(&said("f32", 1, system, &[&[X, "silu(self=%0) -> %6:T[6]&6"][..], &AGAIN, end].concat())).into()
    }

    /// The cell with its place, and what both have there.
    #[test]
    fn what_is_said() {
        let said = alone("f32", &["maximum x[t], x[t] → y : {t:6}"], &["abs(self=%0) -> %3:T[6]&3", "neg(self=%3) -> %9:T[6]&9"]);
        assert!(said.starts_with("different: cell [") && said.contains("] of y is -") && said.contains(" in the system, for random inputs"), "{said}");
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
        word(&said("f32", 1, "  chip:ld1: load x ← ext → x : {t:6} ELEM\n  chip:ld2: load w ← ext → w : {t:6} ELEM\n  chip:e1: maximum x[t], w[t] → y : {t:6} ELEM  after(chip:ld1, chip:ld2)\n  return y\n", run)).into()
    }

    /// A product of n × n × n steps.
    #[test_case(8 => "different"; "small")]
    #[test_case(300 => "unclear"; "more than what is computed")]
    fn the_limit(n: usize) -> String {
        let system = format!("  chip:ld1: load x ← ext → x : {{a:{n}, b:{n}}} ELEM\n  chip:ld2: load w ← ext → w : {{b:{n}, c:{n}}} ELEM\n  chip:e1: matmul x[a, b], w[b, c] contract=b → y : {{a:{n}, c:{n}}} ELEM  after(chip:ld1, chip:ld2)\n  return y\n");
        let run = ["input x %0:T[N,N]&0 at [0,0]", "input w %1:T[N,N]&1 at [0,0]", "abs(self=%0) -> %3:T[N,N]&3", "mm(self=%3, mat2=%1) -> %9:T[N,N]&9", END].map(|l| l.replace('N', &n.to_string()));
        word(&said("f32", 1, &system, &run.each_ref().map(|l| l.as_str()))).into()
    }

    /// With inputs of one size, `x² + 16` is larger than w · 0.5 in every cell.
    #[test]
    fn inputs_of_other_sizes() {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM\n  chip:ld2: load w ← ext → w : {t:6} ELEM\n  chip:e1: mul x[t], x[t] → a : {t:6} ELEM  after(chip:ld1)\n  chip:e2: offset a[t] by=16 → b : {t:6} ELEM  after(chip:e1)
  chip:e3: maximum b[t], w[t] → y : {t:6} ELEM  after(chip:e2, chip:ld2)\n  return y\n";
        let said = said("f32", 1, system, &[X, "input w %1:T[6]&1 at [0]", "mul(self=%0, other=%0) -> %3:T[6]&3", "add(self=%3, other=16, alpha=1) -> %4:T[6]&4", "abs(self=%4) -> %9:T[6]&9", END]);
        assert!(said.starts_with("different: cell [") && said.contains("some are large and others small"), "{said}");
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
    #[test_case(&["diagonal(self=%3) -> %4:T[2]&3", "mul_(self=!%4, other=2) -> %4"] => "unclear"; "cells that are not known")]
    fn a_part_that_is_written(run: &[&str]) -> String {
        let system = "  chip:ld1: load x ← ext → x : {t:6} ELEM\n  chip:p1: position axis=t → p : {t:6} i32\n  chip:e1: clamp_max p[t] by=2 → q : {t:6} i32  after(chip:p1)\n  chip:e2: scale q[t] by=-1 → m : {t:6} i32  after(chip:e1)
  chip:e3: offset m[t] by=2 → k : {t:6} i32  after(chip:e2)\n  chip:e4: clamp_max k[t] by=1 → o : {t:6} i32  after(chip:e3)\n  chip:e5: offset o[t] by=1 → f : {t:6} i32  after(chip:e4)\n  chip:e6: convert f[t] → g : {t:6} ELEM  after(chip:e5)
  chip:e7: mul x[t], g[t] → y : {t:6} ELEM  after(chip:ld1, chip:e6)\n  return y\n";
        word(&said("f32", 1, system, &[&[X, "clone(self=%0, memory_format=none) -> %3:T[6]&3"][..], run, &["clone(self=%3, memory_format=none) -> %9:T[6]&9", END]].concat())).into()
    }

    /// The program of the system: a sum over the ranks, and what follows.
    const SUM: &str = "  chip:ld1: load x ← ext → x : {t:6/chip} ELEM\n  chip:e1: sum x[t/chip] over=t → s.p : {} ELEM +chip  after(chip:ld1)
  nvswitch:ar1: all_reduce s.p group=chip op=sum order=[0 1] → s : {} ELEM ^  after(chip:e1)\n  chip:e2: silu s[] → y : {} ELEM ^  after(nvswitch:ar1)\n  return y\n";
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
