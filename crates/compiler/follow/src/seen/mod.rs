//! What the logs of a run say by themselves, without a plan: which cells of which value each tensor has, and what stands out.
//!
//! ```text
//! rank 0: x[·, 0..2] @ W[0..2, ·]  → a part of a sum    all_reduce: the sum
//! rank 1: x[·, 2..4] @ W[2..4, ·]  → the other part     all_reduce: the sum     and once more: 2 times the sum, which stands out
//! ```
//!
//! Nothing here compares with what was wanted. What is said is true of the run if the log is, and what is not known is said to be so: a wrong
//! word about a right run is worse than none.
//!
//! `given` says which cells the inputs are, `value` numbers what is computed from them, `apply` does one operation, `rows` a lookup in a piece of a
//! table, and `meet` a collective.

mod anew;
mod apply;
mod given;
mod meet;
mod modules;
mod rows;
mod value;
mod written;

pub use given::Saved;
pub use modules::Module;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use crate::Error;
use crate::compute::shapes::only_shapes;
use crate::log::{Arg, Call, Event, Group, Log, Tensor};
use crate::log::views::{only_views, Path, Views};
use crate::piece::Piece;
use crate::piece::digit::{size, Digit, Fixed};
use crate::seen::apply::{apply, Known};
use crate::seen::given::Given;
use crate::seen::modules::Modules;
use crate::run::count::width;
use crate::seen::value::{Place, Values};
use crate::system::Moves;

/// A run without a plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    /// For each rank what it did, in its order.
    pub steps: Vec<Vec<Step>>,
    /// For each rank the calls of modules.
    pub modules: Vec<Vec<Module>>,
    pub found: Vec<Found>,
    /// What the logs leave open.
    pub unsaid: Vec<String>,
}

/// Something that is hardly ever wanted.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub ranks: Vec<usize>,
    /// The line of the source, such as `layer.py:12`. Empty if there is none.
    pub place: String,
    pub text: String,
    /// What this depends on, such as `if the pieces of W begin where the log says`. `None` if it is so whatever the inputs are.
    pub given: Option<String>,
    /// Where it is in `steps`: the rank, and the number of the step.
    pub steps: Vec<(usize, usize)>,
}

impl std::fmt::Display for Found {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let ranks: Vec<String> = self.ranks.iter().map(|r| r.to_string()).collect();
        let place = if self.place.is_empty() { String::new() } else { format!("{}: ", self.place) };
        write!(f, "{place}{} (rank {})", self.text, ranks.join(" "))?;
        self.given.iter().try_for_each(|g| write!(f, ", {g}"))
    }
}

/// An operation, an input, a collective or a result.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// `aten::mm`, `c10d::allreduce_`, `input x`, `result`, or empty for tensors of which the log does not say where they are from.
    pub what: String,
    pub place: String,
    /// The step of this rank that made each, and which one of its `makes` it is.
    pub reads: Vec<(usize, usize)>,
    pub makes: Vec<Held>,
    pub shared: Option<Shared>,
    /// The innermost module that was running, in `Seen::modules` of its rank.
    pub module: Option<usize>,
}

/// What a rank does with others.
#[derive(Debug, Clone, PartialEq)]
pub struct Shared {
    /// `all_reduce sum`
    pub name: String,
    /// In the order of the group.
    pub ranks: Vec<usize>,
    /// The same number for all that met. `None` if not all came, if their calls do not fit, or for a message.
    pub meeting: Option<usize>,
    /// How many steps the rank had begun when it had waited for this one.
    pub done: Option<usize>,
}

/// What a tensor has.
#[derive(Debug, Clone, PartialEq)]
pub struct Held {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub cells: Result<Cells, String>,
    /// It has no memory of its own.
    pub is_view: bool,
}

impl Held {
    /// `None` for a type of which the size is not known here.
    pub fn bytes(&self) -> Option<usize> {
        Some(self.shape.iter().product::<usize>() * width(&self.dtype)?)
    }
}

/// Which cells of which value.
#[derive(Debug, Clone, PartialEq)]
pub struct Cells {
    /// The same number on two ranks is the same value.
    pub value: usize,
    /// Why it is not known where the cells are in the whole. Then `along` and `at` count from the first cell that the rank was given.
    pub unplaced: Option<String>,
    /// For each dimension. `None` if the cells are not in one row.
    pub along: Option<Vec<Along>>,
    /// Along the axes that are in no dimension, the one number that it has: row 2 for `x[2]`. Without it two rows look like the same cells.
    pub at: Vec<Along>,
    /// Only a part of the sum that the value is.
    pub is_part: bool,
    /// Which part, and how many there are. `None` too if the sum is divided in several ways.
    pub part: Option<(usize, usize)>,
}

/// The numbers `start .. start + n` of `of` along a dimension, for the `n` of the tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Along {
    /// The names of the axes, the first of which counts most.
    pub axes: Vec<String>,
    pub start: usize,
    pub of: usize,
    /// How far the next cell is along the last axis: 4 along the first dimension of `x.view(2, 4)`.
    pub step: usize,
}

/// Reads the logs of all ranks, each a name for errors and a text.
pub fn seen(logs: &[(String, String)], saved: Saved) -> Result<Seen, Error> {
    let logs = Log::all(logs, None)?;
    let mut values = Values::default();
    let mut given = Given::of(&logs, &mut values, saved);
    let mut watch = Watch { values: &mut values, found: vec![], unsaid: std::mem::take(&mut given.unsaid), given, lanes: logs.into_iter().map(Lane::new).collect(), came: HashMap::new(), met: 0 };
    while (0..watch.lanes.len()).try_fold(false, |any, r| Ok::<_, Error>(watch.go(r)? || any))? {}
    watch.end();
    for (name, mut f) in std::mem::take(&mut watch.given.found) {
        let first = |r: &usize| Some((*r, watch.lanes[*r].steps.iter().position(|s| s.what == format!("input {name}"))?));
        f.steps = f.ranks.iter().filter_map(first).collect();
        watch.found.insert(0, f);
    }
    let (steps, modules) = watch.lanes.into_iter().map(|l| (l.steps, l.modules.calls)).unzip();
    Ok(Seen { steps, modules, found: watch.found, unsaid: watch.unsaid })
}

#[derive(Debug, Clone)]
enum State {
    Is(Piece),
    /// The collective with this number makes it.
    Waiting(usize),
    /// Not computed yet: these views of the first tensor of the memory. Few are read after a write, and a loop can make hundreds of them.
    Through(Piece, Path),
    /// Memory that was empty, and these cells of it along `dim`, from `start` on, were written. In order, and not all of them yet.
    Filling { dim: usize, parts: Vec<(usize, Piece)> },
    Unknown(String),
}

impl From<Known> for State {
    fn from(k: Known) -> State {
        k.map_or_else(State::Unknown, State::Is)
    }
}

const ELSEWHERE: &str = "memory that was written through another tensor";

/// A collective or a message that a rank began.
struct Sent {
    work: usize,
    call: Call,
    group: Group,
    /// How many collectives of this group the rank began before.
    number: usize,
    reduce: Option<String>,
    /// `None` for a message, a `broadcast`, and a call that is not known here.
    moves: Option<Moves>,
    /// Who has the value of a `broadcast`, by its number in the group.
    root: Option<usize>,
    given: Known,
    /// The memory that it reads.
    reads: Vec<usize>,
    targets: Vec<Rc<Tensor>>,
    /// Once all ranks were there.
    made: Option<Result<Vec<Piece>, String>>,
    waited: bool,
    asked: bool,
    step: usize,
}

struct Lane {
    log: Log,
    at: usize,
    states: HashMap<usize, State>,
    /// The tensors that share cells.
    memory: HashMap<usize, BTreeSet<usize>>,
    /// The memory of each tensor.
    home: HashMap<usize, usize>,
    views: Views,
    /// Memory that other libraries can write to.
    outside: HashSet<usize>,
    sent: Vec<Sent>,
    named: HashMap<String, usize>,
    results: Vec<Known>,
    steps: Vec<Step>,
    /// The step that gave each tensor its cells, and which of its `makes` that is. `None` if it is not among them yet.
    from: HashMap<usize, (usize, Option<usize>)>,
    modules: Modules,
}

impl Lane {
    fn new(log: Log) -> Lane {
        Lane { log, at: 0, states: HashMap::new(), memory: HashMap::new(), home: HashMap::new(), views: Views::default(), outside: HashSet::new(), sent: vec![], named: HashMap::new(), results: vec![], steps: vec![], from: HashMap::new(), modules: Modules::default() }
    }

    fn put(&mut self, t: &Tensor, state: State) {
        // a number can be used again, for a tensor with other memory
        if let Some(old) = self.home.insert(t.id, t.memory).filter(|m| *m != t.memory) {
            self.memory.entry(old).or_default().remove(&t.id);
        }
        self.memory.entry(t.memory).or_default().insert(t.id);
        self.states.insert(t.id, state);
    }

    fn work(&self, r: usize, work: usize) -> Result<usize, Error> {
        self.sent.iter().rposition(|s| s.work == work).ok_or(Error::Work { rank: r, work })
    }
}

struct Watch<'a> {
    values: &'a mut Values,
    given: Given,
    lanes: Vec<Lane>,
    /// The ranks that came to each collective of a group, and which of their own it is.
    came: HashMap<(Group, usize), Vec<(usize, usize)>>,
    /// How many collectives had all their ranks.
    met: usize,
    found: Vec<Found>,
    unsaid: Vec<String>,
}

impl Watch<'_> {
    /// Ranks that do the same are said together.
    fn say(&mut self, at: (usize, usize), place: &str, text: String, given: Option<String>) {
        match self.found.iter_mut().find(|f| f.place == place && f.text == text && f.given == given) {
            Some(f) if f.ranks.contains(&at.0) => {}
            Some(f) => {
                f.ranks.push(at.0);
                f.ranks.sort_unstable();
                f.steps.push(at);
            }
            None => self.found.push(Found { ranks: vec![at.0], place: place.into(), text, given, steps: vec![at] }),
        }
    }

    fn leave_open(&mut self, text: String) {
        if !self.unsaid.contains(&text) {
            self.unsaid.push(text);
        }
    }

    fn step_of(&mut self, r: usize, what: &str, place: &str) -> usize {
        let lane = &mut self.lanes[r];
        lane.steps.push(Step { what: what.into(), place: place.into(), reads: vec![], makes: vec![], shared: None, module: lane.modules.last });
        lane.steps.len() - 1
    }

    /// What a step gave to these tensors. They are the first of its `makes`.
    fn made(&mut self, r: usize, step: usize, outs: &[&Tensor], known: &[Known], is_view: impl Fn(&Tensor) -> bool) {
        for (j, (t, k)) in outs.iter().zip(known).enumerate() {
            let held = self.held(t, k, is_view(t));
            let lane = &mut self.lanes[r];
            let makes = &mut lane.steps[step].makes;
            if j < makes.len() { makes[j] = held } else { makes.push(held) }
            lane.from.insert(t.id, (step, Some(j)));
        }
    }

    /// Says in `step` that it reads `t`.
    fn reads(&mut self, r: usize, step: usize, t: &Tensor, known: &Known) {
        let (maker, which) = self.lanes[r].from.get(&t.id).copied().unwrap_or_else(|| (self.step_of(r, "", ""), None));
        let which = which.unwrap_or_else(|| {
            // written through another tensor, so the step has not said what this one got
            let held = self.held(t, known, !self.lanes[r].steps[maker].what.is_empty());
            let makes = &mut self.lanes[r].steps[maker].makes;
            makes.push(held);
            makes.len() - 1
        });
        let lane = &mut self.lanes[r];
        lane.from.insert(t.id, (maker, Some(which)));
        if !lane.steps[step].reads.contains(&(maker, which)) {
            lane.steps[step].reads.push((maker, which));
        }
    }

    /// What a tensor is where `place` reads it.
    fn read(&mut self, r: usize, step: usize, t: &Tensor, place: &str) -> Known {
        if let Some(State::Through(p, path)) = self.lanes[r].states.get(&t.id).cloned() {
            let now = written::through(self.values, &p, &path.views);
            self.lanes[r].states.insert(t.id, now.into());
        }
        let lane = &self.lanes[r];
        if lane.outside.contains(&t.memory) {
            return Err("memory that another library can write to".into());
        }
        match lane.states.get(&t.id) {
            Some(State::Is(p)) if p.shape() == t.shape => Ok(p.clone()),
            Some(State::Is(_)) => Err("a tensor whose shape changed in a way that the recording does not explain".into()),
            Some(State::Unknown(e)) => Err(e.clone()),
            Some(State::Filling { .. } | State::Through(..)) => Err("not all of it was written yet".into()),
            Some(State::Waiting(k)) => {
                let s = &lane.sent[*k];
                let (at, asked, followed) = (s.at(), s.asked, s.moves.is_some() || s.root.is_some());
                if asked {
                    self.leave_open(format!("whether the {at} was done when it was read: the program did not call `wait()`"));
                } else if followed {
                    self.say((r, step), place, format!("reads the result of the {at} before it waits for it"), None);
                }
                Err(format!("the result of the {at}, read before `wait()`"))
            }
            None => Err("the recording does not say where it comes from".into()),
        }
    }

    /// The cells of `t` change, and so do those of all other tensors with this memory. What they are is only known if it is known where `t` is in it.
    fn write(&mut self, r: usize, step: usize, t: &Tensor, state: State) {
        let lane = &self.lanes[r];
        let all = lane.memory.get(&t.memory).cloned().unwrap_or_default();
        let path = lane.views.path(t).cloned();
        let first = path.as_ref().map(|p| p.first.id);
        let whole = match (&state, &path) {
            (State::Waiting(k), Some(p)) if p.views.iter().all(|v| matches!(v.call.plain(), "detach" | "alias")) => State::Waiting(*k),
            (State::Is(new), Some(p)) => {
                let old = lane.states.get(&p.first.id).filter(|_| all.contains(&p.first.id));
                written::put_back(self.values, &p.first, old, &p.views, new).unwrap_or_else(|| State::Unknown(ELSEWHERE.into()))
            }
            (State::Unknown(why), _) => State::Unknown(why.clone()),
            _ => State::Unknown(ELSEWHERE.into()),
        };
        if let State::Is(p) = &whole {
            let s = &self.lanes[r].steps[step];
            self.values.made_by(p.of, || format!("`{}` at {}", s.what, s.place));
        }
        let lane = &mut self.lanes[r];
        for id in all {
            let other = Tensor { id, dtype: String::new(), shape: vec![], memory: t.memory };
            let path = lane.views.path(&other).filter(|p| Some(p.first.id) == first).cloned();
            let new = match (&whole, path) {
                (State::Is(p), Some(path)) if path.views.is_empty() => State::Is(p.clone()),
                (State::Is(p), Some(path)) => State::Through(p.clone(), path),
                (State::Filling { .. }, Some(path)) if !path.views.is_empty() => State::Unknown("memory of which not all was written yet".into()),
                (State::Unknown(why), _) => State::Unknown(why.clone()),
                (_, None) => State::Unknown(ELSEWHERE.into()),
                (whole, Some(_)) => whole.clone(),
            };
            lane.states.insert(id, new);
            lane.from.insert(id, (step, None));
        }
        lane.put(t, state);
        lane.from.insert(t.id, (step, None));
    }

    /// The next event of a rank. `false` if it has to wait for others, or is at the end.
    fn go(&mut self, r: usize) -> Result<bool, Error> {
        let lane = &mut self.lanes[r];
        let Some(event) = lane.log.events.get(lane.at).cloned() else { return Ok(false) };
        lane.modules.until(&lane.log.modules, lane.at);
        match event {
            Event::Input { name, tensor, .. } => {
                let nth = lane.named.entry(name.clone()).or_default();
                let piece = self.given.pieces.get(&(r, name.clone(), *nth)).cloned();
                *nth += 1;
                let alone = lane.memory.get(&tensor.memory).is_none_or(|all| all.iter().all(|id| *id == tensor.id));
                let is_view = lane.memory.get(&tensor.memory).is_some_and(|all| !all.is_empty());
                lane.views.begin(&tensor, alone);
                let known = piece.ok_or_else(|| "an input that is not known".to_string());
                lane.put(&tensor, State::from(known.clone()));
                let step = self.step_of(r, &format!("input {name}"), "");
                self.made(r, step, &[&tensor], &[known], |_| is_view);
            }
            event @ Event::Begin { .. } => self.begin(r, event),
            Event::Began { work, out } => {
                let k = lane.work(r, work)?;
                if lane.sent[k].targets.is_empty() && lane.sent[k].call.op != "c10d::send" {
                    for (t, _) in out.tensors() {
                        lane.sent[k].targets.push(t.clone());
                        lane.put(t, State::Waiting(k));
                    }
                    self.promised(r, k);
                }
            }
            Event::Waited { work } => {
                let k = lane.work(r, work)?;
                if !self.waited(r, k) {
                    return Ok(false);
                }
            }
            Event::Asked { work, .. } => {
                let k = lane.work(r, work)?;
                lane.sent[k].asked = true;
            }
            Event::Op { call, out } => {
                // these wait for the collective that makes the tensor
                if matches!(call.plain(), "wait_tensor" | "_wrap_tensor_autograd") {
                    let t = call.args.first().and_then(|a| a.1.tensor()).map(|t| t.id);
                    if let Some(State::Waiting(k)) = t.and_then(|t| lane.states.get(&t)).cloned()
                        && !self.waited(r, k)
                    {
                        return Ok(false);
                    }
                }
                self.op(r, &call, &out);
            }
            Event::Result { tensor, place } => {
                let step = self.step_of(r, "result", &place);
                let known = self.read(r, step, &tensor, &place);
                self.reads(r, step, &tensor, &known);
                self.lanes[r].steps[step].makes = vec![self.held(&tensor, &known, true)];
                self.lanes[r].results.push(known);
            }
            // the operations inside of such a function are in the log too
            Event::Call { .. } | Event::Called { .. } | Event::Stopped { .. } | Event::Finished => {}
        }
        self.lanes[r].at += 1;
        Ok(true)
    }

    fn op(&mut self, r: usize, call: &Call, out: &Arg) {
        let lane = &mut self.lanes[r];
        let outs: Vec<Rc<Tensor>> = out.tensors().into_iter().map(|t| t.0.clone()).collect();
        let memory = &lane.memory;
        lane.views.made(call, &outs, |t| memory.get(&t.memory).is_none_or(|all| all.iter().all(|id| *id == t.id)));
        let step = self.step_of(r, &call.op, &call.place);
        let lane = &mut self.lanes[r];
        if call.op.starts_with("torch::") {
            lane.outside.extend(call.args.iter().flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.memory));
            return;
        }
        let first = call.args.first().and_then(|a| a.1.tensor()).and_then(|t| lane.states.get(&t.id)).cloned();
        if let Some(State::Waiting(k)) = first
            && only_views(call.plain())
        {
            outs.iter().for_each(|t| lane.put(t, State::Waiting(k)));
            let known = Err(format!("the result of the {}, before `wait()`", lane.sent[k].at()));
            let sent = call.args.first().and_then(|a| a.1.tensor()).cloned();
            sent.iter().for_each(|t| self.reads(r, step, t, &known));
            self.made(r, step, &outs.iter().map(|t| &**t).collect::<Vec<_>>(), &vec![known; outs.len()], |_| true);
            return;
        }
        let written: Vec<Rc<Tensor>> = call.written().into_iter().cloned().collect();
        if !only_shapes(call.plain()) {
            let early = |t: &Rc<Tensor>| lane.sent.iter().find(|s| !s.waited && !s.asked && (s.moves.is_some() || s.root.is_some()) && (s.reads.contains(&t.memory) || s.targets.iter().any(|x| x.memory == t.memory)));
            if let Some(at) = written.iter().find_map(early).map(Sent::at) {
                self.say((r, step), &call.place, format!("writes to a tensor of the {at} before it waits for it"), None);
            }
        }
        // what is overwritten is not read
        let blind = matches!(call.plain(), "copy_" | "zero_" | "fill_") || call.plain().ends_with("_like");
        let operands = call.args.iter().filter(|(n, _)| !(blind && n == "self")).flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone());
        let mut known: HashMap<usize, Known> = HashMap::new();
        for t in operands.collect::<Vec<_>>() {
            let what = self.read(r, step, &t, &call.place);
            self.reads(r, step, &t, &what);
            known.insert(t.id, what);
        }
        let read = |t: &Tensor| known.get(&t.id).cloned().unwrap_or_else(|| Err("a tensor that is not read".into()));
        let results = apply(self.values, call, &outs.iter().map(|t| &**t).collect::<Vec<_>>(), &read);
        for (t, known) in outs.iter().zip(&results) {
            if written.iter().any(|w| w.id == t.id) {
                self.write(r, step, t, known.clone().into());
            } else {
                self.lanes[r].put(t, known.clone().into());
            }
        }
        let is_view = |t: &Tensor| written.iter().all(|w| w.id != t.id) && call.args.iter().flat_map(|(_, a)| a.tensors()).any(|(x, _)| x.memory == t.memory);
        self.made(r, step, &outs.iter().map(|t| &**t).collect::<Vec<_>>(), &results, is_view);
        for t in written.iter().filter(|t| outs.iter().all(|o| o.id != t.id)) {
            self.write(r, step, t, State::Unknown(format!("`{}` writes to it", call.op)));
        }
    }

    fn held(&self, t: &Tensor, known: &Known, is_view: bool) -> Held {
        Held { is_view, dtype: t.dtype.clone(), shape: t.shape.clone(), cells: known.as_ref().map(|p| self.cells(p)).map_err(String::clone) }
    }

    fn cells(&self, p: &Piece) -> Cells {
        let value = self.values.get(p.of);
        let shown = |x: &Digit| value.axes.iter().find(|a| a.name == x.axis).map_or_else(String::new, |a| a.shown.clone());
        // the digit that says which piece a dimension has
        let above = |f: &Digit, d: &Digit| f.axis == d.axis && f.inner == d.inner * d.count;
        let at = p.fixed.iter().filter(|(f, _)| !p.dims.iter().flatten().any(|d| above(f, d))).map(|(f, n)| Along { axes: vec![shown(f)], start: *n, of: f.count, step: f.inner }).collect();
        let along = |d: &Vec<Digit>| {
            let axes = d.iter().map(shown).collect();
            let step = d.last().map_or(1, |x| x.inner);
            let fixed: Vec<_> = p.fixed.iter().filter(|(f, _)| d.iter().any(|x| above(f, x))).collect();
            match (&d[..], &fixed[..]) {
                (_, []) => Some(Along { axes, start: 0, of: size(d), step }),
                ([first, ..], [(f, n)]) if above(f, first) => Some(Along { axes, start: *n * size(d), of: size(d) * f.count, step }),
                _ => None,
            }
        };
        // the first digit counts most, as in `Along`
        let part = |term: &Fixed| term.iter().rev().fold((0, 1), |(k, of), (d, n)| (k * d.count + n, of * d.count));
        let part = if let [term] = &p.sums[..] { Some(part(term)) } else { None };
        let unplaced = match &value.place {
            Place::Known => None,
            Place::Lost => Some("its place in the whole is not known".into()),
            Place::Unknown(why) => Some(why.clone()),
        };
        Cells { value: p.of, unplaced, along: p.dims.iter().map(along).collect(), at, is_part: !p.sums.is_empty(), part }
    }

    fn end(&mut self) {
        for r in 0..self.lanes.len() {
            let lane = &self.lanes[r];
            match lane.log.events.last() {
                Some(Event::Finished) => {}
                Some(Event::Stopped { error }) => {
                    let text = format!("stopped: {error}");
                    let last = lane.steps.len().saturating_sub(1);
                    self.say((r, last), "", text, None);
                }
                _ => self.leave_open(format!("what rank {r} did after its last line: it did not finish")),
            }
        }
        let mut open: Vec<_> = self.came.iter().filter(|((g, _), came)| came.len() < g.ranks.len()).map(|((g, _), came)| (came.clone(), g.ranks.clone())).collect();
        open.sort_unstable();
        for (came, ranks) in open {
            let missing: Vec<String> = ranks.iter().filter(|r| came.iter().all(|c| c.0 != **r)).map(|r| r.to_string()).collect();
            for (r, k) in came {
                let s = &self.lanes[r].sent[k];
                let (text, place, step) = (format!("`{}` waits for rank {}, which never comes", s.name(), missing.join(" ")), s.call.place.clone(), s.step);
                self.say((r, step), &place, text, None);
            }
        }
        for n in 0..self.lanes.iter().map(|l| l.results.len()).min().unwrap_or(0) {
            let Ok(all) = self.lanes.iter().map(|l| l.results[n].clone()).collect::<Result<Vec<_>, _>>() else { continue };
            let parts: Vec<&Piece> = all.iter().collect();
            if parts.iter().all(|p| !p.sums.is_empty())
                && Piece::reduced(&parts).is_ok_and(|p| p.sums.is_empty())
                && let Some(given) = self.because(&parts)
            {
                for r in 0..self.lanes.len() {
                    let step = self.lanes[r].steps.iter().enumerate().filter(|(_, s)| s.what == "result").nth(n).map_or(0, |(k, _)| k);
                    self.say((r, step), "", "the results are the parts of one sum, and nothing adds them up".into(), Some(given.clone()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
