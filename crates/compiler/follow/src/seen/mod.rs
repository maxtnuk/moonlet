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
//! `given` says which cells the inputs are, `value` numbers what is computed from them, `apply` does one operation and `meet` a collective.

mod apply;
mod given;
mod meet;
mod value;

pub use given::Saved;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use crate::{Error, Finding};
use crate::compute::shapes::only_shapes;
use crate::log::{Arg, Call, Event, Group, Log, Tensor};
use crate::log::views::{only_views, View, Views};
use crate::piece::Piece;
use crate::piece::digit::{size, Digit};
use crate::seen::apply::{apply, Known};
use crate::seen::given::Given;
use crate::seen::value::Values;
use crate::system::Moves;

/// A run without a plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    /// For each rank what it did, in its order.
    pub steps: Vec<Vec<Step>>,
    /// What is hardly ever wanted. Each is so for sure, if what it names in brackets is.
    pub found: Vec<Finding>,
    /// What the logs leave open.
    pub unsaid: Vec<String>,
}

/// An operation, an input, a collective or a result.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// `aten::mm`, `c10d::allreduce_`, `input x` or `result`.
    pub what: String,
    pub place: String,
    pub makes: Vec<Held>,
}

/// What a tensor has.
#[derive(Debug, Clone, PartialEq)]
pub struct Held {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub cells: Result<Cells, String>,
}

/// Which cells of which value.
#[derive(Debug, Clone, PartialEq)]
pub struct Cells {
    /// The same number on two ranks is the same value.
    pub value: usize,
    /// For each dimension. `None` if it is not known where the cells are in the whole.
    pub along: Option<Vec<Along>>,
    /// Along the axes that are in no dimension, the one number that it has: row 2 for `x[2]`. Without it two rows look like the same cells.
    pub at: Vec<Along>,
    /// Only a part of the sum that the value is.
    pub is_part: bool,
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
    let logs = Log::all(logs, logs.len())?;
    let mut values = Values::default();
    let mut given = Given::of(&logs, &mut values, saved);
    let mut watch = Watch { values: &mut values, found: std::mem::take(&mut given.found), unsaid: std::mem::take(&mut given.unsaid), given, lanes: logs.into_iter().map(Lane::new).collect(), came: HashMap::new() };
    while (0..watch.lanes.len()).try_fold(false, |any, r| Ok::<_, Error>(watch.go(r)? || any))? {}
    watch.end();
    Ok(Seen { steps: watch.lanes.into_iter().map(|l| l.steps).collect(), found: watch.found, unsaid: watch.unsaid })
}

#[derive(Debug, Clone)]
enum State {
    Is(Piece),
    /// The collective with this number makes it.
    Waiting(usize),
    Unknown(String),
}

impl From<Known> for State {
    fn from(k: Known) -> State {
        k.map_or_else(State::Unknown, State::Is)
    }
}

/// A collective or a message that a rank began.
struct Sent {
    work: usize,
    call: Call,
    group: Group,
    /// How many collectives of this group the rank began before.
    number: usize,
    reduce: Option<String>,
    /// `None` if it is not one of these.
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
}

impl Lane {
    fn new(log: Log) -> Lane {
        Lane { log, at: 0, states: HashMap::new(), memory: HashMap::new(), home: HashMap::new(), views: Views::default(), outside: HashSet::new(), sent: vec![], named: HashMap::new(), results: vec![], steps: vec![] }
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
    found: Vec<Finding>,
    unsaid: Vec<String>,
}

impl Watch<'_> {
    /// Ranks that do the same are said together.
    fn say(&mut self, rank: usize, place: &str, text: String) {
        match self.found.iter_mut().find(|f| f.place == place && f.text == text) {
            Some(f) if f.ranks.contains(&rank) => {}
            Some(f) => {
                f.ranks.push(rank);
                f.ranks.sort_unstable();
            }
            None => self.found.push(Finding { sure: true, ranks: vec![rank], place: place.into(), text }),
        }
    }

    fn leave_open(&mut self, text: String) {
        if !self.unsaid.contains(&text) {
            self.unsaid.push(text);
        }
    }

    fn step_of(&mut self, r: usize, what: &str, place: &str) -> usize {
        self.lanes[r].steps.push(Step { what: what.into(), place: place.into(), makes: vec![] });
        self.lanes[r].steps.len() - 1
    }

    /// What a tensor is where `place` reads it.
    fn read(&mut self, r: usize, t: &Tensor, place: &str) -> Known {
        let lane = &self.lanes[r];
        if lane.outside.contains(&t.memory) {
            return Err("memory that another library can write to".into());
        }
        match lane.states.get(&t.id) {
            Some(State::Is(p)) if p.shape() == t.shape => Ok(p.clone()),
            Some(State::Is(_)) => Err("a tensor whose shape changed in a way that the log does not explain".into()),
            Some(State::Unknown(e)) => Err(e.clone()),
            Some(State::Waiting(k)) => {
                let s = &lane.sent[*k];
                let (at, asked, followed) = (s.at(), s.asked, s.moves.is_some() || s.root.is_some());
                if asked {
                    self.leave_open(format!("whether the {at} was done when it was read: the program did not call wait()"));
                } else if followed {
                    self.say(r, place, format!("reads the result of the {at} before it waits for it"));
                }
                Err(format!("the result of the {at}, read before wait()"))
            }
            None => Err("the log does not say where it comes from".into()),
        }
    }

    /// The cells of `t` change, and so do those of all other tensors with this memory. What they are is only known if `t` has all of it.
    fn write(&mut self, r: usize, t: &Tensor, state: State) {
        let lane = &mut self.lanes[r];
        let own = |v: &View| !matches!(v.call.plain(), "detach" | "alias");
        let first = lane.views.path(t).filter(|p| !p.views.iter().any(own)).map(|p| p.first.id);
        for id in lane.memory.get(&t.memory).cloned().unwrap_or_default() {
            let other = Tensor { id, dtype: String::new(), shape: vec![], memory: t.memory };
            let path = lane.views.path(&other).filter(|p| Some(p.first.id) == first).cloned();
            let new = match (&state, path) {
                (State::Waiting(k), _) => State::Waiting(*k),
                (State::Is(p), Some(path)) => {
                    let mut now = Ok(p.clone());
                    for v in &path.views {
                        let outs: Vec<&Tensor> = v.outs.iter().map(|o| &**o).collect();
                        now = apply(self.values, &v.call, &outs, &|_| now.clone()).swap_remove(v.which);
                    }
                    State::from(now)
                }
                _ => State::Unknown("memory that was written through another tensor".into()),
            };
            lane.states.insert(id, new);
        }
        lane.put(t, state);
    }

    /// The next event of a rank. `false` if it has to wait for others, or is at the end.
    fn go(&mut self, r: usize) -> Result<bool, Error> {
        let lane = &mut self.lanes[r];
        let Some(event) = lane.log.events.get(lane.at).cloned() else { return Ok(false) };
        match event {
            Event::Input { name, tensor, .. } => {
                let nth = lane.named.entry(name.clone()).or_default();
                let piece = self.given.pieces.get(&(r, name.clone(), *nth)).cloned();
                *nth += 1;
                let alone = lane.memory.get(&tensor.memory).is_none_or(|all| all.iter().all(|id| *id == tensor.id));
                lane.views.begin(&tensor, alone);
                let known = piece.ok_or_else(|| "an input that is not known".to_string());
                lane.put(&tensor, State::from(known.clone()));
                let step = self.step_of(r, &format!("input {name}"), "");
                self.lanes[r].steps[step].makes = vec![self.held(&tensor, &known)];
            }
            event @ Event::Begin { .. } => self.begin(r, event),
            Event::Began { work, out } => {
                let k = lane.work(r, work)?;
                if lane.sent[k].targets.is_empty() && lane.sent[k].call.op != "c10d::send" {
                    for (t, _) in out.tensors() {
                        lane.sent[k].targets.push(t.clone());
                        lane.put(t, State::Waiting(k));
                    }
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
                let known = self.read(r, &tensor, &place);
                let step = self.step_of(r, "result", &place);
                self.lanes[r].steps[step].makes = vec![self.held(&tensor, &known)];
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
            return;
        }
        let written: Vec<Rc<Tensor>> = call.written().into_iter().cloned().collect();
        if !only_shapes(call.plain()) {
            let early = |t: &Rc<Tensor>| lane.sent.iter().find(|s| !s.waited && !s.asked && (s.moves.is_some() || s.root.is_some()) && (s.reads.contains(&t.memory) || s.targets.iter().any(|x| x.memory == t.memory)));
            if let Some(at) = written.iter().find_map(early).map(Sent::at) {
                self.say(r, &call.place, format!("writes to a tensor of the {at} before it waits for it"));
            }
        }
        // what is overwritten is not read
        let blind = matches!(call.plain(), "copy_" | "zero_" | "fill_") || call.plain().ends_with("_like");
        let operands = call.args.iter().filter(|(n, _)| !(blind && n == "self")).flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone());
        let known: HashMap<usize, Known> = operands.collect::<Vec<_>>().into_iter().map(|t| (t.id, self.read(r, &t, &call.place))).collect();
        let read = |t: &Tensor| known.get(&t.id).cloned().unwrap_or_else(|| Err("a tensor that is not read".into()));
        let results = apply(self.values, call, &outs.iter().map(|t| &**t).collect::<Vec<_>>(), &read);
        self.lanes[r].steps[step].makes = outs.iter().zip(&results).map(|(t, known)| self.held(t, known)).collect();
        for (t, known) in outs.iter().zip(results) {
            if written.iter().any(|w| w.id == t.id) {
                self.write(r, t, known.into());
            } else {
                self.lanes[r].put(t, known.into());
            }
        }
        for t in written.iter().filter(|t| outs.iter().all(|o| o.id != t.id)) {
            self.write(r, t, State::Unknown(format!("{} writes to it", call.op)));
        }
    }

    fn held(&self, t: &Tensor, known: &Known) -> Held {
        Held { dtype: t.dtype.clone(), shape: t.shape.clone(), cells: known.as_ref().map(|p| self.cells(p)).map_err(String::clone) }
    }

    fn cells(&self, p: &Piece) -> Cells {
        let value = self.values.get(p.of);
        let shown = |x: &Digit| value.axes.iter().find(|a| a.name == x.axis).map_or_else(String::new, |a| a.shown.clone());
        let at = p.fixed.iter().filter(|(f, _)| !p.dims.iter().flatten().any(|d| d.axis == f.axis)).map(|(f, n)| Along { axes: vec![shown(f)], start: *n, of: f.count, step: f.inner }).collect();
        let along = |d: &Vec<Digit>| {
            let axes = d.iter().map(shown).collect();
            let step = d.last().map_or(1, |x| x.inner);
            // the digit that says which piece it is counts more than those that the tensor has
            let fixed: Vec<_> = p.fixed.iter().filter(|(f, _)| d.iter().any(|x| x.axis == f.axis)).collect();
            match (&d[..], &fixed[..]) {
                (_, []) => Some(Along { axes, start: 0, of: size(d), step }),
                ([one], [(f, n)]) if f.inner == one.inner * one.count => Some(Along { axes, start: *n * one.count, of: one.count * f.count, step }),
                _ => None,
            }
        };
        Cells { value: p.of, along: if value.placed { p.dims.iter().map(along).collect() } else { None }, at, is_part: !p.sums.is_empty() }
    }

    fn end(&mut self) {
        for r in 0..self.lanes.len() {
            let lane = &self.lanes[r];
            match lane.log.events.last() {
                Some(Event::Finished) => {}
                Some(Event::Stopped { error }) => {
                    let text = format!("stopped: {error}");
                    self.say(r, "", text);
                }
                _ => self.leave_open(format!("what rank {r} did after its last line: it did not finish")),
            }
        }
        let mut open: Vec<_> = self.came.iter().filter(|((g, _), came)| came.len() < g.ranks.len()).map(|((g, _), came)| (came.clone(), g.ranks.clone())).collect();
        open.sort_unstable();
        for (came, ranks) in open {
            let missing: Vec<String> = ranks.iter().filter(|r| came.iter().all(|c| c.0 != **r)).map(|r| r.to_string()).collect();
            for (r, k) in came {
                let (at, place) = (self.lanes[r].sent[k].at(), self.lanes[r].sent[k].call.place.clone());
                self.say(r, &place, format!("is at the {at}, to which rank {} never comes", missing.join(" ")));
            }
        }
        for n in 0..self.lanes.iter().map(|l| l.results.len()).min().unwrap_or(0) {
            let Ok(all) = self.lanes.iter().map(|l| l.results[n].clone()).collect::<Result<Vec<_>, _>>() else { continue };
            let parts: Vec<&Piece> = all.iter().collect();
            if parts.iter().all(|p| !p.sums.is_empty())
                && Piece::reduced(&parts).is_ok_and(|p| p.sums.is_empty())
                && let Some(why) = self.because(&parts)
            {
                (0..self.lanes.len()).for_each(|r| self.say(r, "", format!("the results are the parts of one sum, which nothing adds up{why}")));
            }
        }
    }
}

#[cfg(test)]
mod tests;
