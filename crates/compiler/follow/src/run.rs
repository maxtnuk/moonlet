//! All ranks of a run together. Each is followed until it waits for others; then the calls that met are compared with the system.

use crate::compute::{Computer, elem, is_whole, joined, Known, Lost, Made, only_shapes, only_views, Step};
use crate::count::{all_is_shown, counted, Sent};
use crate::fit::{order, Said};
use crate::ir::{full, is_padded, Exchange, Moves, Program};
use crate::linear::Reader;
use crate::names::unpaired;
use crate::number::Compared;
use crate::log::{Arg, Call, Event, Group, Log, Tensor};
use crate::piece::{Digit, Piece, Unreduced};
use crate::point::look_equal;
use crate::replay::{compared, Node, Open, Verdict};
use crate::views::{Path, Views};
use crate::{Answer, Error, Finding};
use moonlet::Type;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

mod messages;

/// What is known of a tensor of one rank.
#[derive(Debug, Clone)]
enum State {
    Is(Vec<Piece>),
    Lost(Lost),
    /// No value of the system, but on the way to one.
    Step(Step),
    /// A collective writes to it, and the rank has not waited for that: the number of the call.
    Waiting(usize),
}

impl From<Made> for State {
    fn from(made: Made) -> State {
        match made {
            Made::Value(k) => k.into(),
            Made::Step(s) => State::Step(s),
        }
    }
}

impl From<Known> for State {
    fn from(k: Known) -> State {
        k.map_or_else(State::Lost, State::Is)
    }
}

/// A collective that a rank started.
struct Started {
    work: usize,
    call: Call,
    group: Group,
    /// How many of this group the rank started before.
    number: usize,
    reduce: Option<String>,
    /// `None` for a collective that is not understood.
    moves: Option<Moves>,
    sent: Option<Rc<Tensor>>,
    given: Known,
    /// What it sends, as far as it can be computed.
    node: Option<usize>,
    targets: Vec<Rc<Tensor>>,
    /// What the targets are afterwards, once all ranks were there.
    made: Option<Vec<Known>>,
    /// The same, to be computed.
    nodes: Vec<Option<usize>>,
    waited: bool,
    /// Another way than `wait` in which the program asked.
    asked: Option<String>,
}

struct Rank {
    log: Log,
    at: usize,
    states: HashMap<usize, State>,
    /// How each tensor can be computed. It is not there if that is not known.
    nodes: HashMap<usize, usize>,
    /// The tensors that share cells.
    memory: HashMap<usize, BTreeSet<usize>>,
    /// Which cells they share.
    views: Views,
    /// Memory that other libraries can write to, and how they got it.
    shared: HashMap<usize, Lost>,
    started: Vec<Started>,
    /// The inputs that the log names, and which tensor each is.
    given: BTreeMap<String, usize>,
    results: usize,
    done: HashSet<usize>,
    /// The exchanges by the numbers of the calls that did them.
    did: BTreeMap<usize, usize>,
}

pub(crate) struct Run<'a> {
    program: &'a Program,
    ranks: Vec<Rank>,
    /// Who came to a collective, with the number of the call there.
    came: HashMap<(Group, usize), Vec<(usize, usize)>>,
    found: Vec<Finding>,
    nodes: Vec<Node>,
    /// The results of which nothing is known for sure.
    open: Vec<Open>,
    /// Whether something else than a value is not known, such as how the run ended. Then equal cells do not help.
    unclear: bool,
    /// Whether the program read a number that comes from the inputs. With other inputs it would have been another one.
    read_numbers: bool,
    /// Whether an exchange was taken for one of the system that is made with `cut` or `join`, which may be another one. Then no later exchange is surely
    /// one too many, and none that is missing is surely left out.
    guessed: bool,
}

fn tensors(call: &Call, arg: &str) -> Vec<Rc<Tensor>> {
    call.arg(arg).tensors().into_iter().map(|(t, _)| t.clone()).collect()
}

/// What a collective is, what it sends, and the tensors that it writes to, if they are among its arguments.
fn understood(call: &Call) -> Option<(Moves, Rc<Tensor>, Vec<Rc<Tensor>>)> {
    // an option that is not known could change what it does
    if *call.arg("config") != Arg::None {
        return None;
    }
    let (moves, sent, targets) = match call.op.as_str() {
        "c10d::allreduce_" if *call.arg("sparse_indices") == Arg::None => (Moves::Reduce, "tensors", tensors(call, "tensors")),
        "c10d::allgather_" => (Moves::Gather, "input_tensors", tensors(call, "output_tensors")),
        "c10d::_allgather_base_" => (Moves::Gather, "input_tensor", tensors(call, "output_tensor")),
        "_c10d_functional::all_reduce" => (Moves::Reduce, "input", vec![]),
        "_c10d_functional::all_reduce_" => (Moves::Reduce, "input", tensors(call, "input")),
        "_c10d_functional::all_gather_into_tensor" => (Moves::Gather, "input", vec![]),
        _ => return None,
    };
    let [sent] = &tensors(call, sent)[..] else { return None };
    Some((moves, sent.clone(), targets))
}

fn lost(sure: bool, why: impl Into<String>, place: &str) -> Lost {
    Lost { why: why.into(), place: place.into(), sure, told: false, way: false, back: None }
}

/// Whether these are the same cells of two values with the same axes.
fn same_cells(p: &Piece, want: &Piece) -> bool {
    Piece { of: want.of, ..p.clone() }.same_but_for_single_cells(want)
}

impl<'a> Run<'a> {
    pub(crate) fn new(program: &'a Program, logs: Vec<Log>) -> Run<'a> {
        let rank = |log| Rank { log, at: 0, states: HashMap::new(), nodes: HashMap::new(), memory: HashMap::new(), views: Views::default(), shared: HashMap::new(), started: vec![], given: BTreeMap::new(), results: 0, done: HashSet::new(), did: BTreeMap::new() };
        Run { program, ranks: logs.into_iter().map(rank).collect(), came: HashMap::new(), found: vec![], nodes: vec![], open: vec![], unclear: false, read_numbers: false, guessed: false }
    }

    pub(crate) fn answer(mut self) -> Result<Answer, Error> {
        loop {
            let mut moved = false;
            for r in 0..self.ranks.len() {
                while self.step(r)? {
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        self.end();
        self.count();
        let equal = self.compute();
        let mut notes = self.orders();
        notes.extend(self.sums());
        self.found.iter_mut().for_each(|f| f.ranks.sort_unstable());
        // what is sure comes first
        self.found.sort_by_key(|f| !f.sure);
        Ok(match self.found.first() {
            None => Answer::Matches(notes),
            Some(f) if f.sure => Answer::Different(self.found),
            Some(_) if equal => Answer::LooksEqual(self.found),
            Some(_) => Answer::Unclear(self.found),
        })
    }

    fn say(&mut self, sure: bool, rank: usize, place: &str, text: impl Into<String>) {
        self.unclear |= !sure;
        self.say_of_value(sure, rank, place, text);
    }

    /// What is said of a value, or of how it was computed. If it is not sure, the cells of the results can still tell.
    /// Ranks that do the same are said together.
    fn say_of_value(&mut self, sure: bool, rank: usize, place: &str, text: impl Into<String>) {
        let text = text.into();
        match self.found.iter_mut().find(|f| f.sure == sure && f.place == place && f.text == text) {
            Some(f) if f.ranks.contains(&rank) => {}
            Some(f) => f.ranks.push(rank),
            None => self.found.push(Finding { sure, ranks: vec![rank], place: place.into(), text }),
        }
    }

    /// Computes the results of which nothing is known for sure, and says which cells are others than in the system. Whether all are equal.
    fn compute(&mut self) -> bool {
        // an input that is missing can be a number in the text of the program
        let given = self.ranks.iter().enumerate().all(|(k, r)| self.program.names_of(k).all(|n| r.given.contains_key(n)));
        if self.read_numbers || !given || self.found.iter().any(|f| f.sure) {
            return false;
        }
        let open = std::mem::take(&mut self.open);
        let cells = compared(self.program, &self.nodes, &open);
        for (o, c) in open.iter().zip(&cells) {
            if let Verdict::Different(text) = c {
                self.say(true, o.rank, &o.place, text);
            }
        }
        !self.unclear && !open.is_empty() && cells.iter().all(|c| *c == Verdict::Equal)
    }

    fn node(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// The next event of a rank. `false` if it has to wait for others, or is at the end.
    fn step(&mut self, r: usize) -> Result<bool, Error> {
        let rank = &mut self.ranks[r];
        let Some(event) = rank.log.events.get(rank.at).cloned() else { return Ok(false) };
        match event {
            Event::Input { name, tensor, start, axes } => self.input(r, &name, &tensor, start, axes)?,
            Event::Begin { work, call, group, reduce } => self.begin(r, work, call, group, reduce),
            Event::Began { work, out } => {
                let Some(k) = rank.started.iter().position(|s| s.work == work) else { return Err(Error::Work { rank: r, work }) };
                if rank.started[k].targets.is_empty() {
                    for (t, _) in out.tensors() {
                        rank.started[k].targets.push(t.clone());
                        rank.put(t, State::Waiting(k));
                    }
                }
            }
            Event::Waited { work } => {
                let Some(k) = rank.started.iter().position(|s| s.work == work) else { return Err(Error::Work { rank: r, work }) };
                if !rank.waited(k) {
                    return Ok(false);
                }
            }
            Event::Asked { work, how } => rank.started.iter_mut().filter(|s| s.work == work).for_each(|s| s.asked = Some(how.clone())),
            Event::Op { call, out } => {
                // these wait for the collective that makes the tensor
                if matches!(call.op.as_str(), "_c10d_functional::wait_tensor" | "_c10d_functional::_wrap_tensor_autograd") {
                    let t = call.args.first().and_then(|a| a.1.tensor()).map(|t| t.id);
                    if let Some(State::Waiting(k)) = t.and_then(|t| rank.states.get(&t)).cloned()
                        && !rank.waited(k)
                    {
                        return Ok(false);
                    }
                }
                self.op(r, &call, &out);
            }
            Event::Result { tensor, place } => self.result(r, &tensor, &place)?,
            Event::Stopped { .. } | Event::Finished => {}
        }
        self.ranks[r].at += 1;
        Ok(true)
    }

    fn input(&mut self, r: usize, name: &str, t: &Rc<Tensor>, start: Option<Vec<usize>>, axes: Option<Vec<String>>) -> Result<(), Error> {
        let p = self.program;
        // whichever is right, the other one is not, and what is computed from it would look wrong
        let twice = self.ranks[r].given.iter().find_map(|(n, id)| match (n == name, *id == t.id) {
            (true, false) => Some(format!("the log gives the name {name} to two tensors")),
            (false, true) => Some(format!("the log gives two names to one tensor: {n} and {name}")),
            _ => None,
        });
        self.ranks[r].given.insert(name.into(), t.id);
        if let Some(text) = twice {
            self.say(false, r, "", text);
            self.ranks[r].write(t, State::Lost(Lost { told: true, ..lost(false, format!("the input {name}"), "") }), "");
            return Ok(());
        }
        // a name that the system does not have is said at the end, with all others
        let (mut pieces, mut sure) = (vec![], p.loads.contains_key(name));
        let mut loads = p.loaded(name, r);
        if loads.is_empty() && sure {
            // it is the same value there, but the system does not say what this rank does with it
            self.say(false, r, "", format!("the run reads {name}, which only other devices load in the system"));
            loads = p.loads[name].iter().collect();
        }
        for (id, ty) in loads {
            let mut piece = p.piece(*id, ty, r)?;
            let order = match order(ty, &piece.shape(), Said { shape: &t.shape, start: start.as_deref(), axes: axes.as_deref() }) {
                Ok(order) => order,
                Err(e) => {
                    sure &= e.sure();
                    self.say(e.sure(), r, "", format!("the input {name} {e}"));
                    continue;
                }
            };
            piece.dims = order.iter().map(|k| piece.dims[*k].clone()).collect();
            let cells = p.start(ty, r)?;
            let want: Vec<usize> = order.iter().map(|k| cells[*k]).collect();
            if elem(&t.dtype) != ty.elem.to_string() && !(is_whole(elem(&t.dtype)) && is_whole(&ty.elem.to_string())) {
                self.say(true, r, "", format!("the input {name} is {}, and {} in the system", elem(&t.dtype), ty.elem));
            } else if start.as_ref().is_some_and(|s| *s != want) {
                self.say(true, r, "", format!("its piece of {name} begins at {:?}, and at {want:?} in the system", start.as_ref().expect("it was there")));
            } else {
                pieces.push(piece);
            }
        }
        // a program that does not say where its piece begins has the one that the system gives this device
        let known = pieces.first().cloned();
        let state = if pieces.is_empty() { State::Lost(Lost { told: true, ..lost(sure, format!("the input {name}"), "") }) } else { State::Is(p.alike(pieces)) };
        let node = known.map(|p| self.node(Node::Known(p)));
        let alone = self.ranks[r].is_alone(t);
        self.ranks[r].views.begin(t, alone);
        self.write(r, t, state, "", node);
        Ok(())
    }

    /// The cells of `t` change, and `node` says to which ones. So do those of the first tensor of its memory, if it is known how `t` comes from that.
    fn write(&mut self, r: usize, t: &Tensor, state: State, place: &str, node: Option<usize>) {
        let rank = &mut self.ranks[r];
        let path = rank.views.path(t).cloned();
        let before = path.as_ref().and_then(|p| rank.nodes.get(&p.first.id).copied());
        rank.write(t, state, place);
        let Some(value) = node else { return };
        rank.nodes.insert(t.id, value);
        if let (Some(Path { first, views }), Some(into)) = (path, before)
            && !views.is_empty()
        {
            let node = self.node(Node::Written { rank: r, into, views, value, out: first.clone() });
            self.ranks[r].nodes.insert(first.id, node);
        }
    }

    /// How a tensor can be computed. If it was written through another one, it is a view of the first tensor of its memory once more.
    fn node_of(&mut self, r: usize, t: &Tensor) -> Option<usize> {
        let rank = &self.ranks[r];
        if rank.shared.contains_key(&t.memory) {
            return None;
        }
        if let Some(node) = rank.nodes.get(&t.id) {
            return Some(*node);
        }
        let Path { first, views } = rank.views.path(t)?.clone();
        let mut node = *rank.nodes.get(&first.id)?;
        for v in views {
            let reads = Rc::new(HashMap::from([(v.of()?.id, node)]));
            node = self.node(Node::Op { rank: r, call: v.call, outs: v.outs, which: v.which, reads });
        }
        self.ranks[r].nodes.insert(t.id, node);
        Some(node)
    }

    fn op(&mut self, r: usize, call: &Call, out: &Arg) {
        let rank = &mut self.ranks[r];
        let made: Vec<Rc<Tensor>> = out.tensors().into_iter().map(|t| t.0.clone()).collect();
        let memory = &rank.memory;
        rank.views.made(call, &made, |t| memory.get(&t.memory).is_none_or(|all| all.iter().all(|id| *id == t.id)));
        let of = call.args.first().and_then(|a| a.1.tensor()).and_then(|t| rank.states.get(&t.id)).cloned();
        if let Some(State::Waiting(k)) = of
            && let Some((_, op)) = call.op.split_once("::")
            && (only_views(op) || only_shapes(op))
        {
            // nothing is read yet, and what will come has the shape from before
            let state = if only_views(op) { State::Waiting(k) } else { State::Lost(lost(false, format!("{} before it is waited for", call.op), &call.place)) };
            out.tensors().into_iter().for_each(|(t, _)| rank.put(t, state.clone()));
            return;
        }
        let operands: Vec<Rc<Tensor>> = call.args.iter().flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone()).collect();
        let reads: HashMap<usize, usize> = operands.iter().filter_map(|t| Some((t.id, self.node_of(r, t)?))).collect();
        let rank = &self.ranks[r];
        let get = |t: &Tensor| rank.read(t, &call.place, self.program, Reader::Other);
        let outs: Vec<(Rc<Tensor>, bool)> = out.tensors().into_iter().map(|(t, w)| (t.clone(), w)).collect();
        let step = |t: &Tensor| rank.step(t);
        // the weights of an attention in one call are read by its product alone
        let weighs = !call.op.ends_with("softmax") || rank.log.only_weighs(rank.at);
        let computer = Computer { program: self.program, call, rank: rank.log.rank, get: &get, step: &step, weighs };
        // whatever is no tensor is a number, or cells that another library has now
        let read = outs.is_empty() && !matches!(out, Arg::None) || call.op.starts_with("torch::");
        let read = read && operands.iter().any(|t| computer.cells(t).is_none());
        let results = computer.results(&outs.iter().map(|(t, _)| &**t).collect::<Vec<_>>());
        self.read_numbers |= read;
        if call.op.starts_with("torch::") {
            for (t, _) in call.args.iter().flat_map(|(_, a)| a.tensors()) {
                let e = lost(false, format!("memory that is shared with other libraries since {}", call.op), &call.place);
                self.ranks[r].shared.entry(t.memory).or_insert(e);
            }
            return;
        }
        let written: Vec<Rc<Tensor>> = call.written().into_iter().cloned().collect();
        for t in written.iter().filter(|_| !only_shapes(call.op.strip_prefix("aten::").unwrap_or(&call.op))) {
            for s in self.ranks[r].started.iter().filter(|s| !s.waited && s.asked.is_none()) {
                if s.moves.is_some() && s.sent.iter().chain(&s.targets).any(|x| x.memory == t.memory) {
                    let text = format!("writes to a tensor of the {} at {}, for which it has not waited", s.name(), s.call.place);
                    self.say(true, r, &call.place, text);
                    break;
                }
            }
        }
        let (call_, reads) = (Rc::new(call.clone()), Rc::new(reads));
        let all: Rc<Vec<Rc<Tensor>>> = Rc::new(outs.iter().map(|o| o.0.clone()).collect());
        for (which, ((t, _), known)) in outs.iter().zip(results).enumerate() {
            let state: State = known.into();
            let node = match &state {
                State::Is(all) if let Some(p) = all.iter().find(|p| p.sums.is_empty() && p.shape() == t.shape) => Node::Known(p.clone()),
                _ => Node::Op { rank: r, call: call_.clone(), outs: all.clone(), which, reads: reads.clone() },
            };
            // an operand that is not known makes this one unknown too
            let node = (matches!(node, Node::Known(_)) || operands.iter().all(|t| reads.contains_key(&t.id))).then(|| self.node(node));
            if written.iter().any(|w| w.id == t.id) {
                self.write(r, t, state, &call.place, node);
            } else {
                let rank = &mut self.ranks[r];
                rank.put(t, state);
                node.and_then(|n| rank.nodes.insert(t.id, n));
            }
        }
        let rank = &mut self.ranks[r];
        for t in written.iter().filter(|t| outs.iter().all(|(o, _)| o.id != t.id)) {
            rank.write(t, State::Lost(lost(false, format!("{} writes to it", call.op), &call.place)), &call.place);
        }
    }

    fn begin(&mut self, r: usize, work: usize, call: Call, group: Group, reduce: Option<String>) {
        let rank = &mut self.ranks[r];
        let k = rank.started.len();
        let number = rank.started.iter().filter(|s| s.group == group && !s.is_message()).count();
        let mut s = Started { work, group: group.clone(), number, reduce, moves: None, sent: None, given: Err(lost(false, "", &call.place)), node: None, targets: vec![], made: None, nodes: vec![], waited: false, asked: None, call };
        if let Some((moves, sent, targets)) = understood(&s.call) {
            s.given = rank.read(&sent, &s.call.place, self.program, Reader::Exchange(moves));
            s.node = self.node_of(r, &sent);
            (s.moves, s.sent, s.targets) = (Some(moves), Some(sent), targets);
        } else if s.call.op != "c10d::send" {
            // it could write to any of them
            s.targets = s.call.args.iter().flat_map(|(_, a)| a.tensors()).map(|(t, _)| t.clone()).collect();
        }
        let message = s.message();
        if let (Some((sends, ..)), [t]) = (message, &tensors(&s.call, "tensors")[..]) {
            (s.moves, s.sent) = (Some(Moves::Send), Some(t.clone()));
            if sends {
                s.given = self.ranks[r].read(t, &s.call.place, self.program, Reader::Other);
                s.node = self.node_of(r, t);
                // whether it has to wait for the other one depends on the library
                s.made = Some(vec![]);
            }
        }
        let rank = &mut self.ranks[r];
        for t in &s.targets {
            rank.write(t, State::Waiting(k), &s.call.place);
        }
        let (alone, place) = (s.is_message(), s.call.place.clone());
        let (known, text) = (s.moves.is_some(), format!("{} is not understood here", s.name()));
        rank.started.push(s);
        if alone && known {
            return self.message(r, k);
        }
        if alone {
            self.say(false, r, &place, text);
            return self.finish(&[(r, k)], |place, _| Err(Lost { told: true, ..lost(false, "a message", place) }));
        }
        let came = self.came.entry((group.clone(), number)).or_default();
        came.push((r, k));
        if came.len() == group.ranks.len() {
            let mut calls = came.clone();
            // in the order of the group
            calls.sort_by_key(|(r, _)| group.ranks.iter().position(|x| x == r));
            self.meet(&calls);
        }
    }

    /// All ranks of a group came to a collective.
    fn meet(&mut self, calls: &[(usize, usize)]) {
        let of = |(r, k): &(usize, usize)| &self.ranks[*r].started[*k];
        let first = of(&calls[0]);
        let places: Vec<String> = calls.iter().map(|c| of(c).call.place.clone()).collect();
        let ranks: Vec<usize> = calls.iter().map(|c| c.0).collect();
        let kind = |s: &Started| (s.moves, s.reduce.clone(), s.sent.as_ref().map(|t| (t.shape.clone(), t.dtype.clone())), if s.moves.is_none() { s.call.op.clone() } else { String::new() });
        let told = |place: &str| Lost { told: true, ..lost(true, "a collective", place) };
        if calls.iter().any(|c| kind(of(c)) != kind(first)) {
            let each: Vec<String> = calls.iter().map(|c| format!("rank {} has {} at {}", c.0, self.describe(of(c)), of(c).call.place)).collect();
            let text = format!("calls that do not fit met, number {} of group {}: {}", first.number, first.group.name, each.join(", "));
            // a list with a place for each piece can have places of several sizes. NCCL does this, and gloo fails
            let shapes = |all: &[Rc<Tensor>]| all.iter().map(|t| (t.shape.clone(), t.dtype.clone())).collect::<Vec<_>>();
            let sent: Vec<Rc<Tensor>> = calls.iter().filter_map(|c| of(c).sent.clone()).collect();
            let uneven = calls.iter().all(|c| of(c).moves == Some(Moves::Gather) && shapes(&of(c).targets) == shapes(&sent));
            ranks.iter().for_each(|r| self.say(!uneven, *r, "", text.clone()));
            return self.finish(calls, |place, _| Err(Lost { sure: !uneven, ..told(place) }));
        }
        let Some(moves) = first.moves else {
            // it moves nothing, and every rank waits for all others in the same place
            if first.call.op != "c10d::barrier" {
                let text = format!("{} is not understood here", first.name());
                calls.iter().zip(&places).for_each(|(c, place)| self.say(false, c.0, place, text.clone()));
            }
            return self.finish(calls, |place, _| Err(Lost { sure: false, ..told(place) }));
        };
        if calls.iter().any(|c| of(c).given.is_err()) {
            let all: Vec<_> = calls.iter().filter_map(|c| Some((c.0, of(c).call.place.clone(), of(c).given.clone().err()?))).collect();
            let sure = all.iter().all(|x| x.2.sure);
            for (r, place, e) in all.into_iter().filter(|x| !x.2.told) {
                self.say_of_value(e.sure, r, &place, format!("{} of something else than the system has: {}", moves.name(), because(&e, &place)));
            }
            return self.finish(calls, |place, _| Err(Lost { sure, ..told(place) }));
        }
        let given: Vec<Vec<Piece>> = calls.iter().map(|c| of(c).given.clone().expect("no error")).collect();
        let result = match moves {
            Moves::Reduce => self.reduce(first.reduce.as_deref(), &given),
            Moves::Gather | Moves::Send => Ok(given[0].iter().filter(|p| given.iter().all(|g| like(g, p, false).is_some())).cloned().collect()),
        };
        let result = result.and_then(|all: Vec<Piece>| if all.is_empty() { Err(None) } else { Ok(all) });
        let all = match result {
            Ok(all) => all,
            Err(why) => {
                let names: Vec<String> = given.iter().map(|g| self.program.name(&g[0])).collect();
                let one = names.iter().all(|n| *n == names[0]);
                let text = why.unwrap_or_else(|| {
                    if one {
                        let line = self.program.exchanges.iter().find(|x| x.moves == moves && given[0].iter().any(|g| g.of == x.of));
                        let system = line.map_or(String::new(), |x| format!("; {} of the system is over the ranks {:?}", x.line, x.groups[ranks[0]]));
                        return format!("{} of {} over the ranks {ranks:?}, which have different pieces of it{system}", moves.name(), names[0]);
                    }
                    let each: Vec<String> = calls.iter().zip(&names).map(|(c, n)| format!("rank {} gives {n} at {}", c.0, of(c).call.place)).collect();
                    format!("number {} of group {} puts different values together: {}. The shapes are equal, so nothing fails", first.number, first.group.name, each.join(", "))
                });
                let sure = one || !given.iter().flatten().any(|g| self.program.parted[g.of]);
                ranks.iter().zip(&places).for_each(|(r, place)| self.say_of_value(sure, *r, if one { place } else { "" }, text.clone()));
                return self.finish(calls, |place, _| Err(Lost { sure, ..told(place) }));
            }
        };
        self.compare(calls, &places, moves, &all, &given);
        match moves {
            Moves::Reduce => self.finish(calls, |_, _| Ok(all.clone())),
            Moves::Gather | Moves::Send => {
                let program = self.program;
                self.finish(calls, |place, (k, t, n)| {
                    // one tensor for each rank, or one for all
                    if n > 1 || given.len() == 1 && t.shape == given[0][0].shape() {
                        return Ok(given[k].clone());
                    }
                    let row = |p: &Piece| if p.dims.is_empty() { p.viewed(&[1]) } else { Some(p.clone()) };
                    let whole = joined(program, &given, row, 0).map_err(|(sure, why)| lost(sure, why, place))?;
                    let whole: Vec<Piece> = whole.iter().filter_map(|p| p.viewed(&t.shape)).collect();
                    if whole.is_empty() { Err(lost(false, format!("the shape {:?} of what is gathered", t.shape), place)) } else { Ok(whole) }
                });
            }
        }
    }

    /// What the ranks have after they added their parts. The error says why that is nothing of the system; `None` if they are different values.
    fn reduce(&self, how: Option<&str>, given: &[Vec<Piece>]) -> Result<Vec<Piece>, Option<String>> {
        let (mut all, mut why) = (vec![], None);
        for p in &given[0] {
            let Some(parts) = given.iter().map(|g| like(g, p, true)).collect::<Option<Vec<_>>>() else { continue };
            match Piece::reduced(&parts) {
                Ok(p) => all.push(p),
                Err(e) => _ = why.get_or_insert((p, e)),
            }
        }
        if let Some(p) = all.first() {
            let name = self.program.name(p);
            return match how {
                Some("sum") => Ok(all),
                Some(other) => Err(Some(format!("all_reduce computes {other}, and {name} is a sum"))),
                None => Err(Some(format!("all_reduce, but the log does not say how it combines the parts of {name}"))),
            };
        }
        let n = given.len();
        Err(why.map(|(p, e)| {
            let name = self.program.name(p);
            match e {
                Unreduced::Whole => format!("all_reduce of {name}, which every rank has whole, so it is counted {n} times"),
                Unreduced::Twice => format!("all_reduce of {name} over ranks that have the same part of the sum, so it is counted several times"),
                Unreduced::Missing => format!("all_reduce of {name} over ranks that have no complete share of the sum"),
                Unreduced::Other => format!("all_reduce of different parts of {name}"),
            }
        }))
    }

    /// Whether the system has this exchange.
    fn compare(&mut self, calls: &[(usize, usize)], places: &[String], moves: Moves, all: &[Piece], given: &[Vec<Piece>]) {
        let sorted = |v: &[usize]| v.iter().copied().collect::<BTreeSet<_>>();
        let (p, ranks) = (self.program, calls.iter().map(|c| c.0).collect::<Vec<_>>());
        let lines = || p.exchanges.iter().enumerate().filter(|(_, x)| x.moves == moves && !x.groups[ranks[0]].is_empty() && all.iter().any(|a| a.of == x.of));
        let open: Vec<(usize, &Exchange)> = lines().filter(|(k, _)| !self.ranks[ranks[0]].done.contains(k)).collect();
        let group = |x: &Exchange| ranks.iter().all(|r| sorted(&x.groups[*r]) == sorted(&ranks));
        let pieces = |x: &Exchange| ranks.iter().zip(given).all(|(r, g)| g.iter().any(|a| a.of == x.of && a.fixed == x.pieces[*r]));
        let line = open.iter().find(|(_, x)| group(x) && pieces(x)).or_else(|| open.iter().find(|(_, x)| group(x))).or(open.first());
        // the numbers can come after the exchange, and what comes then is compared. Two formulas can also be the same
        let later = |x: &Exchange| x.moves == moves && all.iter().any(|a| p.chains.alike(a.of, x.of) || look_equal(p, a.of, x.of) == Some(true)) && ranks.iter().zip(given).all(|(r, g)| g[0].fixed == x.pieces[*r]) && group(x);
        let later = if line.is_none() && lines().next().is_none() { p.exchanges.iter().enumerate().find(|(k, x)| later(x) && !self.ranks[ranks[0]].done.contains(k)) } else { None };
        // a value that is cut or joined can be this one in another form
        let parted = |x: &Exchange| all.iter().any(|a| (p.parted[a.of] || p.parted[x.of]) && look_equal(p, a.of, x.of) != Some(false));
        let guess = || p.exchanges.iter().enumerate().find(|(k, x)| x.moves == moves && group(x) && parted(x) && !self.ranks[ranks[0]].done.contains(k));
        if later.is_none() && !line.is_some_and(|(_, x)| group(x) && pieces(x)) && let Some((k, x)) = guess() {
            let text = format!("{} of {}, which can be {} of the system: {} is made with cut or join", moves.name(), p.name(&given[0][0]), x.line, x.reads);
            self.guessed = true;
            for (r, place) in ranks.iter().zip(places) {
                self.ranks[*r].done.insert(k);
                self.say_of_value(false, *r, place, text.clone());
            }
            return;
        }
        let line = line.or(later.as_ref());
        let text = match line {
            Some((_, x)) if later.is_some() => Some(format!("{} of {}, and of {} in the system, which is not the same formula", moves.name(), p.name(&given[0][0]), x.reads)),
            None if lines().next().is_some() => Some(format!("{} of {} once more than in the system", moves.name(), p.name(&given[0][0]))),
            None => Some(format!("{} of {}, which the system does not do", moves.name(), p.name(&given[0][0]))),
            Some((_, x)) if !group(x) => Some(format!("{} is over the ranks {ranks:?}, and over {:?} in the system", x.line, x.groups[ranks[0]])),
            Some((_, x)) if !pieces(x) => Some(format!("{} gets another piece of {} than in the system", x.line, x.reads)),
            Some(_) => None,
        };
        // pieces of an axis that is padded are cut in another way if the run does not pad it
        let padded = line.is_some_and(|(_, x)| x.padded);
        if let Some((k, _)) = line {
            for (r, call) in calls {
                self.ranks[*r].done.insert(*k);
                self.ranks[*r].did.insert(*call, *k);
            }
        }
        if let Some(text) = text {
            ranks.iter().zip(places).for_each(|(r, place)| self.say_of_value(later.is_none() && !padded && !self.guessed, *r, place, text.clone()));
        }
    }

    /// `made` gets the place of the call, and the number of the target, the target and how many there are.
    fn finish(&mut self, calls: &[(usize, usize)], made: impl Fn(&str, (usize, &Tensor, usize)) -> Known) {
        let sent: Vec<&Started> = calls.iter().map(|(r, k)| &self.ranks[*r].started[*k]).collect();
        let kind = |s: &Started| (s.moves, s.reduce.clone(), s.sent.as_ref().map(|t| (t.shape.clone(), t.dtype.clone())));
        let one = calls.len() == sent[0].group.ranks.len() && sent.iter().all(|s| kind(s) == kind(sent[0]));
        let parts: Vec<Option<usize>> = sent.iter().map(|s| s.node.filter(|_| one)).collect();
        for (r, k) in calls {
            let s = &mut self.ranks[*r].started[*k];
            let n = s.targets.len();
            s.made = Some(if n == 0 {
                // it is only known later which tensor this makes, and then there is one
                vec![s.sent.as_ref().map_or_else(|| Err(lost(false, "a collective", &s.call.place)), |t| {
                    let ranks = if s.moves == Some(Moves::Gather) { s.group.ranks.len() } else { 1 };
                    let mut shape = if t.shape.is_empty() { vec![1] } else { t.shape.clone() };
                    shape[0] *= ranks;
                    let out = if ranks == 1 { (**t).clone() } else { Tensor { shape, ..(**t).clone() } };
                    made(&s.call.place, (0, &out, 1))
                })]
            } else {
                s.targets.iter().enumerate().map(|(j, t)| made(&s.call.place, (j, t, n))).collect()
            });
            let whole: Vec<Tensor> = match (&s.sent, n) {
                (Some(t), 0) => {
                    let mut shape = if t.shape.is_empty() { vec![1] } else { t.shape.clone() };
                    shape[0] *= if s.moves == Some(Moves::Gather) { parts.len() } else { 1 };
                    vec![Tensor { shape: if s.moves == Some(Moves::Gather) { shape } else { t.shape.clone() }, ..(**t).clone() }]
                }
                _ => s.targets.iter().map(|t| (**t).clone()).collect(),
            };
            s.nodes = whole.iter().enumerate().map(|(j, t)| {
                // a tensor for each rank has only what that one sent
                let own = if s.moves == Some(Moves::Gather) && n > 1 { parts.get(j..=j)? } else { &parts[..] };
                let node = Node::met(s.moves?, s.reduce.as_deref(), own, t)?;
                self.nodes.push(node);
                Some(self.nodes.len() - 1)
            }).collect();
        }
    }

    fn describe(&self, s: &Started) -> String {
        let what = s.given.as_ref().map_or("another value".into(), |g| self.program.name(&g[0]));
        let shape = s.sent.as_ref().map_or(String::new(), |t| format!(" {}{:?}", elem(&t.dtype), t.shape));
        format!("{} of {what}{shape}", s.name())
    }

    fn result(&mut self, r: usize, t: &Tensor, place: &str) -> Result<(), Error> {
        let (all, k) = (self.program.returned(r), self.ranks[r].results);
        self.ranks[r].results += 1;
        // a program can say its only result several times
        let Some((id, name, ty)) = all.get(if all.len() == 1 { 0 } else { k }) else {
            self.say(false, r, place, format!("this is result number {}, but the system returns {}", k + 1, all.len()));
            return Ok(());
        };
        let known = self.ranks[r].read(t, place, self.program, Reader::Result(*id));
        let (want, kept) = (self.program.piece(*id, ty, r)?, self.program.kept(ty, r)?);
        let padded = is_padded(ty);
        // where the axis is not divided, the value can be there without the padding
        let bare = Piece { dims: ty.axes.iter().zip(&kept).map(|(a, n)| full(a.name.as_str(), *n)).collect(), ..want.clone() };
        let cells = |shape: &[usize]| shape.iter().product::<usize>();
        let node = self.node_of(r, t);
        let sizes = |ty: &Type| Ok([cells(&self.program.kept(ty, r)?), cells(&self.program.machine.local_shape(ty)?)]);
        let sizes = all.iter().map(|(_, _, ty)| sizes(ty)).collect::<Result<Vec<_>, Error>>()?;
        let open = |run: &mut Self| match node {
            Some(node) => run.open.push(Open { rank: r, place: place.into(), name: name.to_string(), node, want: want.clone(), kept: kept.clone() }),
            None => run.unclear = true,
        };
        match known {
            // the names of several results can be in another order
            Err(_) if !sizes.as_flattened().contains(&cells(&t.shape)) => {
                self.say(true, r, place, format!("the result has {} cells, and {name} has {} in the system", cells(&t.shape), cells(&kept)));
            }
            Err(e) if e.told => open(self),
            Err(e) => {
                open(self);
                self.say_of_value(e.sure, r, place, format!("the result is not {name}: {}", because(&e, place)));
            }
            Ok(all) if all.iter().any(|p| p.same_but_for_single_cells(&bare)) => {}
            Ok(_) if padded => {
                open(self);
                self.say_of_value(false, r, place, format!("the result {name} is padded in the system, {ty}, so only its cells are compared"));
            }
            // `flatten` and `view` keep the order, and a system has names for axes and not a shape
            Ok(all) if all.iter().any(|p| p.same_in_a_row(&want)) => self.say(false, r, place, format!("the result is {name} in another shape")),
            Ok(all) => {
                let text = match all.iter().find(|p| p.of == *id) {
                    Some(p) if !p.sums.is_empty() => format!("the result is {}, before the ranks added up their parts", self.program.name(p)),
                    Some(p) if p.dims.iter().flatten().any(Digit::is_copy) => format!("the result is {name} with some of its cells repeated"),
                    Some(p) if p.fixed != want.fixed => format!("the result is another piece of {name} than in the system"),
                    Some(_) => format!("the result is {name} with its cells in another order"),
                    None => format!("the result is {}, and {name} in the system", self.program.name(&all[0])),
                };
                // the same numbers in a type that has all of them, which the system only makes larger at the end
                let e = &self.program.whole.all()[*id];
                let wide = |from: &str, to: &str| matches!((from, to), ("bf16" | "f16", "f32" | "f64") | ("f32", "f64"));
                if e.op == "convert" && all.iter().any(|p| p.of == e.reads[0] && p.sums.is_empty() && wide(&self.program.whole.all()[p.of].elem, &e.elem) && same_cells(p, &want)) {
                    self.say(false, r, place, format!("{text}, which has the same cells in {}", e.elem));
                    return Ok(());
                }
                // (x · 2) ⊙ w and (x ⊙ w) · 2 are two values of the system, and the same
                let chains = &self.program.chains;
                let same = all.iter().any(|p| p.of != *id && chains.alike(p.of, *id) && {
                    let (own, want) = (chains.from(p.of), chains.from(*id));
                    own.0 != want.0 || own.1.compared(&e.elem, &want.1) != Compared::Different
                });
                // the program can only have named its results in another order
                let returned = all.iter().any(|p| p.of != *id && self.program.returns.iter().any(|(other, ..)| p.of == *other));
                // and two formulas can be the same, above all if one of them has an infinite number
                let equal = all.iter().any(|p| p.of != *id && look_equal(self.program, p.of, *id) != Some(false));
                let equal = equal || self.program.infinite && all.iter().all(|p| p.of != *id);
                if returned {
                    self.unclear = true;
                } else if same || equal {
                    open(self);
                }
                self.say_of_value(!same && !returned && !equal, r, place, text);
            }
        }
        Ok(())
    }

    /// What is left when no rank can go on.
    fn end(&mut self) {
        for r in 0..self.ranks.len() {
            self.alone(r);
        }
        for r in 0..self.ranks.len() {
            let rank = &self.ranks[r];
            let (finished, stopped) = match rank.log.events.last() {
                Some(Event::Finished) => (true, None),
                Some(Event::Stopped { error }) => (false, Some(error.clone())),
                _ => (false, None),
            };
            if !finished {
                self.say(false, r, "", format!("did not finish: {}", stopped.unwrap_or_else(|| "its log just ends".into())));
                continue;
            }
            if rank.at < rank.log.events.len() {
                continue; // it waits for others, which is said already
            }
            let wrong = rank.went_wrong();
            let missing: Vec<(bool, String)> = (0..self.program.exchanges.len()).filter(|k| !rank.done.contains(k) && self.program.exchanges[*k].groups[r].len() > 1).map(|k| {
                let x = &self.program.exchanges[k];
                // a program can do the same with messages that the system does not have
                (!wrong && !self.guessed && !rank.has_other_messages(), format!("never does {}: {} of {}", x.line, x.moves.name(), x.reads))
            }).collect();
            let (results, unpaired) = (rank.results, unpaired(self.program.names_of(r), rank.given.keys().filter(|n| !self.program.loads.contains_key(*n) || !self.program.loaded(n, r).is_empty())));
            // it says why the rest is not understood
            if let Some(text) = unpaired {
                self.say(false, r, "", text);
            }
            for (sure, text) in missing {
                if sure || self.found.is_empty() {
                    self.say(sure, r, "", text);
                }
            }
            match &self.program.returned(r)[..] {
                [_] if results > 0 => {}
                [_] => self.say(false, r, "", "the log does not say which tensor is the result"),
                all => {
                    let left: Vec<String> = all.iter().skip(results).map(|(_, v, _)| v.to_string()).collect();
                    if !left.is_empty() {
                        self.say(false, r, "", format!("the log does not say which tensor is the result {}", left.join(", ")));
                    }
                }
            }
        }
    }

    /// The calls of the ranks of which it is not known which lines they are, by their number. This is said first.
    fn count(&mut self) {
        // what is known to be wrong already says more than a number
        if self.found.iter().any(|f| f.sure) {
            return;
        }
        let mut all = vec![];
        for (r, rank) in self.ranks.iter().enumerate() {
            if rank.at < rank.log.events.len() || rank.log.events.last() != Some(&Event::Finished) || !rank.went_wrong() {
                continue;
            }
            // another one could be several of these at once, and that it is not understood is said already
            if rank.started.iter().any(|s| s.moves.is_none() && s.call.op != "c10d::barrier") {
                continue;
            }
            let mut run = vec![];
            for s in &rank.started {
                if let (Some(moves), Some(sent)) = (s.moves, &s.sent) {
                    let ranks = s.message().map_or_else(|| s.group.ranks.iter().copied().collect(), |(_, other, _)| [r, other].into());
                    run.push((Sent { moves, ranks, cells: sent.shape.iter().product() }, &**sent));
                }
            }
            let complete = rank.shared.is_empty() && all_is_shown(&rank.log);
            all.extend(counted(self.program, r, &run, complete).into_iter().map(|(sure, text)| (r, sure, text)));
        }
        let before = std::mem::take(&mut self.found);
        for (r, sure, text) in all {
            self.say_of_value(sure, r, "", text);
        }
        self.found.extend(before);
    }

    /// A rank that waits for others which do not come.
    fn alone(&mut self, r: usize) {
        for k in 0..self.ranks[r].started.len() {
            let s = &self.ranks[r].started[k];
            if s.message().is_some() && s.moves.is_some() {
                self.unmet(r, k);
                continue;
            }
            if s.made.is_some() {
                continue;
            }
            let (what, place, group) = (self.describe(s), s.call.place.clone(), s.group.clone());
            let came: HashSet<usize> = self.came[&(group.clone(), s.number)].iter().map(|c| c.0).collect();
            for other in group.ranks.iter().filter(|x| !came.contains(x)) {
                let o = &self.ranks[*other];
                let waits = o.started.iter().find(|s| s.made.is_none()).map(|s| format!("rank {other} waits in {} at {}", self.describe(s), s.call.place));
                let (sure, why) = match (waits, o.log.events.last()) {
                    (Some(waits), _) => (true, waits),
                    (None, Some(Event::Finished)) => (true, format!("rank {other} finished without it")),
                    (None, Some(Event::Stopped { error })) => (true, format!("rank {other} never came: {error}")),
                    // it may have been killed before
                    _ => (false, format!("rank {other} did not come before its log ends")),
                };
                self.say(sure, r, &place, format!("waits in {what}, and {why}"));
            }
        }
    }

    /// What a log cannot show about the sums.
    fn sums(&self) -> Option<String> {
        let lines: Vec<String> = self.program.exchanges.iter().filter(|x| x.ordered).map(|x| x.line.to_string()).collect();
        let more = if lines.len() > NAMED { format!(" and {} more", lines.len() - NAMED) } else { String::new() };
        let named = lines.iter().take(NAMED).cloned().collect::<Vec<_>>().join(", ");
        (!lines.is_empty()).then(|| format!("a log does not say in which order a library adds, so the order= of {named}{more} is not checked; the last digits can differ"))
    }

    /// All devices of a system communicate in one order. Ranks that begin two exchanges in different orders can wait for each other for ever,
    /// even if this run did not. If all ranks have the same other order, that is only good to know.
    fn orders(&mut self) -> Vec<String> {
        let p = self.program;
        let mut notes = vec![];
        let at: Vec<HashMap<usize, usize>> = self.ranks.iter().map(|r| r.did.iter().map(|(call, x)| (*x, *call)).collect()).collect();
        for (b, y) in p.exchanges.iter().enumerate() {
            for (a, x) in p.exchanges[..b].iter().enumerate() {
                let both = (0..self.ranks.len()).filter_map(|r| Some((r, at[r].get(&a)? < at[r].get(&b)?)));
                let (first, second): (Vec<_>, Vec<_>) = both.partition(|(_, first)| *first);
                let ranks = |v: &[(usize, bool)]| v.iter().map(|x| x.0.to_string()).collect::<Vec<_>>().join(" ");
                let meet = second.iter().any(|(r, _)| first.iter().any(|(o, _)| x.groups[*r].contains(o) && y.groups[*r].contains(o)));
                if meet && (x.moves != Moves::Send && y.moves != Moves::Send || self.waits_for_ever([a, b], &at)) {
                    let text = format!("begins {} before {}, and rank {} begins them in the other order. Libraries such as NCCL can wait for ever then", y.line, x.line, ranks(&first));
                    second.iter().for_each(|(r, _)| self.say(true, *r, "", text.clone()));
                } else if first.is_empty() && !second.is_empty() && p.is_before(&x.line, &y.line) {
                    notes.push(format!("every rank does {} before {}, and the system has them in the other order; no value depends on it", y.line, x.line));
                }
            }
        }
        notes
    }
}

/// So many lines are named in a note.
const NAMED: usize = 5;

fn because(e: &Lost, place: &str) -> String {
    if e.place.is_empty() || e.place == place { e.why.clone() } else { format!("{} ({})", e.why, e.place) }
}

/// The piece of the same expression in the same form; for a sum, also the same cells.
fn like<'p>(all: &'p [Piece], p: &Piece, cells: bool) -> Option<&'p Piece> {
    all.iter().find(|q| q.of == p.of && q.dims == p.dims && q.sums.is_empty() == p.sums.is_empty() && (!cells || q.fixed == p.fixed))
}

impl Started {
    fn name(&self) -> &str {
        if self.message().is_some_and(|m| !m.0) {
            return "recv";
        }
        self.moves.map_or(self.call.op.split_once("::").map_or(&self.call.op, |x| x.1), |m| m.name())
    }
}

impl Rank {
    /// Whether it is not known which line of the system one of its calls is. It could be any then.
    fn went_wrong(&self) -> bool {
        self.started.iter().any(|s| s.call.op != "c10d::barrier" && (s.given.is_err() || s.made.iter().flatten().any(|m| m.is_err())))
    }

    fn read(&self, t: &Tensor, place: &str, program: &Program, reader: Reader) -> Known {
        if let Some(e) = self.shared.get(&t.memory) {
            return Err(e.clone());
        }
        match self.states.get(&t.id) {
            Some(State::Is(all)) if all.iter().all(|p| p.shape() == t.shape) => Ok(all.clone()),
            Some(State::Is(all)) => Err(lost(false, format!("{} in the shape {:?}, which the log does not explain", program.name(&all[0]), t.shape), place)),
            Some(State::Lost(e)) => Err(e.clone()),
            Some(State::Step(s)) => Err(s.lost(program, reader, place)),
            Some(State::Waiting(k)) => {
                let s = &self.started[*k];
                Err(match &s.asked {
                    Some(how) => lost(false, format!("the result of the {} at {}, of which the program found out with {how} whether it is done", s.name(), s.call.place), place),
                    None => lost(s.moves.is_some(), format!("the result of the {} at {} is used before it is waited for", s.name(), s.call.place), place),
                })
            }
            None => Err(lost(false, format!("a tensor {}{:?} that the log does not explain", elem(&t.dtype), t.shape), place)),
        }
    }

    fn step(&self, t: &Tensor) -> Option<Step> {
        match self.states.get(&t.id) {
            Some(State::Step(s)) if !self.shared.contains_key(&t.memory) => Some(s.clone()),
            _ => None,
        }
    }

    fn put(&mut self, t: &Tensor, state: State) {
        self.memory.entry(t.memory).or_default().insert(t.id);
        self.nodes.remove(&t.id);
        self.states.insert(t.id, state);
    }

    /// Whether no other tensor has its memory.
    fn is_alone(&self, t: &Tensor) -> bool {
        self.memory.get(&t.memory).is_none_or(|all| all.iter().all(|id| *id == t.id))
    }

    /// The cells of `t` change. No value of the system is found for other tensors on the same memory.
    fn write(&mut self, t: &Tensor, state: State, place: &str) {
        for other in self.memory.get(&t.memory).cloned().unwrap_or_default() {
            let e = lost(false, "memory that was written through another tensor", place);
            self.nodes.remove(&other);
            self.states.insert(other, if let State::Waiting(k) = state { State::Waiting(k) } else { State::Lost(e) });
        }
        self.put(t, state);
    }

    /// The rank waited for its collective `k`. `false` if not all ranks were there yet.
    fn waited(&mut self, k: usize) -> bool {
        let Some(made) = self.started[k].made.clone() else { return false };
        if !std::mem::replace(&mut self.started[k].waited, true) {
            let (targets, place) = (self.started[k].targets.clone(), self.started[k].call.place.clone());
            // something else may have been written there since
            let still: Vec<bool> = targets.iter().map(|t| matches!(self.states.get(&t.id), Some(State::Waiting(j)) if *j == k)).collect();
            let nodes = self.started[k].nodes.clone();
            for (j, ((t, known), still)) in targets.iter().zip(made).zip(still).enumerate() {
                if still {
                    let state = known.into();
                    self.write(t, state, &place);
                    nodes.get(j).copied().flatten().and_then(|n| self.nodes.insert(t.id, n));
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use crate::{follow, Answer};
    use test_case::test_case;

    const SYSTEM: &str = "\
topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {tok:8/chip} f32
  nvswitch:ag1: all_gather x group=chip axis=tok order=[0 1] → y : {tok:8} f32 ^  after(chip:ld1)
  return y
";
    const START: &str = "begin 0 c10d::_allgather_base_(output_tensor=%1:float32[8]&1, input_tensor=%0) group 0 [0,1] @ f.py:1\n";
    const SEND: &str = "begin 7 c10d::send(tensors=[%0]) group 0 [0,1] @ f.py:0\n";
    const END: &str = "waited 0\nresult %1\nfinished\n";

    fn logs(rest: [String; 2]) -> Vec<(String, String)> {
        let log = |(k, rest)| (format!("{k}"), format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[4]&0 at [{}]\n{rest}", 4 * k));
        rest.into_iter().enumerate().map(log).collect()
    }

    fn said(rest: [String; 2]) -> String {
        told(SYSTEM, &logs(rest))
    }

    fn told(system: &str, logs: &[(String, String)]) -> String {
        match follow(&moonlet::System::parse("f", system).unwrap(), logs, &moonlet::ops::known()) {
            Ok(Answer::Matches(notes)) => format!("matches{}", notes.join(" ")),
            Ok(Answer::Different(f)) => format!("different: {}", f.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("; ")),
            Ok(Answer::LooksEqual(f)) => format!("looks equal: {}", f.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("; ")),
            Ok(Answer::Unclear(f)) => format!("unclear: {}", f.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("; ")),
            Err(e) => format!("error: {e}"),
        }
    }

    #[test_case([START, END].concat(), [START, END].concat() => "matches"; "all is right")]
    #[test_case([SEND, START, END].concat(), [START, END].concat() => "unclear: rank 0, f.py:0: send is not understood here"; "a message does not count for the group")]
    #[test_case([START, END].concat(), START => "unclear: rank 1: did not finish: its log just ends"; "killed after it came")]
    #[test_case([START, END].concat(), "" => "unclear: rank 0, f.py:1: waits in all_gather of x f32[4], and rank 1 did not come before its log ends; rank 1: did not finish: its log just ends"; "killed before it came")]
    #[test_case([SEND, START, END].concat(), [&SEND.replace("send", "recv_"), START, END].concat() => "unclear: rank 0, f.py:0: send is not understood here; rank 1, f.py:0: recv_ is not understood here; rank 1, f.py:1: all_gather of something else than the system has: the result of the recv_ at f.py:0 is used before it is waited for"; "a message that comes")]
    #[test_case([START, END].concat(), "waited 3\n" => "error: the log of rank 1 waits for work 3, which it did not begin"; "work that is not there")]
    fn two_ranks(a: impl Into<String>, b: impl Into<String>) -> String {
        said([a.into(), b.into()])
    }

    /// `y` is the sum of the parts of all chips.
    #[test_case(3, "f32", "[0 1 2]" => Some("a log does not say in which order a library adds, so the order= of nvswitch:ar1 is not checked; the last digits can differ".to_string()); "a promised order")]
    #[test_case(3, "f32", "any" => None; "no promise")]
    #[test_case(3, "i32", "[0 1 2]" => None; "whole numbers")]
    #[test_case(2, "f32", "[0 1]" => None; "two add in only one way")]
    fn the_order_of_a_sum(chips: usize, ty: &str, order: &str) -> Option<String> {
        let text = format!("topology\n  level chip device\n  level node = chip × {chips}  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{h:6/chip}} {ty}\n  chip:ld2: load w ← ext → w : {{h:6/chip, o:2}} {ty}\n  chip:m1: matmul x[h/chip], w[h/chip, o] contract=h → y.p : {{o:2}} {ty} +chip  after(chip:ld1, chip:ld2)\n  nvswitch:ar1: all_reduce y.p group=chip op=sum order={order} → y : {{o:2}} {ty} ^  after(chip:m1)\n  return y\n");
        let program = super::Program::of(&moonlet::System::parse("f", &text).unwrap(), &moonlet::ops::known()).unwrap();
        super::Run::new(&program, vec![]).sums()
    }

    /// Two ranks that have `x : {tok:N, h:2}` whole, and return it padded.
    fn padded(ty: &str, run: [&str; 2]) -> String {
        let n = if ty.contains("tok:3") { 3 } else { 1 };
        let system = format!("topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:{n}, h:2}} f32 ^\n  chip:pd1: pad x axis=tok {n}→{} → y : {ty}  after(chip:ld1)\n  return y\n", n + 1);
        let log = |(k, run): (usize, &str)| (format!("{k}"), format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[{n},2]&0 at [0,0]\n{run}result %1 @ f.py:2\nfinished\n"));
        told(&system, &run.into_iter().enumerate().map(log).collect::<Vec<_>>()).split(" @").next().unwrap().to_string()
    }

    const SAME: &str = "aten::alias(self=%0) -> %1:float32[3,2]&0 @ f.py:1\n";
    const ZEROS: &str = "aten::constant_pad_nd(self=%0, pad=[0, 0, 0, 1], value=0.0) -> %1:float32[4,2]&1 @ f.py:1\n";

    #[test_case(SAME => "matches"; "without the padding")]
    #[test_case(ZEROS => "looks equal"; "with zeros")]
    #[test_case(&ZEROS.replace("value=0.0", "value=1.0") => "different: rank 0 1, f.py:2: cell [3, 1] of y is 1, and 0 in the system, for random inputs"; "with something else")]
    #[test_case(&ZEROS.replace("0, 0, 0, 1", "0, 0, 1, 0") => "different: rank 0 1, f.py:2: cell [1, 0] of y is 1.4844, and -3.1406 in the system, for random inputs"; "in front")]
    #[test_case(&ZEROS.replace("0, 1]", "0, 2]").replace("[4,2]", "[5,2]") => "different: rank 0 1, f.py:2: the result has 10 cells, and y has 6 in the system"; "too much")]
    #[test_case(&ZEROS.replace("0, 1]", "0, -1]").replace("[4,2]", "[2,2]") => "different: rank 0 1, f.py:2: the result has 4 cells, and y has 6 in the system"; "too little")]
    fn a_result_that_is_padded(run: &str) -> String {
        let said = padded("{tok:3▹4, h:2} f32 ^", [run, run]);
        if said.contains("cell") { said.split("; ").next().unwrap().to_string() } else { said.split(':').next().unwrap().to_string() }
    }

    /// The second rank has nothing but padding.
    #[test_case("aten::slice(self=%0, dim=0, start=1, end=2, step=1) -> %1:float32[0,2]&0 @ f.py:1\n" => "looks equal"; "no cells")]
    #[test_case("aten::zeros(size=[1, 2], dtype=none) -> %1:float32[1,2]&1 @ f.py:1\n" => "looks equal"; "zeros")]
    #[test_case("aten::slice(self=%0, dim=0, start=0, end=1, step=1) -> %1:float32[1,2]&0 @ f.py:1\n" => "different"; "cells of the other one")]
    fn a_rank_without_cells(second: &str) -> String {
        padded("{tok:1▹2/chip, h:2} f32", [&SAME.replace("[3,2]", "[1,2]"), second]).split(':').next().unwrap().to_string()
    }

    /// The first two ranks have the only token, each with half of its cells, and the others have none. The piece of the system is one of two.
    #[test]
    fn a_gather_of_padded_pieces() {
        let system = "topology\n  level chip device\n  level node = chip × 2  nvswitch bw=900\n  level pod = node × 2  ib bw=50\n\nprogram\n  chip:ld1: load x ← ext → x : {tok:1, h:4} f32 ^\n  chip:pd1: pad x axis=tok 1→2 → x.s : {tok:1▹2/node, h:4} f32 ^chip  after(chip:ld1)\n  chip:e1: silu x.s[tok/node, h/chip] → a : {tok:1▹2/node, h:4/chip} f32  after(chip:pd1)\n  nvswitch:ag1: all_gather a group=chip axis=h order=[0 1] → y : {tok:1▹2/node, h:4} f32 ^chip  after(chip:e1)\n  return y\n";
        let log = |k: usize| {
            let (n, h, group) = (1 - k / 2, k % 2 * 2, ["a [0,1]", "b [2,3]"][k / 2]);
            (format!("{k}"), format!("moonlet log 1\nrank {k} of 4\ninput x %0:float32[1,4]&0 at [0,0]\naten::slice(self=%0, dim=0, start=0, end={n}, step=1) -> %1:float32[{n},4]&0 @ f.py:1\naten::slice(self=%1, dim=1, start={h}, end={}, step=1) -> %2:float32[{n},2]&0 @ f.py:1\naten::silu(self=%2) -> %3:float32[{n},2]&3 @ f.py:2\nbegin 0 c10d::allgather_(output_tensors=[[%4:float32[{n},2]&4, %5:float32[{n},2]&5]], input_tensors=[%3]) group {group} @ f.py:3\nwaited 0\naten::cat(tensors=[%4, %5], dim=1) -> %6:float32[{n},4]&6 @ f.py:4\nresult %6 @ f.py:4\nfinished\n", h + 2))
        };
        let said = told(system, &[0, 1, 2, 3].map(log));
        assert!(said.starts_with("looks equal") && said.contains("gets another piece of a than in the system"), "{said}");
    }

    /// Rank 0 has 3 cells, and rank 1 has 2.
    #[test_case("[3]", "[2]" => "unclear"; "a place for each size")]
    #[test_case("[3]", "[3]" => "different"; "places of one size")]
    fn a_gather_of_several_sizes(a: &str, b: &str) -> String {
        let system = SYSTEM.replace("tok:8/chip", "tok:5▹6/chip").replace("tok:8}", "tok:5▹6}").replace("load x ← ext → x : {tok:5▹6/chip} f32", "load x ← ext → x : {tok:5} f32 ^\n  chip:pd1: pad x axis=tok 5→6 → x.s : {tok:5▹6/chip} f32  after(chip:ld1)").replace("all_gather x ", "all_gather x.s ").replace("^  after(chip:ld1)", "^  after(chip:pd1)");
        let log = |k: usize| {
            let (start, end, n) = (3 * k, if k == 0 { 3 } else { 5 }, 3 - k);
            (format!("{k}"), format!("moonlet log 1\nrank {k} of 2\ninput x %0:float32[5]&0 at [0]\naten::slice(self=%0, dim=0, start={start}, end={end}, step=1) -> %1:float32[{n}]&0 @ f.py:1\nbegin 0 c10d::allgather_(output_tensors=[[%2:float32{a}&2, %3:float32{b}&3]], input_tensors=[%1]) group 0 [0,1] @ f.py:2\nwaited 0\naten::cat(tensors=[%2, %3], dim=0) -> %4:float32[5]&4 @ f.py:3\nresult %4 @ f.py:4\nfinished\n"))
        };
        told(&system, &[log(0), log(1)]).split(':').next().unwrap().to_string()
    }

    #[test]
    fn logs_that_do_not_belong_together() {
        let system = moonlet::System::parse("f", SYSTEM).unwrap();
        let mut two = logs([END.into(), END.into()]);
        two.iter_mut().for_each(|l| l.1 = l.1.replace("%1", "%0"));
        let error = |logs: &[(String, String)]| follow(&system, logs, &moonlet::ops::known()).unwrap_err().to_string();
        assert_eq!(error(&two[..1]), "the system has 2 devices, and there are logs of 1 ranks");
        two[1] = two[0].clone();
        assert_eq!(error(&two), "there must be one log for each of the ranks 0 … 1, all from one run");
    }

    /// `w` has as many cells along one axis as along the other. What comes after it is not known then, and not wrong.
    #[test_case("" => "unclear: rank 0: the input w has two axes of 4 cells, h and k, and the log does not say which is which. If they are in the order of the system, axes=[\"h\", \"k\"] says it, or [h, k] after the name in the names= of Log"; "not said")]
    #[test_case(" axes h,k" => "matches"; "in the order of the system")]
    #[test_case(" axes k,h" => "different: rank 0, f.py:1: the result is y with its cells in another order"; "the other way round")]
    fn a_square(axes: &str) -> String {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load w ← ext → w : {h:4, k:4} f32\n  chip:e1: silu w[h, k] → y : {h:4, k:4} f32  after(chip:ld1)\n  return y\n";
        told(system, &[("0".into(), format!("moonlet log 1\nrank 0 of 1\ninput w %0:float32[4,4]&0{axes}\naten::silu(self=%0) -> %1:float32[4,4]&1 @ f.py:1\nresult %1 @ f.py:1\nfinished\n"))])
    }

    /// The system loads `x` and `w`, which have the same shape.
    #[test_case("x %0:float32[4]&0", "w %1:float32[4]&1" => "matches"; "two tensors")]
    #[test_case("x %0:float32[4]&0", "x %1:float32[4]&1" => "unclear: rank 0: the log gives the name x to two tensors; rank 0: the log does not say which tensor is the input w, or the run does not read it"; "two tensors with one name")]
    #[test_case("x %1:float32[4]&0", "w %1" => "unclear: rank 0: the log gives two names to one tensor: x and w"; "one tensor with two names")]
    #[test_case("v %1:float32[4]&0", "w %1:float32[4]&0" => "unclear: rank 0: the log gives two names to one tensor: v and w; rank 0: the run reads v, which the system does not load, and the system loads x, which the run does not name. The names= of Log pairs them"; "one of them unknown")]
    #[test_case("x %0:float32[4]&0", "v %1:float32[4]&1" => "unclear: rank 0: the run reads v, which the system does not load, and the system loads w, which the run does not name. The names= of Log pairs them"; "a name that is not there")]
    fn names_and_tensors(a: &str, b: &str) -> String {
        let system = "topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {h:4} f32\n  chip:ld2: load w ← ext → w : {h:4} f32\n  chip:e1: silu w[h] → y : {h:4} f32  after(chip:ld2)\n  return y\n";
        told(system, &[("0".into(), format!("moonlet log 1\nrank 0 of 1\ninput {a}\ninput {b}\naten::silu(self=%1) -> %2:float32[4]&2 @ f.py:1\nresult %2 @ f.py:1\nfinished\n"))])
    }

    /// The system makes the result larger at the end, or smaller.
    #[test_case("bf16", "bfloat16", "f32" => "unclear"; "a type that has all numbers of the other one")]
    #[test_case("f32", "float32", "bf16" => "different"; "a type that rounds them")]
    fn a_result_of_another_type(from: &str, dtype: &str, to: &str) -> &'static str {
        let system = format!("topology\n  level chip device\n  level node = chip × 1  nvswitch bw=900\n\nprogram\n  chip:ld1: load x ← ext → x : {{tok:4}} {from}\n  chip:e1: convert x[tok] → y : {{tok:4}} {to}  after(chip:ld1)\n  return y\n");
        let log = format!("moonlet log 1\nrank 0 of 1\ninput x %0:{dtype}[4]&0\nresult %0 @ f.py:1\nfinished\n");
        match follow(&moonlet::System::parse("f", &system).unwrap(), &[("0".into(), log)], &moonlet::ops::known()).unwrap() {
            Answer::Matches(_) => "matches",
            Answer::Different(_) => "different",
            Answer::LooksEqual(_) => "looks equal",
            Answer::Unclear(_) => "unclear",
        }
    }
}
