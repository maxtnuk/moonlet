//! All ranks of a run together. Each is followed until it waits for others; then the calls that met are compared with the system.

pub(crate) mod broadcast;
pub(crate) mod collectives;
pub(crate) mod count;
pub(crate) mod end;
mod help;
pub(crate) mod instead;
pub(crate) mod layout;
pub(crate) mod messages;
mod found;
mod parts;
pub(crate) mod rank;
pub(crate) mod result;
pub(crate) mod scatter;
pub(crate) mod single;
pub(crate) mod whole;
pub(crate) mod spread;
pub(crate) mod stands;
mod steps;
mod sums;
pub(crate) mod uneven;
mod unsorted;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use crate::{Answer, Error, Finding};
use crate::cells::number::{elem, is_whole};
use crate::compute::{Computer, Known, Lost, Made, Proof, Seen, Shown, Step};
use crate::compute::shapes::only_shapes;
use crate::inputs::fit::Said;
use crate::log::{Arg, Call, Event, Group, Log, Tensor};
use crate::log::views::{Path, Views, only_views, VIEWS};
use crate::message::Message;
use crate::piece::Piece;
use crate::replay::{Node, Open, Replay, Verdict};
use crate::replay::nan::Mask;
use crate::run::found::{Found, Kind};
use crate::system::{Moves, Program};
use crate::system::chains::Reader;
use crate::run::unsorted::Order;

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

/// A gather of what the system computes before or after its own gather.
struct Moved {
    rank: usize,
    place: String,
    text: String,
    /// What the rank gathers, and the number of the exchange of the system.
    given: Vec<moonlet_same::Id>,
    exchange: usize,
}

struct Begun {
    work: usize,
    call: Call,
    group: Group,
    reduce: Option<String>,
    strides: Vec<(usize, Vec<usize>)>,
}

struct Started {
    work: usize,
    call: Call,
    group: Group,
    /// How many of this group the rank started before.
    number: usize,
    reduce: Option<String>,
    /// The tensors of the call that have their cells in another order, or with gaps.
    strides: Vec<(usize, Vec<usize>)>,
    /// `None` for a collective that is not understood.
    moves: Option<Moves>,
    sent: Option<Rc<Tensor>>,
    /// What it gives if that is something else for each rank.
    spread: Option<spread::Spread>,
    root: Option<broadcast::Root>,
    scatter: Option<scatter::Scatter>,
    given: Known,
    /// What it gives, if that is no value of the system but a step to one.
    step: Option<Step>,
    /// What it sends, as far as it can be computed.
    node: Option<usize>,
    targets: Vec<Rc<Tensor>>,
    /// What the targets are afterwards, once all ranks were there.
    made: Option<Vec<State>>,
    /// How the targets can be computed.
    nodes: Vec<Option<usize>>,
    waited: bool,
    /// Whether the rank is alone in the group, so that this changed nothing.
    single: bool,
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
    views: Views,
    /// The tensors that have the cells of a `topk(sorted=False)` in its order.
    unsorted: HashMap<usize, Order>,
    /// Memory that other libraries can write to, and how they got it.
    shared: HashMap<usize, Lost>,
    started: Vec<Started>,
    /// The number in `started` of each work. The first one, if a log has it twice.
    works: HashMap<usize, usize>,
    /// How many collectives it started in each group.
    met: HashMap<Group, usize>,
    /// The call of a function that stands for one instruction, if it is in one.
    inside: Option<stands::Inside>,
    /// The inputs that the log names, and which tensor each is.
    given: BTreeMap<String, usize>,
    /// The inputs of which it read or got all cells, although the system gives it a piece.
    whole: BTreeMap<String, whole::Whole>,
    received: BTreeSet<String>,
    /// Whether it took part in a `broadcast` of a value that it does not load, which can be there for an exchange of the system.
    handed: bool,
    /// Where each tensor was last made, for a result that is said at another line.
    makers: HashMap<usize, String>,
    parts: HashMap<moonlet_same::Id, parts::Part>,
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
    found: Vec<Found>,
    nodes: Vec<Node>,
    /// The results of which nothing is known for sure.
    open: Vec<Open>,
    /// Whether something else than a value is not known, such as how the run ended. Then equal cells do not help.
    unclear: bool,
    /// Whether the program read a number that comes from the inputs. With other inputs it would have been another one.
    read_numbers: bool,
    /// Whether a result can be right for the whole numbers of this run alone.
    by_number: bool,
    /// Whether an exchange was taken for one of the system that is made with `cut` or `join`, which may be another one. Then no later exchange is surely
    /// one too many, and none that is missing is surely left out.
    guessed: bool,
    /// These gathers are right if the results are.
    moved: Vec<Moved>,
    names: help::Names,
    /// The results that rounding could hide a difference in. It is only said if that is why the answer is unclear.
    hidden: Vec<Finding>,
    /// What is no mistake, but good to know of the results.
    notes: BTreeSet<String>,
    /// The gathers that are right if the program adds up what it got.
    pending: Vec<instead::Pending>,
    instead: Vec<instead::Instead>,
    handed: Vec<broadcast::Handed>,
    calls: stands::Calls,
    steps: steps::Steps,
}

impl<'a> Run<'a> {
    pub(crate) fn new(program: &'a Program, logs: Vec<Log>) -> Run<'a> {
        let rank = |log| Rank { log, at: 0, states: HashMap::new(), nodes: HashMap::new(), memory: HashMap::new(), views: Views::default(), unsorted: HashMap::new(), shared: HashMap::new(), started: vec![], works: HashMap::new(), met: HashMap::new(), inside: None, given: BTreeMap::new(), whole: BTreeMap::new(), received: BTreeSet::new(), handed: false, makers: HashMap::new(), parts: HashMap::new(), results: 0, done: HashSet::new(), did: BTreeMap::new() };
        Run { program, ranks: logs.into_iter().map(rank).collect(), came: HashMap::new(), found: vec![], nodes: vec![], open: vec![], unclear: false, read_numbers: false, by_number: false, guessed: false, moved: vec![], names: help::Names::default(), hidden: vec![], notes: BTreeSet::new(), pending: vec![], instead: vec![], handed: vec![], calls: stands::Calls::default(), steps: steps::Steps::default() }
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
        let used = self.cut_wholes();
        self.end();
        self.used_wholes(used);
        self.count();
        if self.called_again() {
            self.unclear |= !self.found.is_empty();
            self.found.iter_mut().for_each(|f| f.proof = Proof::Open);
        }
        let equal = self.compute_copies();
        self.compared_too();
        let mut notes = self.orders();
        notes.extend(self.sums());
        notes.extend(self.other_kinds());
        notes.extend(self.other_steps());
        notes.extend(self.broadcasts());
        notes.extend(std::mem::take(&mut self.notes));
        let (conditions, inside) = self.conditions();
        notes.extend(inside);
        // equal cells make up for all but a fact, and without them it is not enough that the system has no such operation
        let least = if equal || self.by_number { Proof::Fact } else { Proof::Off };
        self.put_causes_first(least);
        self.point_to_cause();
        self.look_at_unknown(least);
        let found = std::mem::take(&mut self.found).into_iter().map(|Found { proof, finding: mut f, .. }| {
            f.ranks.sort_unstable();
            f.sure = proof >= least;
            f
        }).collect();
        let mut found = self.in_order(found);
        Ok(match found.first() {
            None if !conditions.is_empty() => Answer::MatchesIf(conditions, notes),
            None => Answer::Matches(notes),
            Some(_) if found.iter().any(|f| f.sure) => Answer::Different(found),
            Some(_) if equal => {
                found.extend(conditions.into_iter().map(|c| Finding { sure: false, ranks: (0..self.ranks.len()).collect(), place: String::new(), text: format!("{c}, which was not compared"), shapes: vec![], notes: vec![], help: None }));
                Answer::LooksEqual(found)
            }
            Some(_) => {
                found.append(&mut self.hidden);
                Answer::Unclear(found)
            }
        })
    }

    fn say(&mut self, sure: bool, rank: usize, place: &str, message: impl Into<Message>) {
        self.unclear |= !sure;
        self.say_of_value(sure, rank, place, message);
    }

    /// What is said of a value, or of how it was computed. If it is not sure, the cells of the results can still tell.
    /// Ranks that do the same are said together.
    fn say_of_value(&mut self, proof: impl Into<Proof>, rank: usize, place: &str, message: impl Into<Message>) {
        self.say_kind(Kind::Other, proof, rank, place, message);
    }

    fn say_kind(&mut self, kind: Kind, proof: impl Into<Proof>, rank: usize, place: &str, message: impl Into<Message>) {
        let (proof, message) = (proof.into(), message.into());
        let Some(f) = self.found.iter_mut().find(|f| f.proof == proof && f.finding.place == place && f.says(&message)) else {
            let Message { text, shapes, notes } = message;
            self.found.push(Found { proof, kind, finding: Finding { sure: false, ranks: vec![rank], place: place.into(), text, shapes, notes, help: None } });
            return;
        };
        if !f.finding.ranks.contains(&rank) {
            f.finding.ranks.push(rank);
        }
    }

    /// `seen` is what [`Lost::given_to`] or [`Lost::made_into`] make of `e`. What else comes of the same line of this rank is not said again.
    fn say_cause(&mut self, proof: Proof, rank: usize, seen: Seen, e: &Lost) {
        let known = !seen.place.is_empty() && seen.place == e.place;
        let again = |f: &Found| f.proof == proof && f.finding.place == seen.place && f.finding.ranks.contains(&rank) && matches!(&f.kind, Kind::Cause { why, shown: Shown::There, .. } if *why == *e.why);
        if known && self.found.iter().any(again) {
            return;
        }
        let kind = match seen.shown {
            _ if known => Kind::Cause { why: (*e.why).clone(), early: e.early, shown: seen.shown, turned: e.turned, unknown: e.unknown.clone() },
            _ if e.early => Kind::Part,
            _ => Kind::Other,
        };
        self.say_kind(kind, proof, rank, &seen.place, seen.message.clone());
        if let Some(help) = &e.help {
            self.repair(&seen.message, help);
        }
    }

    /// Inputs of the system that this rank does not name.
    fn missing(&self, r: usize) -> impl Iterator<Item = &String> {
        let has = move |n: &str| self.ranks[r].given.contains_key(n) || self.ranks[r].received.contains(n);
        self.program.names_of(r, has).filter(move |n| !has(n))
    }

    /// Whether another rank names this input. Then a rank can be right without it: one rank adds the bias for all.
    fn is_read_elsewhere(&self, name: &str) -> bool {
        self.ranks.iter().any(|r| r.given.contains_key(name))
    }

    /// Whether something is known that equal cells do not change.
    fn has_facts(&self) -> bool {
        self.found.iter().any(|f| f.proof == Proof::Fact)
    }

    fn has_copies(&self) -> bool {
        self.found.iter().any(|f| f.proof == Proof::Off && f.kind == Kind::Copies)
    }

    /// If the results do not make up for parts that are counted several times, that line is the mistake, and says more than the cells.
    fn compute_copies(&mut self) -> bool {
        let (before, copies) = (self.found.len(), self.has_copies());
        let equal = self.compute();
        if copies && !equal {
            self.found.truncate(before);
            self.found.iter_mut().filter(|f| f.proof == Proof::Off && f.kind == Kind::Copies).for_each(|f| f.proof = Proof::Fact);
        }
        equal
    }

    /// Computes the results of which nothing is known for sure, and says which cells are others than in the system. Whether all are equal.
    fn compute(&mut self) -> bool {
        // an input that is missing can be a number in the text of the program
        let given = (0..self.ranks.len()).all(|r| self.missing(r).all(|n| self.is_read_elsewhere(n) || self.program.loads[n].iter().all(|l| self.program.had.contains_key(&l.0))));
        if self.read_numbers || !given || self.has_facts() {
            return false;
        }
        let open = std::mem::take(&mut self.open);
        let only_cells = self.found.iter().all(|f| f.proof < Proof::Off);
        let cells = Replay::compared(self.program, &self.nodes, &open);
        for (o, c) in open.iter().zip(&cells) {
            if let Verdict::Numbers(text, help) = c {
                self.by_number = true;
                self.say_kind(Kind::Cell, false, o.rank, &o.place, text.clone());
                self.repair(text, help);
            }
        }
        let shown = if only_cells { "" } else { "it shows in the result: " };
        for (o, c) in open.iter().zip(&cells) {
            if let Verdict::Different(text) = c {
                self.say_kind(Kind::Cell, true, o.rank, &o.place, format!("{shown}{text}"));
            }
        }
        for (o, c) in open.iter().zip(&cells) {
            if let Verdict::NoNumber(n) = c {
                let message = Message::from(n.from.text).note(format!("cell {:?} of `{}` at {} is NaN because of it, and a number in the plan, for all inputs that `follow` tries", n.cell(), o.name, o.place));
                self.say(true, o.rank, &n.from.place, message.clone());
                self.repair(&message, n.from.help);
                if !self.by_number {
                    n.masks.iter().for_each(|m| self.explained(m));
                }
            }
        }
        // a result that is not open is known to be right, but then it has to be clear what everything else was
        let understood = !open.is_empty() || self.found.iter().all(|f| f.proof > Proof::Open);
        let computed = !self.unclear && understood;
        if computed && cells.iter().all(|c| matches!(c, Verdict::Equal | Verdict::Hidden)) {
            open.iter().zip(&cells).filter(|(_, c)| **c == Verdict::Hidden).for_each(|(o, _)| self.hide(o));
        }
        computed && cells.iter().all(|c| *c == Verdict::Equal)
    }

    /// If this hides cells of what the plan hides cells of too, its NaN says more than that it is no value of the plan. What was lost before it stays,
    /// and so does a mask of something else, which is another mistake.
    fn explained(&mut self, m: &Mask) {
        let states = &self.ranks[m.rank].states;
        let e = match states.get(&m.out) {
            Some(State::Lost(e)) => e.clone(),
            Some(State::Step(s)) => s.lost(self.program, Reader::Other, &m.place),
            _ => return,
        };
        let hidden = |p: &Piece| self.program.whole.all().iter().any(|e| e.op == "causal_inf" && e.reads[0] == p.of);
        let known = m.reads.iter().any(|t| matches!(states.get(t), Some(State::Is(all)) if all.iter().any(hidden)));
        if !known || e.place != m.place {
            return;
        }
        self.found.retain_mut(|f| {
            if f.finding.place == e.place && matches!(&f.kind, Kind::Cause { why, .. } if *why == *e.why) {
                f.finding.ranks.retain(|r| *r != m.rank);
            }
            !f.finding.ranks.is_empty()
        });
    }

    fn node(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// `false` if the rank has to wait for others, or is at the end.
    fn step(&mut self, r: usize) -> Result<bool, Error> {
        let rank = &mut self.ranks[r];
        let Some(event) = rank.log.events.get(rank.at).cloned() else { return Ok(false) };
        self.look_inside(r, &event);
        let rank = &mut self.ranks[r];
        match event {
            Event::Input { name, tensor, start, whole, axes } => self.input(r, &name, &tensor, Said { shape: &tensor.shape, start: start.as_deref(), whole: whole.as_deref(), axes: axes.as_deref() })?,
            Event::Begin { work, call, group, reduce, strides } => self.begin(r, Begun { work, call, group, reduce, strides }),
            Event::Began { work, out } => {
                let Some(k) = rank.works.get(&work).copied() else { return Err(Error::Work { rank: r, work }) };
                if rank.started[k].targets.is_empty() {
                    for (t, _) in out.tensors() {
                        rank.started[k].targets.push(t.clone());
                        rank.put(t, State::Waiting(k));
                    }
                }
            }
            Event::Waited { work } => {
                let Some(k) = rank.works.get(&work).copied() else { return Err(Error::Work { rank: r, work }) };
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
            Event::Call { call } => self.call(r, &call),
            Event::Called { out } => self.called(r, out.as_ref()),
            Event::Result { tensor, place } => self.result(r, &tensor, &place)?,
            Event::Stopped { .. } | Event::Finished => {}
        }
        self.ranks[r].at += 1;
        Ok(true)
    }

    fn input(&mut self, r: usize, name: &str, t: &Rc<Tensor>, said: Said) -> Result<(), Error> {
        let p = self.program;
        // whichever is right, the other one is not, and what is computed from it would look wrong
        let twice = self.ranks[r].given.iter().find_map(|(n, id)| match (n == name, *id == t.id) {
            (true, false) => Some(format!("the recording gives the name `{name}` to two tensors")),
            (false, true) => Some(format!("the recording gives two names to one tensor: `{n}` and `{name}`")),
            _ => None,
        });
        self.ranks[r].given.insert(name.into(), t.id);
        if let Some(text) = twice {
            self.say(false, r, "", text);
            self.ranks[r].write(t, State::Lost(Lost { told: true, ..Lost::new(false, format!("the input `{name}`"), "") }), "");
            return Ok(());
        }
        // a name that the system does not have is said at the end, with all others
        let (mut pieces, mut rows, mut sure) = (vec![], None, p.loads.contains_key(name));
        let mut loads = p.loaded(name, r);
        if loads.is_empty() && sure {
            // it is the same value there, but the system does not say what this rank does with it
            self.say(false, r, "", format!("the run reads `{name}`, which only other devices load in the plan"));
            loads = p.loads[name].iter().collect();
        }
        // where every device has other entries, a program can keep only its own ones together, and that is right
        let parts = p.has_entries(name);
        for (id, ty) in loads {
            let held = match p.held(said, *id, ty, r)? {
                Ok(held) => held,
                Err(e) => {
                    let e = match p.whole_input(said, *id, ty)? {
                        // more cells than it needs are no mistake, but what it makes of them can be one
                        Some(Ok(piece)) => {
                            let text = e.of(name);
                            if elem(&t.dtype) == ty.elem.to_string() {
                                self.read_whole(r, name, *id, &text, &piece, &t.dtype);
                            }
                            self.say_of_value(Proof::Missing, r, "", text);
                            pieces.push(piece);
                            continue;
                        }
                        Some(Err(open)) => open,
                        None => e,
                    };
                    let wrong = e.sure() && !parts;
                    if wrong && elem(&t.dtype) == ty.elem.to_string() && let Some(share) = p.other_share(said, *id, ty, r)? {
                        let text = e.of(name);
                        self.read_share(r, name, *id, &text, &share.piece, (ty, &t.dtype))?;
                        self.say(true, r, "", text);
                        pieces.push(share.piece);
                        continue;
                    }
                    sure &= wrong;
                    let text = e.of(name);
                    if let Some((axes, ordered)) = e.axes() {
                        self.names.ask(name, format!("{name}[{axes}]"), ordered, &text);
                    }
                    self.say(wrong, r, "", text);
                    continue;
                }
            };
            let (ty, mut piece) = (&held.ty, p.piece(*id, &held.ty, r)?);
            piece.dims = held.order.iter().map(|axes| axes.iter().flat_map(|k| piece.dims[*k].clone()).collect()).collect();
            let alike = is_whole(elem(&t.dtype)) && is_whole(&ty.elem.to_string()) || p.truths.contains(&p.input_of(*id));
            if elem(&t.dtype) != ty.elem.to_string() && !alike {
                // another rank has numbers here, which can be others than 0 and 1
                let sure = t.dtype != "bool" || !is_whole(&ty.elem.to_string());
                self.say(sure, r, "", format!("the input `{name}` is `{}`, and `{}` in the plan", elem(&t.dtype), ty.elem));
            } else if let Some(start) = said.start.filter(|s| *s != held.start) {
                self.say(true, r, "", format!("its piece of `{name}` begins at {start:?}, and at {:?} in the plan", held.start));
            } else if let Some(own) = held.rows(p, &piece, name) {
                rows = Some(own);
            } else {
                pieces.push(piece);
            }
        }
        // a program that does not say where its piece begins has the one that the system gives this device
        let node = match (pieces.first(), &rows) {
            (Some(p), _) => Some(self.node(Node::Known(p.clone()))),
            (_, Some(Ok(u))) => self.rows_known(u),
            _ => None,
        };
        let state = if let (true, Some(rows)) = (pieces.is_empty(), rows) { rows.map_or_else(State::Lost, |u| u.plain().into()) } else if pieces.is_empty() { State::Lost(Lost { told: true, ..Lost::new(sure, format!("the input `{name}`"), "") }) } else { State::Is(p.alike(pieces)) };
        let alone = self.ranks[r].is_alone(t);
        self.ranks[r].views.begin(t, alone);
        self.write(r, t, state, "", node);
        self.ranks[r].named_late(name, t);
        Ok(())
    }

    /// The cells of `t` change, and `node` says to which ones. So do those of the first tensor of its memory, if it is known how `t` comes from that.
    fn write(&mut self, r: usize, t: &Tensor, state: State, place: &str, node: Option<usize>) {
        let rank = &mut self.ranks[r];
        let path = rank.views.path(t).cloned();
        let before = path.as_ref().and_then(|p| rank.nodes.get(&p.first.id).copied());
        let placed = match (&path, &state) {
            (Some(Path { first, views }), State::Is(x)) if let [view] = &views[..] => self.placed_in(r, first, view, x).map(|s| (first.clone(), s)),
            _ => None,
        };
        let rank = &mut self.ranks[r];
        rank.write(t, state, place);
        if let Some((first, step)) = placed {
            rank.states.insert(first.id, State::Step(step));
        }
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

    /// `work = dist.all_reduce(x, async_op=True); x.add_(1); work.wait()`
    fn written_before_waited(&mut self, r: usize, call: &Call, written: &[Rc<Tensor>]) {
        for t in written {
            let known = |s: &Started| s.moves.is_some() || s.spread.is_some() || s.root.is_some() || s.scatter.is_some();
            let open = |s: &&Started| !s.waited && s.asked.is_none() && known(s) && s.sent().chain(&s.targets).any(|x| x.memory == t.memory);
            if let Some(s) = self.ranks[r].started.iter().find(open) {
                let text = format!("writes to a tensor of the `{}` at {}, for which it has not waited", s.name(), s.call.place);
                // an older log has what gloo does at the end of a `reduce_scatter_tensor`
                let sure = s.spread.is_none() || s.call.place != call.place;
                self.say(sure, r, &call.place, text);
            }
        }
    }

    /// Whether the gathered parts of a sum among the operands were added up to this result, or went into something that is not understood.
    fn follow_parts(&mut self, r: usize, call: &Call, operands: &[Rc<Tensor>], result: &State) {
        for t in operands {
            let Some(Step::Terms(terms)) = self.ranks[r].step(t) else { continue };
            match result {
                State::Is(_) => self.added(r, &terms),
                State::Step(Step::Terms(_)) => {}
                _ => self.parts_unknown(r, &terms, &call.op, &call.place),
            }
        }
    }

    /// Which results have the order of a `topk(sorted=False)`.
    fn orders_after(&mut self, r: usize, call: &Call, operands: &[Rc<Tensor>], outs: &[Rc<Tensor>]) {
        let has = operands.iter().find(|t| self.ranks[r].unsorted.contains_key(&t.id));
        if let (Some(t), true) = (has, outs.is_empty() || call.op.starts_with("torch::")) {
            return self.needs_an_order(r, t, "a number that the program reads", &call.place);
        }
        let rank = &mut self.ranks[r];
        let orders = unsorted::after(call, outs, &|t| rank.unsorted.get(&t.id));
        for (t, order) in outs.iter().zip(orders) {
            let Some(order) = order else {
                rank.unsorted.remove(&t.id);
                continue;
            };
            if call.written().iter().any(|w| w.id == t.id) {
                let others = rank.memory.get(&t.memory).into_iter().flatten().filter(|id| **id != t.id);
                rank.unsorted.extend(others.map(|id| (*id, order.elsewhere(call))).collect::<Vec<_>>());
            }
            rank.unsorted.insert(t.id, order);
        }
    }

    /// `what` is compared, and PyTorch does not say in which order its cells are.
    fn needs_an_order(&mut self, r: usize, t: &Tensor, what: &str, place: &str) {
        if let Some(text) = self.ranks[r].unsorted.get(&t.id).map(|o| o.text(what)) {
            let message = Message::from(text);
            self.say(false, r, place, message.clone());
            self.repair(&message, "call `topk` with `sorted=True`, which gives them an order");
        }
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
            let state = if only_views(op) { State::Waiting(k) } else { State::Lost(Lost::new(false, format!("`{}` before it is waited for", call.op), &call.place)) };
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
        let all: Rc<Vec<Rc<Tensor>>> = Rc::new(outs.iter().map(|o| o.0.clone()).collect());
        let results = computer.results(&outs.iter().map(|(t, _)| &**t).collect::<Vec<_>>());
        self.read_numbers |= read;
        self.orders_after(r, call, &operands, &all);
        if outs.is_empty() {
            for t in &operands {
                if let Some(Step::Terms(terms)) = self.ranks[r].step(t) {
                    self.parts_unknown(r, &terms, &call.op, &call.place);
                }
            }
        }
        if call.op.starts_with("torch::") {
            for (t, _) in call.args.iter().flat_map(|(_, a)| a.tensors()) {
                let e = Lost::new(false, format!("memory that is shared with other libraries since `{}`", call.op), &call.place);
                self.ranks[r].shared.entry(t.memory).or_insert(e);
            }
            return;
        }
        let written: Vec<Rc<Tensor>> = call.written().into_iter().cloned().collect();
        if !only_shapes(call.op.strip_prefix("aten::").unwrap_or(&call.op)) {
            self.written_before_waited(r, call, &written);
        }
        self.uses(r, &operands, &results);
        operands.iter().for_each(|t| self.ranks[r].reads_part(call, t));
        let (call_, reads) = (Rc::new(call.clone()), Rc::new(reads));
        for (which, ((t, _), known)) in outs.iter().zip(results).enumerate() {
            let state: State = match (known.into(), &operands[..]) {
                (State::Lost(e), [x]) if VIEWS.contains(&call.plain()) => State::Lost(e.moved(x, t)),
                (state, _) => state,
            };
            self.follow_parts(r, call, &operands, &state);
            if let (0, State::Is(_), Some(note)) = (which, &state, call.note(t)) {
                self.notes.insert(note.into());
            }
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
            let rank = &mut self.ranks[r];
            rank.makes_part(t, &call.place);
            rank.makers.insert(t.id, call.place.clone());
        }
        let rank = &mut self.ranks[r];
        for t in written.iter().filter(|t| outs.iter().all(|(o, _)| o.id != t.id)) {
            rank.write(t, State::Lost(Lost::new(false, format!("`{}` writes to it", call.op), &call.place)), &call.place);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{Kind, Program, Proof, Run};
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
        let log = |(k, rest)| (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[4]&0 at [{}]
{rest}"#, 4 * k));
        rest.into_iter().enumerate().map(log).collect()
    }

    fn said(rest: [String; 2]) -> String {
        told(SYSTEM, &logs(rest))
    }

    /// The ranks join the pieces in the wrong order, and then once more. That is evidence, unless the cells of the result are equal.
    #[test_case("%6, %7" => "matches"; "turned back")]
    #[test_case("%6, %6" => "different"; "one piece twice")]
    fn made_up_for_later(again: &str) -> String {
        let slice = |of: &str, from: usize, to: &str| format!("aten::slice(self={of}, dim=0, start={from}, end={}, step=1) -> {to} @ f.py:1\n", from + 4);
        let run = [
            START.to_string(), "waited 0\n".into(), slice("%1", 0, "%2:float32[4]&1"), slice("%1", 4, "%3:float32[4]&1"), "aten::cat(tensors=[%3, %2], dim=0) -> %4:float32[8]&4 @ f.py:2\n".into(),
            slice("%4", 4, "%6:float32[4]&4"), slice("%4", 0, "%7:float32[4]&4"), format!("aten::cat(tensors=[{again}], dim=0) -> %5:float32[8]&5 @ f.py:3\nresult %5\nfinished\n"),
        ].concat();
        said([run.clone(), run]).split(':').next().unwrap().into()
    }

    pub(super) fn told(system: &str, logs: &[(String, String)]) -> String {
        match follow(&moonlet::System::parse("f", system).unwrap(), logs, &moonlet::ops::known()) {
            Ok(Answer::Matches(notes)) => format!("matches{}", notes.join(" ")),
            Ok(Answer::MatchesIf(all, notes)) => format!("matches, if {}; {}", all.join(" and "), notes.join("; ")),
            Ok(Answer::Different(f)) => format!("different: {}", f.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("; ")),
            Ok(Answer::LooksEqual(f)) => format!("looks equal: {}", f.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("; ")),
            Ok(Answer::Unclear(f)) => format!("unclear: {}", f.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("; ")),
            Err(e) => format!("error: {e}"),
        }
    }

    /// Also if the cells depend on a number of the run, which weakens all that equal cells could make up for.
    #[test_case(false => Proof::Off; "the results are right")]
    #[test_case(true => Proof::Fact; "nothing is known of the results")]
    fn parts_that_are_counted_several_times(unclear: bool) -> Proof {
        let system = moonlet::System::parse("f", r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:4} f32 ^
  return x
"#).unwrap();
        let program = Program::of(&system, &moonlet::ops::known()).unwrap();
        let mut run = Run::new(&program, vec![]);
        run.unclear = unclear;
        run.say_kind(Kind::Copies, Proof::Off, 0, "f.py:1", "counted several times");
        assert_eq!(run.compute_copies(), !unclear);
        run.found[0].proof
    }

    #[test_case([START, END].concat(), [START, END].concat() => "matches"; "all is right")]
    #[test_case([SEND, START, END].concat(), [START, END].concat() => "unclear: rank 0, f.py:0: `send` is not understood here"; "a message does not count for the group")]
    #[test_case([START, END].concat(), START => "unclear: rank 1: did not finish: its recording just ends"; "killed after it came")]
    #[test_case([START, END].concat(), "" => "unclear: rank 0, f.py:1: waits in `all_gather` of `x` `f32[4]`, and rank 1 did not come before its recording ends; rank 1: did not finish: its recording just ends"; "killed before it came")]
    #[test_case([SEND, START, END].concat(), [&SEND.replace("send", "recv_"), START, END].concat() => "unclear: rank 0, f.py:0: `send` is not understood here; rank 1, f.py:0: `recv_` is not understood here; rank 1, f.py:1: `all_gather` of something else than the plan has: the result of the `recv_` at f.py:0 is used before it is waited for"; "a message that comes")]
    #[test_case([START, END].concat(), "waited 3\n" => "error: in the recording, rank 1 waits for work 3, which it did not begin"; "work that is not there")]
    fn two_ranks(a: impl Into<String>, b: impl Into<String>) -> String {
        said([a.into(), b.into()])
    }

    /// The first two ranks have the only token, each with half of its cells, and the others have none. The piece of the system is one of two.
    #[test]
    fn a_gather_of_padded_pieces() {
        let system = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
  chip:ld1: load x ← ext → x : {tok:1, h:4} f32 ^
  chip:pd1: pad x axis=tok 1→2 → x.s : {tok:1▹2/node, h:4} f32 ^chip  after(chip:ld1)
  chip:e1: silu x.s[tok/node, h/chip] → a : {tok:1▹2/node, h:4/chip} f32  after(chip:pd1)
  nvswitch:ag1: all_gather a group=chip axis=h order=[0 1] → y : {tok:1▹2/node, h:4} f32 ^chip  after(chip:e1)
  return y
"#;
        let log = |k: usize| {
            let (n, h, group) = (1 - k / 2, k % 2 * 2, ["a [0,1]", "b [2,3]"][k / 2]);
            (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 4
input x %0:float32[1,4]&0 at [0,0]
aten::slice(self=%0, dim=0, start=0, end={n}, step=1) -> %1:float32[{n},4]&0 @ f.py:1
aten::slice(self=%1, dim=1, start={h}, end={}, step=1) -> %2:float32[{n},2]&0 @ f.py:1
aten::silu(self=%2) -> %3:float32[{n},2]&3 @ f.py:2
begin 0 c10d::allgather_(output_tensors=[[%4:float32[{n},2]&4, %5:float32[{n},2]&5]], input_tensors=[%3]) group {group} @ f.py:3
waited 0
aten::cat(tensors=[%4, %5], dim=1) -> %6:float32[{n},4]&6 @ f.py:4
result %6 @ f.py:4
finished
"#, h + 2))
        };
        let said = told(system, &[0, 1, 2, 3].map(log));
        assert!(said.starts_with("looks equal") && said.contains("gets another piece of `a` than in the plan"), "{said}");
    }

    /// PyTorch raises an error after the line is written.
    #[test]
    fn a_gather_with_too_many_places() {
        let run = |k: usize| format!("begin 0 c10d::allgather_(output_tensors=[[%1:float32[4]&1, %2:float32[4]&2]], input_tensors=[%0]) group {k} [{k}] @ f.py:1\nstopped ValueError\n");
        let said = said([run(0), run(1)]);
        assert!(said.contains("f.py:1: `all_gather` over 1 rank, with 2 tensors for the pieces"), "{said}");
    }

    /// Rank 0 has 3 cells, and rank 1 has 2.
    #[test_case("[3]", "[2]" => "unclear"; "a place for each size")]
    #[test_case("[3]", "[3]" => "different"; "places of one size")]
    fn a_gather_of_several_sizes(a: &str, b: &str) -> String {
        let system = SYSTEM.replace("tok:8/chip", "tok:5▹6/chip").replace("tok:8}", "tok:5▹6}").replace("load x ← ext → x : {tok:5▹6/chip} f32", "load x ← ext → x : {tok:5} f32 ^\n  chip:pd1: pad x axis=tok 5→6 → x.s : {tok:5▹6/chip} f32  after(chip:ld1)").replace("all_gather x ", "all_gather x.s ").replace("^  after(chip:ld1)", "^  after(chip:pd1)");
        let all = if a == b { 6 } else { 5 };
        let log = |k: usize| {
            let (start, end, n) = (3 * k, if k == 0 { 3 } else { 5 }, 3 - k);
            (format!("{k}"), format!(r#"moonlet recording 1
rank {k} of 2
input x %0:float32[5]&0 at [0]
aten::slice(self=%0, dim=0, start={start}, end={end}, step=1) -> %1:float32[{n}]&0 @ f.py:1
begin 0 c10d::allgather_(output_tensors=[[%2:float32{a}&2, %3:float32{b}&3]], input_tensors=[%1]) group 0 [0,1] @ f.py:2
waited 0
aten::cat(tensors=[%2, %3], dim=0) -> %4:float32[{all}]&4 @ f.py:3
aten::slice(self=%4, dim=0, start=0, end=5, step=1) -> %5:float32[5]&4 @ f.py:3
result %5 @ f.py:4
finished
"#))
        };
        told(&system, &[log(0), log(1)]).split(':').next().unwrap().to_string()
    }

    #[test]
    fn logs_that_do_not_belong_together() {
        let system = moonlet::System::parse("f", SYSTEM).unwrap();
        let mut two = logs([END.into(), END.into()]);
        two.iter_mut().for_each(|l| l.1 = l.1.replace("%1", "%0"));
        let error = |logs: &[(String, String)]| follow(&system, logs, &moonlet::ops::known()).unwrap_err().to_string();
        assert_eq!(error(&two[..1]), "the plan has 2 devices, and the recording is of 1 rank");
        two[1] = two[0].clone();
        assert_eq!(error(&two), "a recording needs one file for each of the ranks 0 … 1, all from one run");
    }

    /// `w` has as many cells along one axis as along the other. What comes after it is not known then, and not wrong.
    #[test_case("" => "unclear: rank 0: the input `w` has two axes of 4 cells, `h` and `k`, and the recording does not say which is which"; "not said")]
    #[test_case(" axes h,k" => "matches"; "in the order of the system")]
    #[test_case(" axes k,h" => "different: rank 0, f.py:1: the result is `y` with its cells in another order"; "the other way round")]
    fn a_square(axes: &str) -> String {
        let system = r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load w ← ext → w : {h:4, k:4} f32 ^
  chip:e1: silu w[h, k] → y : {h:4, k:4} f32 ^  after(chip:ld1)
  return y
"#;
        told(system, &[("0".into(), format!(r#"moonlet recording 1
rank 0 of 1
input w %0:float32[4,4]&0{axes}
aten::silu(self=%0) -> %1:float32[4,4]&1 @ f.py:1
result %1 @ f.py:1
finished
"#))])
    }

    /// `w` is {h:H, d:D, k:3}, and has one dimension for `h` and `d` in the run, which takes them apart. Both orders have the shape H·D × 3.
    #[test_case([2, 4], "" => "unclear: rank 0: the input `w` has another shape than in the plan\n  run    [8, 3]\n  plan   [2, 4, 3]"; "not said")]
    #[test_case([2, 4], " axes h·d,k" => "matches"; "said")]
    #[test_case([2, 4], " axes h*d,k" => "matches"; "said with a star")]
    #[test_case([2, 4], " axes d·h,k" => "different"; "the wrong order")]
    #[test_case([4, 4], " axes h·d,k" => "matches"; "axes of one size")]
    #[test_case([4, 4], " axes d·h,k" => "different"; "axes of one size in the wrong order")]
    #[test_case([2, 4], " axes h,k" => "different: rank 0: the input `w` has no axis `d`\n  run    {h, k}\n  plan   {h, d, k}\n             ^"; "one is missing")]
    fn two_axes_in_one(sizes: [usize; 2], axes: &str) -> String {
        let ([h, d], n) = (sizes, sizes[0] * sizes[1]);
        let ty = format!("{{h:{h}, d:{d}, k:3}} f32 ^");
        let system = format!(r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load w ← ext → w : {ty}
  chip:e1: silu w[h, d, k] → y : {ty}  after(chip:ld1)
  return y
"#);
        let said = told(&system, &[("0".into(), format!(r#"moonlet recording 1
rank 0 of 1
input w %0:float32[{n},3]&0{axes}
aten::view(self=%0, size=[{h}, {d}, 3]) -> %1:float32[{h},{d},3]&0 @ f.py:1
aten::silu(self=%1) -> %2:float32[{h},{d},3]&2 @ f.py:2
result %2 @ f.py:3
finished
"#))]);
        if said.contains("rank 0:") { said } else { said.split(':').next().unwrap().to_string() }
    }

    /// The system loads `x` and `w`, which have the same shape.
    #[test_case("x %0:float32[4]&0", "w %1:float32[4]&1" => "matches"; "two tensors")]
    #[test_case("x %0:float32[4]&0", "x %1:float32[4]&1" => "unclear: rank 0: the recording gives the name `x` to two tensors; rank 0: the recording does not say which tensor is the input `w`, or the run does not read it"; "two tensors with one name")]
    #[test_case("x %1:float32[4]&0", "w %1" => "unclear: rank 0: the recording gives two names to one tensor: `x` and `w`"; "one tensor with two names")]
    #[test_case("v %1:float32[4]&0", "w %1:float32[4]&0" => "unclear: rank 0: the recording gives two names to one tensor: `v` and `w`; rank 0: the run reads `v`, which the plan does not load\n  note: the plan loads `x`, which the run does not name"; "one of them unknown")]
    #[test_case("x %0:float32[4]&0", "v %1:float32[4]&1" => "unclear: rank 0: the run reads `v`, which the plan does not load\n  note: the plan loads `w`, which the run does not name"; "a name that is not there")]
    fn names_and_tensors(a: &str, b: &str) -> String {
        let system = r#"topology
  level chip device
  level node = chip × 1  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {h:4} f32 ^
  chip:ld2: load w ← ext → w : {h:4} f32 ^
  chip:e1: silu w[h] → y : {h:4} f32 ^  after(chip:ld2)
  return y
"#;
        told(system, &[("0".into(), format!(r#"moonlet recording 1
rank 0 of 1
input {a}
input {b}
aten::silu(self=%1) -> %2:float32[4]&2 @ f.py:1
result %2 @ f.py:1
finished
"#))])
    }
}
