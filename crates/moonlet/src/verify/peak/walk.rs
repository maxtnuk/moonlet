//! Goes through a program line by line, with every round of its loops.
//!
//! The rounds of a loop with `ahead` are gone through in the order of their [`Turns`]. A device that overlaps them computes while it communicates, so a value can
//! be there during lines that are neither before nor after its own. For the default memory these count too. Only lines that
//! compute have values in other memories (ME5), and they are done one after the other, in this order.

use super::Held;
use crate::memory::Piece;
use crate::ops::Kind;
use crate::program::lines::Lines;
use crate::system::Placed;
use crate::topology::MemoryLine;
use crate::program::turns::Turns;
use crate::types::{Axis, BinaryName, Body, Carry, Coord, Digit, Rounds, Type, Value, ValueName};
use crate::verify::{Rule, SystemFinding};
use std::collections::HashMap;

/// A value, or a part of one, from the line that makes it to the last one that needs it. If lines overlap, it can have more than one.
#[derive(Clone, Copy)]
pub(super) struct Span<'a> {
    pub(super) value: &'a ValueName,
    pub(super) cut: bool,
    pub(super) from: usize,
    pub(super) to: usize,
    /// The bytes on one device.
    pub(super) each: u64,
    /// The memory, as its place among the lines of the topology.
    pub(super) memory: usize,
    /// The devices that have it, as a place in the list of all owners.
    pub(super) owner: usize,
}

impl Span<'_> {
    /// It, if so many devices that share the memory have one.
    pub(super) fn held(&self, devices: usize) -> Held {
        Held { value: self.value.clone(), cut: self.cut, each: self.each, devices }
    }
}

/// Everything that is in a memory at some step.
pub(super) struct Spans<'a> {
    /// The number of steps.
    pub(super) steps: usize,
    pub(super) owners: Vec<&'a [Coord]>,
    pub(super) all: Vec<Span<'a>>,
}

impl Spans<'_> {
    /// The bytes in memory number `memory` during every step. `devices` says how many devices with these owners share it.
    pub(super) fn during(&self, memory: usize, devices: &[usize]) -> Vec<u128> {
        // no sum of u64 is too large for it
        let (mut comes, mut goes) = (vec![0u128; self.steps], vec![0u128; self.steps]);
        for s in self.all.iter().filter(|s| s.memory == memory) {
            let bytes = s.each as u128 * devices[s.owner] as u128;
            comes[s.from] += bytes;
            goes[s.to] += bytes;
        }
        let mut now = 0;
        let step = |(comes, goes)| {
            let there = now + comes;
            now = there - goes;
            there
        };
        comes.into_iter().zip(goes).map(step).collect()
    }

    /// What is there during step `i`, the largest first.
    pub(super) fn at(&self, memory: usize, devices: &[usize], i: usize) -> Vec<Held> {
        let held = self.all.iter().filter(|s| s.memory == memory && s.from <= i && i <= s.to && devices[s.owner] > 0);
        Held::sorted(held.map(|s| s.held(devices[s.owner])))
    }
}

/// A line that is done, once for every round.
#[derive(Clone, Copy)]
pub(super) struct Step<'a> {
    /// The line of the text, counted from 0 at the first instruction, and what stands there.
    pub(super) line: usize,
    pub(super) text: &'a Placed,
    /// The same with the number of the round in its name.
    pub(super) round: &'a Placed,
}

/// More steps than this are not counted, so that a check does not take long.
const MOST: usize = 1_000_000;

/// Goes through the lines as they are done, and keeps what is there from when to when.
pub(super) struct Walk<'a, 'l> {
    memories: &'a [MemoryLine],
    /// How many numbers a digit has that is not one of a loop.
    count: &'l dyn Fn(&Digit) -> Option<usize>,
    /// The line of the first instruction.
    start: usize,
    /// The loops around the lines.
    loops: Vec<&'a Rounds>,
    steps: Vec<Step<'a>>,
    owners: Vec<&'a [Coord]>,
    spans: Vec<Span<'a>>,
    /// What the names mean now: the place in `spans`, and the type.
    made: HashMap<&'a ValueName, Known<'a>>,
}

impl<'a, 'l> Walk<'a, 'l> {
    pub(super) fn new(memories: &'a [MemoryLine], count: &'l dyn Fn(&Digit) -> Option<usize>, start: usize) -> Walk<'a, 'l> {
        Walk { memories, count, start, loops: vec![], steps: vec![], owners: vec![], spans: vec![], made: HashMap::new() }
    }

    /// The end of the program, which returns these values.
    pub(super) fn end(mut self, returns: &[ValueName]) -> (Vec<Step<'a>>, Spans<'a>) {
        let last: Vec<_> = returns.iter().filter_map(|r| self.made.get(r)).map(|(k, _)| *k).collect();
        self.keep(last);
        let spans = Spans { steps: self.steps.len(), owners: self.owners, all: self.spans };
        (self.steps, spans)
    }

    fn bad(&self, s: Step, detail: String) -> Box<SystemFinding> {
        Box::new(SystemFinding { rule: Rule::ME4, line: self.start + s.line, at: Some(s.text.at()), detail })
    }

    /// The memory of a value and its bytes there, with these splits of its axes. If the topology has no `memory` lines, all values are in
    /// one place without gaps, which is number 0.
    fn room(&self, s: Step, v: &ValueName, ty: &Type, axes: &[(&Axis, &[Digit])]) -> Result<(usize, u64), Box<SystemFinding>> {
        let count = |d: &Digit| match self.loops.iter().find(|r| r.name == d.level) {
            Some(r) => Some(r.count),
            None => (self.count)(d),
        };
        let memory = self.memories.iter().position(|m| ty.memory.as_ref().map_or(m.from.is_none(), |n| *n == m.name));
        let fits = match memory {
            None if !self.memories.is_empty() => Err("there is no such memory".to_string()),
            m => ty.room(m.map(|m| &self.memories[m]), axes, &count).map(|each| (m.unwrap_or(0), each)),
        };
        fits.map_err(|why| self.bad(s, format!("the bytes of {v} : {ty} cannot be counted: {why}")))
    }

    fn owner(&mut self, of: &'a [Coord]) -> usize {
        self.owners.iter().position(|o| *o == of).unwrap_or_else(|| {
            self.owners.push(of);
            self.owners.len() - 1
        })
    }

    /// A value is there from step `i` on.
    fn make(&mut self, s: Step, i: usize, o: &'a Value) -> Result<usize, Box<SystemFinding>> {
        let axes: Vec<_> = o.ty.axes.iter().map(|a| (a, &a.split[..])).collect();
        let (memory, each) = self.room(s, &o.name, &o.ty, &axes)?;
        let owner = self.owner(&o.ty.owner);
        self.spans.push(Span { value: &o.name, cut: false, from: i, to: i, each, memory, owner });
        Ok(self.spans.len() - 1)
    }

    /// These values are still there at the last step so far.
    fn keep(&mut self, all: impl IntoIterator<Item = usize>) {
        let now = self.steps.len() - 1;
        all.into_iter().for_each(|k| self.spans[k].to = now);
    }

    pub(super) fn line(&mut self, s: Step<'a>) -> Result<(), Box<SystemFinding>> {
        let ins = &s.round.instr;
        if let (Kind::Loop { rounds, carry }, Some(body)) = (ins.op.kind(), ins.bodies.first()) {
            return self.rounds(s, rounds, carry, body);
        }
        if self.steps.len() == MOST {
            return Err(self.bad(s, format!("what the memories need cannot be counted: with all rounds of its loops, the program does more than {MOST} lines")));
        }
        let i = self.steps.len();
        self.steps.push(s);
        let read: Vec<usize> = ins.op.inputs().into_iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();
        self.keep(read);
        for x in ins.op.written_axes() {
            let Some((_, ty)) = self.made.get(&x.value).copied() else { continue };
            let read = |a: &Axis| x.axes.iter().find(|r| r.name == a.name).map(|r| &r.split[..]);
            let axes: Vec<_> = ty.axes.iter().map(|a| (a, read(a).unwrap_or(&a.split))).collect();
            if axes.iter().any(|(a, split)| a.split != *split) {
                let (memory, each) = self.room(s, &x.value, ty, &axes)?;
                let owner = self.owner(&ins.out.ty.owner);
                self.spans.push(Span { value: &x.value, cut: true, from: i, to: i, each, memory, owner });
            }
        }
        for o in ins.outs() {
            let k = self.make(s, i, o)?;
            self.made.insert(&o.name, (k, &o.ty));
        }
        Ok(())
    }

    /// A `move` of another program, which reads the value `x` of this one.
    pub(super) fn taken(&mut self, s: Step<'a>, x: &ValueName) {
        self.steps.push(s);
        let read = self.made.get(x).map(|(k, _)| *k);
        self.keep(read);
    }

    /// All rounds of the loop on the line `s`.
    fn rounds(&mut self, s: Step<'a>, rounds: &'a Rounds, carry: &'a [Carry], body: &'a Body) -> Result<(), Box<SystemFinding>> {
        // what is put together out of the rounds has its place from the first line on
        let first = self.steps.len();
        let joined: Vec<&'a Value> = s.round.instr.outs().skip(carry.len()).collect();
        let places = joined.iter().map(|o| self.make(s, first, o)).collect::<Result<Vec<_>, _>>()?;
        let around: Vec<usize> = body.reads(carry).into_iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();

        let texts = s.text.instr.bodies.first().map_or(&[][..], |b| &b.lines);
        let mut at = s.line + 1;
        let lines: Vec<Step> = Lines::in_block(s.text.binary.as_str(), texts).into_iter().map(|k| {
            let step = Step { line: at, text: &texts[k], round: &body.lines[k] };
            at += texts[k].instr.height();
            step
        }).collect();

        self.loops.push(rounds);
        let mut now: Vec<_> = carry.iter().filter_map(|c| self.made.get(&c.first).copied()).collect();
        // more lines than are counted are refused before they are put in order
        let overlap = rounds.ahead > 0 && rounds.count.saturating_mul(lines.len()) <= MOST;
        if let Some(turns) = s.round.turns().filter(|_| overlap) {
            now = self.overlapped(&turns, &lines, (carry, body), rounds)?;
        }
        for _ in 0..if overlap { 0 } else { rounds.count } {
            self.made.extend(carry.iter().map(|c| &c.name).zip(now));
            lines.iter().try_for_each(|l| self.line(*l))?;
            now = body.yields.iter().filter_map(|v| self.made.get(v).copied()).collect();
            // what is yielded is read at the end of the round
            self.keep(now.iter().map(|(k, _)| *k).collect::<Vec<_>>());
        }
        self.loops.pop();
        self.keep(around.into_iter().chain(places.iter().copied()));
        let carried = s.round.instr.outs().take(carry.len()).zip(now).map(|(o, (k, _))| (&o.name, (k, &o.ty)));
        self.made.extend(carried.chain(joined.into_iter().zip(places).map(|(o, k)| (&o.name, (k, &o.ty)))));
        Ok(())
    }

    /// All rounds of a loop with `ahead`. Gives what the last round yields.
    fn overlapped(&mut self, turns: &Turns<'a>, lines: &[Step<'a>], (carry, body): (&'a [Carry], &'a Body), rounds: &Rounds) -> Result<Vec<Known<'a>>, Box<SystemFinding>> {
        let (begin, around) = (self.spans.len(), self.made.clone());
        let mut each: Vec<HashMap<&'a ValueName, Known<'a>>> = vec![HashMap::new(); rounds.count];
        let find = |each: &[HashMap<_, Known<'a>>], v: &'a ValueName, round: usize| match turns.value(v, round) {
            (Some(r), v) => each[r].get(v).copied(),
            (None, v) => around.get(v).copied(),
        };
        let mut beside = Beside { begin, times: Times::default(), needs: vec![] };
        for t in &turns.all {
            let step = self.steps.len();
            let yielded: Vec<Known> = match t.line {
                Some(k) => {
                    let names = carry.iter().filter_map(|c| Some((&c.name, find(&each, &c.name, t.round)?)));
                    let names: Vec<_> = names.chain(each[t.round].iter().map(|(v, x)| (*v, *x))).collect();
                    self.made.extend(names);
                    let l = lines.iter().find(|l| std::ptr::eq(l.round, &body.lines[k])).expect("all lines of the body are there");
                    self.line(*l)?;
                    each[t.round].extend(l.round.instr.outs().filter_map(|o| self.made.get_key_value(&o.name)).map(|(v, x)| (*v, *x)));
                    vec![]
                }
                None => body.yields.iter().filter_map(|v| find(&each, v, t.round)).collect(),
            };
            let yielded: Vec<usize> = yielded.into_iter().map(|y| y.0).collect();
            beside.turn(self, step, t.line.map(|k| &body.lines[k]), &t.before, &yielded);
        }
        beside.end(self);
        Ok(body.yields.iter().filter_map(|v| find(&each, v, rounds.count - 1)).collect())
    }
}

impl<'a> Walk<'a, '_> {
    /// All lines of a device that computes while it communicates, and the end of its program.
    pub(super) fn queues(&mut self, lines: &[Queued<'a>], returns: &[ValueName]) -> Result<Overlap, Box<SystemFinding>> {
        let mut beside = Beside { begin: 0, times: Times::default(), needs: vec![] };
        for (line, q) in lines.iter().enumerate() {
            let (step, s) = (self.steps.len(), Step { line, text: q.line, round: q.line });
            if q.makes {
                self.line(s)?;
            } else {
                self.steps.push(s);
                let read: Vec<usize> = q.line.instr.reads().into_iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();
                self.keep(read);
            }
            beside.turn(self, step, Some(q.line), q.before, &[]);
        }
        let returned: Vec<usize> = returns.iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();
        let all: Vec<usize> = (0..lines.len()).collect();
        beside.turn(self, self.steps.len(), None, &all, &returned);
        let overlap = Overlap { needs: beside.needs.clone(), steps: beside.times.turns.iter().filter_map(|t| t.steps).collect() };
        beside.end(self);
        Ok(overlap)
    }
}

/// Which lines need the values of a device whose lines overlap.
pub(super) struct Overlap {
    /// For each of the first spans, the lines that need it, first the one that makes it. The number after the last line stands for the end.
    pub(super) needs: Vec<Vec<usize>>,
    /// The first and the last step of every line.
    pub(super) steps: Vec<(usize, usize)>,
}

/// A line of a device program whose lines overlap.
#[derive(Debug, Clone, Copy)]
pub struct Queued<'a> {
    pub line: &'a Placed,
    /// The lines that have to end before it begins, by their numbers, which are smaller than its own. They include the line before it in every queue that it is in.
    pub before: &'a [usize],
    /// Whether the device has the results. The one that sends a message has not.
    pub makes: bool,
}

/// Finds during which other lines a value can be there, if the lines overlap.
struct Beside<'a> {
    /// The first value that is meant, as a place in [`Walk::spans`].
    begin: usize,
    times: Times<'a>,
    /// The turns that need each value, first the one that makes it.
    needs: Vec<Vec<usize>>,
}

impl<'a> Beside<'a> {
    /// The next turn, whose first step was `step`: a line, or the end of a round or of the program, which needs the values `yielded`.
    fn turn(&mut self, walk: &mut Walk<'a, '_>, step: usize, line: Option<&'a Placed>, before: &[usize], yielded: &[usize]) {
        let at = self.times.turns.len();
        let lanes = line.map_or_else(|| vec![Lane::End], |l| l.lanes().into_iter().map(|b| b.map_or(Lane::Compute, Lane::Binary)).collect());
        self.times.add(lanes, before, line.map(|_| (step, walk.steps.len() - 1)));
        self.needs.resize(walk.spans.len() - self.begin, vec![at]);
        for (k, s) in walk.spans[self.begin..].iter_mut().enumerate() {
            let read = yielded.contains(&(self.begin + k));
            if read {
                // at the end of the round, after its last line
                s.to = s.to.max(step.saturating_sub(1));
            }
            if (read || line.is_some() && s.to >= step) && self.needs[k] != [at] {
                self.needs[k].push(at);
            }
        }
    }

    /// After the last turn: adds the times at which values can be there beside those that the walk has found.
    fn end(self, walk: &mut Walk<'a, '_>) {
        let default = walk.memories.iter().position(|m| m.from.is_none()).unwrap_or(0);
        for (k, users) in self.needs.into_iter().enumerate() {
            let s = walk.spans[self.begin + k];
            if s.memory == default {
                walk.spans.extend(self.times.beside(&users).into_iter().map(|(from, to)| Span { from, to, ..s }));
            }
        }
    }
}

/// The place of a value in the list of all, and its type.
type Known<'a> = (usize, &'a Type);

/// Who does a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Lane<'a> {
    /// What computes. It does one line at a time.
    Compute,
    Binary(&'a BinaryName),
    /// The end of a round, where the results are put together, or that of the program.
    End,
}

/// Which turns can be done at the same time: lines of a program, or of a loop in one of its rounds. A turn is given by its place in the order.
#[derive(Default)]
struct Times<'a> {
    turns: Vec<Time<'a>>,
    /// Those where the device computes.
    computes: Vec<usize>,
}

struct Time<'a> {
    lanes: Vec<Lane<'a>>,
    /// The last turn of every lane that is over when this one begins. So are those before it in its lane.
    over: HashMap<Lane<'a>, usize>,
    /// The first and the last step. None for the end of a round, which is no line.
    steps: Option<(usize, usize)>,
}

impl<'a> Times<'a> {
    fn add(&mut self, lanes: Vec<Lane<'a>>, before: &[usize], steps: Option<(usize, usize)>) {
        let at = self.turns.len();
        let mut over: HashMap<_, usize> = HashMap::new();
        for b in before {
            let earlier = &self.turns[*b];
            for (l, k) in earlier.over.iter().map(|(l, k)| (*l, *k)).chain(earlier.lanes.iter().map(|l| (*l, *b))) {
                over.entry(l).and_modify(|m| *m = k.max(*m)).or_insert(k);
            }
        }
        if lanes.contains(&Lane::Compute) {
            self.computes.push(at);
        }
        self.turns.push(Time { lanes, over, steps });
    }

    /// Whether `b` is over when `a` begins.
    fn is_over(&self, b: usize, a: usize) -> bool {
        self.turns[b].lanes.first().is_some_and(|l| self.turns[a].over.get(l).is_some_and(|k| *k >= b))
    }

    /// Whether a value can be there during turn `k`, which none of its `users` is. If the device computes then, that is a moment while it does. A turn that
    /// communicates stands for the time after the last line that was computed before it, and before the next one. All other moments with it are those of lines that compute.
    fn there(&self, users: &[usize], k: usize) -> bool {
        let next = self.computes.partition_point(|c| *c < k);
        let (last, next) = match self.computes.get(next) {
            Some(c) if *c == k => return !self.is_over(k, users[0]) && users.iter().any(|u| !self.is_over(*u, k)),
            next => (self.computes[..self.computes.partition_point(|c| *c < k)].last(), next),
        };
        let made = next.is_none_or(|n| users[0] < *n);
        made && last.is_none_or(|l| users.iter().any(|u| u != l && !self.is_over(*u, *l)))
    }

    /// The steps before the first and after the last of its `users` during which a value can be there.
    fn beside(&self, users: &[usize]) -> Vec<(usize, usize)> {
        let (made, last) = (users[0], users[users.len() - 1]);
        // what the device computes is one after the other, so before the last of it that is over when the value is made, nothing is there. Nor is
        // there anything after the first of it that begins when all users are over
        let before = self.computes[..self.computes.partition_point(|c| *c < made)].iter().rev().find(|c| self.is_over(**c, made));
        let after = self.computes[self.computes.partition_point(|c| *c <= last)..].iter().find(|c| users.iter().all(|u| self.is_over(*u, **c)));
        let there = (before.map_or(0, |c| c + 1)..made).chain(last + 1..after.map_or(self.turns.len(), |c| *c)).filter(|k| self.there(users, *k));
        there.filter_map(|k| self.turns[k].steps).collect()
    }
}

impl Type {
    /// The bytes that one device needs for the cells that these splits of the axes leave to it. Without gaps if there is no memory line.
    fn room(&self, m: Option<&MemoryLine>, axes: &[(&Axis, &[Digit])], count: &dyn Fn(&Digit) -> Option<usize>) -> Result<u64, String> {
        let mut piece = Piece { axes: vec![], elem: &self.elem };
        for (a, split) in axes {
            let cells = a.size.most().ok_or_else(|| format!("axis {} has no size, or too large a one", a.name))?;
            let parts = split.iter().try_fold(1usize, |n, d| n.checked_mul(count(d)?)).ok_or_else(|| format!("axis {} is split over what the topology does not have", a.name))?;
            piece.axes.push((&a.name, cells.div_ceil(parts) as u64));
        }
        m.map_or(Ok(piece.bytes()), |m| m.kind.bytes_needed(m, &piece).map_err(|e| e.to_string()))
    }
}
