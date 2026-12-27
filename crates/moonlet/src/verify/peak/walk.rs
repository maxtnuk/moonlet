//! Goes through a program line by line, with every round of its loops, and keeps from when to when each value is there: from the line that makes it to the last
//! one that reads it, or to the end if it is returned. For the program in [`super`]:
//!
//! ```text
//! # one after the other
//! during  x    y    u    w    bytes
//! ld1     128  ·    ·    ·    128
//! g1      128  256  ·    ·    384
//! e1      128  256  128  ·    512
//! e2      ·    256  128  128  512
//! ```
//!
//! The rounds of a loop with `ahead` are gone through in the order of their [`Turns`], and [`Beside`] adds the lines that are neither before nor after a value.
//! Only for the default memory: values in other memories are of lines that compute (ME5), and those are done one after the other, in this order.

use super::beside::{Beside, Overlap};
use super::Held;
use crate::memory::Piece;
use crate::ops::Kind;
use crate::program::lines::Lines;
use crate::system::Placed;
use crate::topology::MemoryLine;
use crate::program::turns::Turns;
use crate::types::{Axis, Body, Carry, Coord, Digit, Rounds, Type, Value, ValueName};
use crate::verify::{Rule, SystemFinding};
use std::collections::HashMap;

/// A value, or a part of one, from the line that makes it to the last one that needs it. If lines overlap, it can have more than one.
#[derive(Clone, Copy)]
pub(super) struct Span<'a> {
    pub(super) value: &'a ValueName,
    pub(super) cut: bool,
    /// The step with the line that makes it, or that reads the part. If lines overlap, `from` can be earlier.
    pub(super) by: usize,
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
    /// `devices` of those that share the memory have one.
    pub(super) fn held(&self, devices: usize) -> Held {
        Held { value: self.value.clone(), cut: self.cut, each: self.each, devices }
    }
}

pub(super) struct Spans<'a> {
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

pub(super) struct Walk<'a, 'l> {
    memories: &'a [MemoryLine],
    /// How many numbers a digit has that is not one of a loop.
    count: &'l dyn Fn(&Digit) -> Option<usize>,
    /// The line of the text with the first instruction.
    start: usize,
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

    pub(super) fn end(mut self, returns: &[ValueName]) -> (Vec<Step<'a>>, Spans<'a>) {
        let last: Vec<_> = returns.iter().filter_map(|r| self.made.get(r)).map(|(k, _)| *k).collect();
        self.keep(last);
        let spans = Spans { steps: self.steps.len(), owners: self.owners, all: self.spans };
        (self.steps, spans)
    }

    fn bad(&self, s: Step, detail: String) -> Box<SystemFinding> {
        Box::new(SystemFinding { rule: Rule::ME4, line: self.start + s.line, at: Some(s.text.at()), detail, help: None })
    }

    /// The number of the memory that `v` is in, and its bytes on one device if its axes are split like this. If the topology has no `memory`
    /// lines, all values are in one place without gaps, which is number 0.
    fn place_and_bytes(&self, s: Step, v: &ValueName, ty: &Type, axes: &[(&Axis, &[Digit])]) -> Result<(usize, u64), Box<SystemFinding>> {
        let count = |d: &Digit| match self.loops.iter().find(|r| r.name == d.level) {
            Some(r) => Some(r.count),
            None => (self.count)(d),
        };
        let memory = self.memories.iter().position(|m| ty.memory.as_ref().map_or(m.from.is_none(), |n| *n == m.name));
        let fits = match memory {
            None if !self.memories.is_empty() => Err("there is no such memory".to_string()),
            m => ty.bytes_with(m.map(|m| &self.memories[m]), axes, &count).map(|each| (m.unwrap_or(0), each)),
        };
        fits.map_err(|why| self.bad(s, format!("the bytes of `{v} : {ty}` cannot be counted: {why}")))
    }

    fn default_memory(&self) -> usize {
        self.memories.iter().position(|m| m.from.is_none()).unwrap_or(0)
    }

    fn owner(&mut self, of: &'a [Coord]) -> usize {
        self.owners.iter().position(|o| *o == of).unwrap_or_else(|| {
            self.owners.push(of);
            self.owners.len() - 1
        })
    }

    /// Gives the place in `spans`.
    fn make(&mut self, s: Step, i: usize, o: &'a Value) -> Result<usize, Box<SystemFinding>> {
        let axes: Vec<_> = o.ty.axes.iter().map(|a| (a, &a.split[..])).collect();
        let (memory, each) = self.place_and_bytes(s, &o.name, &o.ty, &axes)?;
        let owner = self.owner(&o.ty.owner);
        self.spans.push(Span { value: &o.name, cut: false, by: i, from: i, to: i, each, memory, owner });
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
                let (memory, each) = self.place_and_bytes(s, &x.value, ty, &axes)?;
                let owner = self.owner(&ins.out.ty.owner);
                self.spans.push(Span { value: &x.value, cut: true, by: i, from: i, to: i, each, memory, owner });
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

    /// With `ahead`, the lines of several rounds are mixed, so `each` keeps what the names mean in every round. Gives what the last one yields.
    fn overlapped(&mut self, turns: &Turns<'a>, lines: &[Step<'a>], (carry, body): (&'a [Carry], &'a Body), rounds: &Rounds) -> Result<Vec<Known<'a>>, Box<SystemFinding>> {
        let (begin, around) = (self.spans.len(), self.made.clone());
        let mut each: Vec<HashMap<&'a ValueName, Known<'a>>> = vec![HashMap::new(); rounds.count];
        let find = |each: &[HashMap<_, Known<'a>>], v: &'a ValueName, round: usize| match turns.value(v, round) {
            (Some(r), v) => each[r].get(v).copied(),
            (None, v) => around.get(v).copied(),
        };
        let mut beside = Beside::new(begin);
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
            beside.turn(&mut self.spans, step..self.steps.len(), t.line.map(|k| &body.lines[k]), &t.before, &yielded);
        }
        let default = self.default_memory();
        beside.end(&mut self.spans, default);
        Ok(body.yields.iter().filter_map(|v| find(&each, v, rounds.count - 1)).collect())
    }
}

impl<'a> Walk<'a, '_> {
    /// Goes through the lines of a device program, where the device computes while it communicates.
    pub(super) fn queues(&mut self, lines: &[Queued<'a>], returns: &[ValueName]) -> Result<Overlap, Box<SystemFinding>> {
        let mut beside = Beside::new(0);
        for (line, q) in lines.iter().enumerate() {
            let (step, s) = (self.steps.len(), Step { line, text: q.line, round: q.line });
            if q.makes {
                self.line(s)?;
            } else {
                self.steps.push(s);
                let read: Vec<usize> = q.line.instr.reads().into_iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();
                self.keep(read);
            }
            beside.turn(&mut self.spans, step..self.steps.len(), Some(q.line), q.before, &[]);
        }
        let returned: Vec<usize> = returns.iter().filter_map(|v| self.made.get(v)).map(|(k, _)| *k).collect();
        let all: Vec<usize> = (0..lines.len()).collect();
        beside.turn(&mut self.spans, self.steps.len()..self.steps.len(), None, &all, &returned);
        let overlap = beside.overlap();
        let default = self.default_memory();
        beside.end(&mut self.spans, default);
        Ok(overlap)
    }
}

/// A line of a device program.
#[derive(Debug, Clone, Copy)]
pub struct Queued<'a> {
    pub line: &'a Placed,
    /// The lines that have to end before it begins, by their numbers, which are smaller than its own. They include the line before it in every queue that it is in.
    pub before: &'a [usize],
    /// Whether the device has the results. The one that sends a message has not.
    pub makes: bool,
}

/// The place of a value in the list of all, and its type.
type Known<'a> = (usize, &'a Type);

impl Type {
    /// The bytes that one device needs for the cells that these splits of the axes leave to it. Without gaps if there is no memory line.
    fn bytes_with(&self, m: Option<&MemoryLine>, axes: &[(&Axis, &[Digit])], count: &dyn Fn(&Digit) -> Option<usize>) -> Result<u64, String> {
        let mut piece = Piece { axes: vec![], elem: &self.elem };
        for (a, split) in axes {
            let cells = a.size.most().ok_or_else(|| format!("axis `{}` has no size, or too large a one", a.name))?;
            let parts = split.iter().try_fold(1usize, |n, d| n.checked_mul(count(d)?)).ok_or_else(|| format!("axis `{}` is split over what the topology does not have", a.name))?;
            piece.axes.push((&a.name, cells.div_ceil(parts) as u64));
        }
        m.map_or(Ok(piece.bytes()), |m| m.kind.bytes_needed(m, &piece).map_err(|e| e.to_string()))
    }
}
