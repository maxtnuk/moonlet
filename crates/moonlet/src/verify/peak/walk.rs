//! Goes through a program line by line, with every round of its loops.

use super::Held;
use crate::memory::Piece;
use crate::ops::Kind;
use crate::program::lines::Lines;
use crate::system::Placed;
use crate::topology::{MemoryLine, Topology};
use crate::types::{Axis, Body, Carry, Coord, Digit, Rounds, Type, Value, ValueName};
use crate::verify::{Levels, Rule, SystemFinding};
use std::collections::HashMap;

/// A value, or a part of one, from the line that makes it to the last one that needs it.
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
        let mut values: Vec<Held> = held.map(|s| Held { value: s.value.clone(), cut: s.cut, each: s.each, devices: devices[s.owner] }).collect();
        values.sort_by_key(|h| std::cmp::Reverse(h.bytes()));
        values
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
    topology: &'a Topology,
    levels: &'l Levels,
    /// The line of the first instruction.
    start: usize,
    /// The loops around the lines.
    loops: Vec<&'a Rounds>,
    steps: Vec<Step<'a>>,
    owners: Vec<&'a [Coord]>,
    spans: Vec<Span<'a>>,
    /// What the names mean now: the place in `spans`, and the type.
    made: HashMap<&'a ValueName, (usize, &'a Type)>,
}

impl<'a, 'l> Walk<'a, 'l> {
    pub(super) fn new(topology: &'a Topology, levels: &'l Levels, start: usize) -> Walk<'a, 'l> {
        Walk { topology, levels, start, loops: vec![], steps: vec![], owners: vec![], spans: vec![], made: HashMap::new() }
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
            None => self.levels.count(d),
        };
        let memory = self.topology.memories.iter().position(|m| ty.memory.as_ref().map_or(m.from.is_none(), |n| *n == m.name));
        let fits = match memory {
            None if !self.topology.memories.is_empty() => Err("there is no such memory".to_string()),
            m => ty.room(m.map(|m| &self.topology.memories[m]), axes, &count).map(|each| (m.unwrap_or(0), each)),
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
        for _ in 0..rounds.count {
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
        m.map_or(Ok(piece.bytes()), |m| m.kind.room(m, &piece).map_err(|e| e.to_string()))
    }
}
