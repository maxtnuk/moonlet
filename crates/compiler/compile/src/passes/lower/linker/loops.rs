//! Layers as a loop: which can be one, and its lines.

use super::{Linker, Made, Which};
use crate::passes::divided::{local, Argument};
use crate::passes::lower::names::Series;
use crate::passes::lower::template::Source;
use crate::passes::lower::TOP;
use crate::table::{FunctionId, Id, ValueId};
use moonlet::{Attr, Body, Carry, Instr, InstrId, InstrRef, Name, Op, Placed, Rounds, Type, Value, ValueName};
use moonlet_logical::{Pos, Problem};

/// Layers that follow each other on the same devices: one loop.
#[derive(Debug, Clone, Copy)]
pub(super) struct Run {
    pub(super) first: usize,
    pub(super) count: usize,
    group: Option<usize>,
    /// Of the name of the loop, from 1.
    number: usize,
}

impl<'a> Linker<'a> {
    /// Decides which layers become loops.
    pub(super) fn find_loops(&mut self) {
        let mut number = 0;
        for f in self.templates[TOP].calls.iter().map(|(_, f)| *f).collect::<Vec<_>>() {
            let entries = self.entries(f);
            let groups = &self.calls[&f].groups;
            let shared = self.calls.keys().any(|g| *g != f && self.entries(*g).iter().any(|v| entries.contains(v)));
            let elsewhere = entries.iter().any(|v| groups.iter().enumerate().any(|(l, g)| self.place(*v, Some(l)) != *g));
            let why = match self.templates[f].returned {
                Source::Line(..) if shared => "another repeat reads the same stack of inputs",
                Source::Line(..) if elsewhere => "an input that has an entry for every layer is on other devices than the layers",
                Source::Line(..) => {
                    let mut runs: Vec<Run> = vec![];
                    for (l, group) in groups.iter().enumerate() {
                        match runs.last_mut().filter(|r| r.group == *group) {
                            Some(r) => r.count += 1,
                            None => {
                                number += 1;
                                runs.push(Run { first: l, count: 1, group: *group, number });
                            }
                        }
                    }
                    self.loops.insert(f, runs);
                    continue;
                }
                _ => "a layer gives back what it gets, so there is nothing to repeat",
            };
            self.one_by_one.push((f, why));
        }
    }

    /// Where a loop was asked for and there is none.
    pub(in crate::passes::lower) fn warnings(&self) -> Vec<Problem> {
        let one = |(f, why): &(FunctionId, &str)| {
            let message = format!("the layers of {} are written one by one and not as a loop: {why}", self.ir.plan.functions[*f].name);
            Problem { warning: true, ..Problem::error(Pos::NONE, message) }
        };
        self.one_by_one.iter().map(one).collect()
    }

    pub(super) fn loop_id(&self, r: &Run) -> InstrRef {
        InstrRef { section: None, binary: self.leaf.clone(), id: InstrId { name: Series::Loop.id(r.number), layer: None } }
    }

    /// What a loop calls the value that goes from layer to layer: like the function does, unless something else in it has that name.
    pub(super) fn carried(&self, f: FunctionId) -> ValueName {
        let v = ValueId::FIRST;
        let made = |n: &Name| self.templates[f].lines.iter().flat_map(|l| &l.makes).any(|(m, _)| m.base == *n);
        let loaded = |n: &Name| self.entries(f).into_iter().any(|v| self.ir.bodies[TOP].values[v].name == *n);
        let mut name = self.ir.bodies[f].values[v].name.clone();
        while made(&name) || loaded(&name) {
            name = Name::new(&format!("{name}_in")).expect("letters and digits");
        }
        ValueName { layer: self.layer(Which::Round), ..local(&name) }
    }

    /// Layers as one loop. Its result has the name that the result of its last layer has if the layers are written one by one.
    pub(super) fn looped(&self, f: FunctionId, run: Run) -> Placed {
        let t = &self.templates[f];
        let Source::Line(line, result) = t.returned else { unreachable!("no other function becomes a loop") };
        let (first, at) = self.read(self.passed(f, run.first), run.group);
        let mut after = vec![at];
        let mut lines = vec![];
        self.entries(f).into_iter().for_each(|v| self.load_one(v, Which::Round, run.group, &mut lines));
        for (l, from) in t.lines.iter().enumerate() {
            for s in &from.reads {
                if let Some(made) = self.shared(*s, f) {
                    let (_, at) = self.read(made, run.group);
                    if !after.contains(&at) {
                        after.push(at);
                    }
                }
            }
            lines.push(self.line(l, f, Which::Round, run.group));
        }
        let ty = Type { owner: self.ir.plan.owner(run.group), ..t.lines[line].makes[result].1.clone() };
        let out = Value { name: self.name(line, result, f, Which::Layer(run.first + run.count - 1)), ty };
        let rounds = Rounds { name: self.round.clone(), first: run.first, count: run.count };
        let op = Op::new("loop", vec![], vec![Attr::Rounds(rounds), Attr::Carry(vec![Carry { name: self.carried(f), first }])]).expect("loop is always there");
        let bodies = vec![Body { lines, yields: vec![self.name(line, result, f, Which::Round)] }];
        let InstrRef { binary, id, .. } = self.loop_id(&run);
        Placed { binary, instr: Instr { id, op, out, more: vec![], after, bodies } }
    }

    /// What all layers of `f` read alike, if `s` is such a value.
    pub(super) fn shared(&self, s: Source, f: FunctionId) -> Option<Made> {
        let Source::Input(v) = s else { return None };
        match self.calls[&f].others.get(v.index().checked_sub(1)?)? {
            Argument::Shared(v) => Some(self.outer(self.templates[TOP].from[v])),
            Argument::Entry(_) => None,
        }
    }
}
