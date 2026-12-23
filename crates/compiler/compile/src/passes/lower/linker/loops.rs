//! The lines of a loop over layers.

use super::{Linker, Made, Which};
use crate::passes::divided::{local, Argument, Run, TOP};
use crate::passes::lower::names::Series;
use crate::passes::lower::template::Source;
use crate::table::{FunctionId, Id, ValueId};
use moonlet::{Attr, Body, Carry, Instr, InstrId, InstrRef, Name, Op, Placed, Rounds, Type, Value, ValueName};

impl<'a> Linker<'a> {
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
