//! The lines of a loop over layers.

use super::{Linker, Made, Which};
use crate::divided::{Argument, Run};
use crate::passes::lower::TOP;
use crate::passes::lower::names::{named, Series};
use crate::passes::lower::rounds::COUNT;
use crate::passes::lower::template::Source;
use crate::plan::shape::local;
use crate::plan::table::{FunctionId, Id, ValueId};
use moonlet::{Attr, Body, Carry, Instr, InstrId, InstrRef, Name, Op, Placed, Rounds, Type, Value, ValueName};
use std::collections::HashSet;

impl<'a> Linker<'a> {
    pub(super) fn loop_id(&self, r: &Run) -> InstrRef {
        InstrRef { section: None, binary: self.leaf.clone(), id: InstrId { name: Series::Loop.id(r.number), layer: None } }
    }

    /// What a loop calls the value number `k` that goes from layer to layer: like the function does, unless something else in it has that name.
    pub(super) fn carried(&self, f: FunctionId, k: usize) -> ValueName {
        let made = |n: &Name| self.templates[f].lines.iter().flat_map(|l| &l.makes).any(|(m, _)| m.base == *n && m.suffix.is_empty());
        let loaded = |n: &Name| self.entries(f).into_iter().any(|v| self.ir.bodies[TOP].values[v].name == *n);
        let mut name = self.ir.bodies[f].values[ValueId::new(k)].name.clone();
        while made(&name) || loaded(&name) {
            name = Name::new(&format!("{name}_in")).expect("letters and digits");
        }
        ValueName { layer: self.layer(Which::Round), ..local(&name) }
    }

    /// The name of what a loop carries, if `s` is that.
    pub(super) fn in_carry(&self, s: Source, f: FunctionId) -> Option<ValueName> {
        match s {
            Source::Input(v) => self.calls[&f].given(v.index()).ok().map(|k| self.carried(f, k)),
            Source::Count => Some(ValueName { layer: self.layer(Which::Round), ..named(&self.ir.bodies[f].values[ValueId::FIRST].name, Some(COUNT)) }),
            _ => None,
        }
    }

    /// Layers as one loop. If they could also be written one by one, its result has the name that the result of its last layer has then.
    pub(super) fn looped(&self, f: FunctionId, run: Run) -> Placed {
        let (t, call) = (&self.templates[f], self.calls[&f]);
        let mut lines = vec![];
        self.entries(f).into_iter().for_each(|v| self.load_one(v, Which::Round, run.group, &mut lines));
        lines.extend((0..t.lines.len()).map(|l| self.line(l, f, Which::Round, run.group)));
        let mut first = vec![];
        let mut names: Vec<ValueName> = (0..call.first.len()).map(|k| self.carried(f, k)).collect();
        let outs: Vec<(ValueName, Type)> = match self.templates[TOP].rounds.get(&f) {
            Some(r) => {
                first.extend(call.first.iter().map(|v| self.outer(self.templates[TOP].from[v])).chain(r.start.map(|s| self.outer(s))));
                names.extend(r.start.and_then(|_| self.in_carry(Source::Count, f)));
                r.outs.clone()
            }
            None => {
                let Source::Line(line, result) = t.passed_on() else { unreachable!("no other function becomes a loop") };
                first.push(self.passed(f, run.first));
                vec![(self.name(line, result, f, Which::Layer(run.first + run.count - 1)), t.lines[line].makes[result].1.clone())]
            }
        };
        let (first, mut after): (Vec<_>, Vec<_>) = first.into_iter().map(|m| self.read(m, run.group)).unzip();
        after.extend(self.waits(f, run));
        let mut seen = HashSet::new();
        after.retain(|at| seen.insert(at.clone()));
        let rounds = Rounds { name: self.round.clone(), first: run.first, count: run.count, ahead: 0 };
        let carry = names.into_iter().zip(first).map(|(name, first)| Carry { name, first }).collect();
        let op = Op::new("loop", vec![], vec![Attr::Rounds(rounds), Attr::Carry(carry)]).expect("loop is always there");
        let yields = t.returned.iter().map(|s| self.in_carry(*s, f).unwrap_or_else(|| self.read(self.inner(*s, f, Which::Round), run.group).0)).collect();
        let owner = self.ir.plan.owner(run.group);
        let mut outs = outs.into_iter().map(|(name, ty)| Value { name, ty: Type { owner: owner.clone(), ..ty } });
        let out = outs.next().expect("something goes from layer to layer");
        let InstrRef { binary, id, .. } = self.loop_id(&run);
        Placed { binary, instr: Instr { id, op, out, more: outs.collect(), after, bodies: vec![Body { lines, yields }] } }
    }

    /// What makes the values that all layers of a loop read.
    fn waits(&self, f: FunctionId, run: Run) -> impl Iterator<Item = InstrRef> {
        let t = &self.templates[f];
        let read = t.lines.iter().flat_map(|l| &l.reads).chain(&t.returned);
        read.filter_map(move |s| Some(self.read(self.shared(*s, f)?, run.group).1))
    }

    /// What all layers of `f` read alike, if `s` is such a value.
    pub(super) fn shared(&self, s: Source, f: FunctionId) -> Option<Made> {
        match s {
            Source::Ones(k) => Some(self.outer(self.templates[TOP].rounds[&f].ones[k])),
            Source::Input(v) => match self.calls[&f].given(v.index()) {
                Err(Argument::Shared(v) | Argument::Lookup(v)) => Some(self.outer(self.templates[TOP].from[&v])),
                _ => None,
            },
            _ => None,
        }
    }
}
