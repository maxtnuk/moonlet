//! The instructions that load the inputs and pad them.

use super::{Linker, Made, Which};
use crate::passes::divided::{local, Argument, Step};
use crate::passes::lower::names::{named, Series, PADDED};
use crate::passes::lower::padding::paddings;
use crate::passes::lower::template::bare;
use crate::passes::lower::TOP;
use crate::table::{AxisId, FunctionId, ValueId};
use moonlet::{Attr, Instr, InstrId, InstrRef, Op, Operand, Placed, Type, Value, ValueName};

impl<'a> Linker<'a> {
    pub(super) fn load(&self) -> Vec<Placed> {
        let mut all = vec![];
        for v in self.ir.plan.functions[TOP].values.ids() {
            if self.loops.keys().any(|f| self.entries(*f).contains(&v)) {
                continue; // every round loads its own
            }
            for copy in self.loads[&v].1.map_or(vec![Which::Top], |n| (0..n).map(Which::Layer).collect()) {
                let layer = if let Which::Layer(l) = copy { Some(l) } else { None };
                self.load_one(v, copy, self.place(v, layer), &mut all);
            }
        }
        all
    }

    /// The group that loads an input, or its entry for a layer, which is where the layer is.
    pub(super) fn place(&self, v: ValueId, layer: Option<usize>) -> Option<usize> {
        let divided = self.stack(v).is_some_and(|axis| self.ir.plan.divides_layers(axis));
        layer.filter(|_| divided).map_or(self.ir.bodies[TOP].values[v].place.group, |l| self.ir.plan.group(l))
    }

    /// The axis of the layers, if each reads an entry of its own of this input.
    fn stack(&self, v: ValueId) -> Option<AxisId> {
        self.ir.bodies[TOP].steps.iter().find_map(|s| match s {
            Step::Repeat { axis, others, .. } if others.contains(&Argument::Entry(v)) => Some(*axis),
            _ => None,
        })
    }

    /// Loads an input and pads it.
    pub(super) fn load_one(&self, v: ValueId, copy: Which, group: Option<usize>, all: &mut Vec<Placed>) {
        let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
        if let Some(axis) = self.stack(v) {
            shape.axes.retain(|x| x.axis != axis);
        }
        let whole = shape.unpadded();
        let ty = self.ir.plan.shape_type(&whole);
        let owner = self.ir.plan.owner(group);
        let (name, mut at) = self.loaded(v, copy);
        let op = Op::new("load", vec![Operand { value: name.clone(), axes: vec![] }], vec![Attr::Coords(vec![])]).expect("load is always there");
        all.push(Placed { binary: self.leaf.clone(), instr: Instr { id: at.id.clone(), op, out: Value { name: name.clone(), ty: Type { owner: owner.clone(), ..ty } }, more: vec![], after: vec![], bodies: vec![] } });
        let mut x = name.clone();
        for (k, p) in paddings(&self.ir.plan, &whole, &shape, PADDED).into_iter().enumerate() {
            let id = InstrId { name: Series::Pad.id(self.pads[&v].0 + k), layer: self.layer(copy) };
            let op = bare(self.known, "pad", x, p.attrs).expect("pad is always there");
            x = ValueName { suffix: named(&self.ir.bodies[TOP].values[v].name, Some(&p.suffix)).suffix, ..name.clone() };
            let after = vec![std::mem::replace(&mut at, InstrRef { section: None, binary: self.leaf.clone(), id: id.clone() })];
            all.push(Placed { binary: self.leaf.clone(), instr: Instr { id, op, out: Value { name: x.clone(), ty: Type { owner: owner.clone(), ..p.ty } }, more: vec![], after, bodies: vec![] } });
        }
    }

    /// The inputs of which every layer of `f` reads an entry of its own, once each and in the order of the inputs.
    pub(super) fn entries(&self, f: FunctionId) -> Vec<ValueId> {
        let has = |v: &ValueId| self.calls[&f].others.contains(&Argument::Entry(*v));
        self.ir.plan.functions[TOP].values.ids().filter(has).collect()
    }

    /// An input of the function that is placed, as the model reads it.
    pub(super) fn input(&self, v: ValueId, copy: Which) -> Made {
        let (name, at) = self.loaded(v, copy);
        let Some((first, n)) = self.pads.get(&v) else { return (name, at) };
        let suffix = named(&self.ir.bodies[TOP].values[v].name, Some(PADDED)).suffix;
        (ValueName { suffix, ..name }, InstrRef { id: InstrId { name: Series::Pad.id(first + n - 1), layer: self.layer(copy) }, ..at })
    }

    /// What `load` gives.
    fn loaded(&self, v: ValueId, copy: Which) -> Made {
        let id = InstrId { name: Series::Load.id(self.loads[&v].0), layer: self.layer(copy) };
        let name = ValueName { layer: self.layer(copy), ..local(&self.ir.bodies[TOP].values[v].name) };
        (name, InstrRef { section: None, binary: self.leaf.clone(), id })
    }
}
