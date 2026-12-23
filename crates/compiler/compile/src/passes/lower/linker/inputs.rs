//! The instructions that load the inputs and pad them.

use super::{Call, Linker, Made, Which};
use crate::divided::{Argument, Divided};
use crate::passes::lower::TOP;
use crate::passes::lower::names::{Series, named, PADDED};
use crate::passes::lower::padding::paddings;
use crate::passes::lower::template::bare;
use crate::plan::shape::local;
use crate::plan::table::{FunctionId, ValueId};
use moonlet::{Attr, Instr, InstrId, InstrRef, Op, Operand, Placed, Type, Value, ValueName};
use std::collections::HashMap;

impl<'a> Linker<'a> {
    pub(super) fn load(&self) -> Vec<Placed> {
        let mut all = vec![];
        for v in self.ir.plan.functions[TOP].values.ids() {
            if self.calls.iter().any(|(f, c)| !c.loops.is_empty() && self.entries(*f).contains(&v)) {
                continue; // every round loads its own
            }
            for copy in self.loads[&v].1.map_or(vec![Which::Top], |n| (0..n).map(Which::Layer).collect()) {
                let layer = if let Which::Layer(l) = copy { Some(l) } else { None };
                self.load_one(v, copy, self.ir.loaded_by(v, layer), &mut all);
            }
        }
        all
    }

    /// Loads an input and pads it.
    pub(super) fn load_one(&self, v: ValueId, copy: Which, group: Option<usize>, all: &mut Vec<Placed>) {
        let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
        if let Some(axis) = self.ir.stack(v) {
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

/// The number of the `load` of every input, and how many layers have an entry of their own.
type Loads = HashMap<ValueId, (usize, Option<usize>)>;

/// The number of the first `pad` of every input that has some, and how many there are.
type Pads = HashMap<ValueId, (usize, usize)>;

/// Counts the instructions for the inputs, those without a layer and those with one by themselves. The last result is the number of `pad`
/// instructions of both.
pub(super) fn numbers(ir: &Divided, calls: &HashMap<FunctionId, Call>) -> (Loads, Pads, [usize; 2]) {
    let layers = |v: ValueId| calls.values().find(|c| c.others.contains(&Argument::Entry(v))).map(|c| c.layers);
    let (mut loads, mut pads) = (HashMap::new(), HashMap::new());
    let (mut loaded, mut padded) = ([0, 0], [0, 0]);
    for v in ir.plan.functions[TOP].values.ids() {
        let layers = layers(v);
        let k = layers.is_some() as usize;
        loaded[k] += 1;
        loads.insert(v, (loaded[k], layers));
        let axes = ir.bodies[TOP].values[v].shape.axes.iter().filter(|x| x.padded.is_some()).count();
        if axes > 0 {
            pads.insert(v, (padded[k] + 1, axes));
        }
        padded[k] += axes;
    }
    (loads, pads, padded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, looped, value};

    /// Inputs with and without a layer are counted by themselves, and `pad` instructions apart from `load`.
    #[test]
    fn numbers_of_inputs() {
        let d = looped(&context(1, 6, "  chip: (t:2 · h:3)"), "g(x, w, v):\n  return x * w * v\n\nf(x : {t:7, h:4}, v : {layer:2, h}, c : {k:2}, w : {layer, t}):\n  return repeat g over layer (x ; w, v)\n");
        let (loads, pads, padded) = numbers(&d, &super::super::calls(&d));
        let of = |n: &str| (loads[&value(&d, n)], pads.get(&value(&d, n)).copied());
        assert_eq!(of("x"), ((1, None), Some((1, 2))));
        assert_eq!(of("v"), ((1, Some(2)), Some((1, 1))));
        assert_eq!(of("c"), ((2, None), None));
        assert_eq!(of("w"), ((2, Some(2)), Some((2, 1))));
        assert_eq!(padded, [2, 2]);
    }
}
