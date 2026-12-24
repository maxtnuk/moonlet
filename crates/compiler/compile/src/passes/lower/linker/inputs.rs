//! The instructions that load the inputs and pad them.

use super::{Linker, Made, Which};
use crate::divided::Divided;
use crate::passes::lower::TOP;
use crate::passes::lower::names::{Series, named, PADDED};
use crate::passes::lower::template::bare;
use crate::plan::shape::local;
use crate::plan::AxisInfo;
use crate::plan::table::{AxisId, FunctionId, ValueId};
use moonlet::{FileAxis, Instr, InstrId, InstrRef, Layer, Name, Op, Placed, Type, Value, ValueName};
use std::collections::HashMap;

impl<'a> Linker<'a> {
    pub(super) fn load(&self) -> Vec<Placed> {
        let mut all = vec![];
        for v in self.ir.plan.functions[TOP].values.ids() {
            if self.calls.iter().any(|(f, c)| !c.loops.is_empty() && self.entries(*f).contains(&v)) {
                continue; // every round loads its own
            }
            if self.in_stacks.contains_key(&v) {
                continue; // that repeat loads it
            }
            for copy in self.loads[&v].layers.map_or(vec![Which::Top], |n| (0..n).map(Which::Layer).collect()) {
                let layer = if let Which::Layer(l) = copy { Some(l) } else { None };
                self.load_one(v, copy, self.ir.loaded_by(v, layer), &mut all);
            }
        }
        all
    }

    /// Loads an input and pads it.
    pub(super) fn load_one(&self, v: ValueId, copy: Which, group: Option<usize>, all: &mut Vec<Placed>) {
        let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
        let stack = self.ir.stack(v);
        let (source, file) = self.file(v, stack, copy);
        if let Some(axis) = stack {
            shape.axes.retain(|x| x.axis != axis);
        }
        let whole = shape.unpadded();
        let ty = self.ir.plan.shape_type(&whole);
        let owner = self.ir.plan.owner(group);
        let (name, mut at) = self.loaded(v, copy);
        let op = Op::load(source, file).expect("load is always there");
        all.push(Placed { binary: self.leaf.clone(), instr: Instr { id: at.id.clone(), op, out: Value { name: name.clone(), ty: Type { owner: owner.clone(), ..ty } }, more: vec![], after: vec![], bodies: vec![] } });
        let mut x = name.clone();
        for (k, p) in self.ir.plan.paddings(&whole, &shape, PADDED).into_iter().enumerate() {
            let id = InstrId { name: Series::Pad.id(self.loads[&v].first_pad + k), layer: self.layer(copy) };
            let op = bare(self.known, "pad", x, p.attrs).expect("pad is always there");
            x = ValueName { suffix: named(&self.ir.bodies[TOP].values[v].name, Some(&p.suffix)).suffix, ..name.clone() };
            let after = vec![std::mem::replace(&mut at, InstrRef { section: None, binary: self.leaf.clone(), id: id.clone() })];
            all.push(Placed { binary: self.leaf.clone(), instr: Instr { id, op, out: Value { name: x.clone(), ty: Type { owner: owner.clone(), ..p.ty } }, more: vec![], after, bodies: vec![] } });
        }
    }

    /// What the file of an input is called, and the axes that it has if only one entry of it is read. An input that the function gets directly has one file
    /// for all layers, and a weight in a group has one for each, `p_w@1`. `stack`: the axis of the layers, if each reads its own entry.
    fn file(&self, v: ValueId, stack: Option<AxisId>, copy: Which) -> (ValueName, Vec<FileAxis>) {
        let plan = &self.ir.plan;
        let info = &plan.functions[TOP].values[v];
        // layers in layers can read an entry along two axes
        let mut entries = vec![];
        let (name, all) = match &info.whole {
            Some((name, all)) if info.direct => {
                entries.extend(info.entries.iter().map(|(axis, n)| (*axis, Layer::Number(*n))));
                (Name::new(name).expect("a name of the model"), all)
            }
            None if info.direct && stack.is_some() => (local(&self.ir.bodies[TOP].values[v].name).base, &info.axes),
            _ => return (self.loaded(v, copy).0, vec![]),
        };
        entries.extend(stack.map(|axis| (axis, self.layer(copy).expect("each layer reads its entry"))));
        let of = |a: &AxisId| {
            let AxisInfo { name, size, .. } = &plan.axes[*a];
            let Some((_, at)) = entries.iter().find(|e| e.0 == *a) else { return FileAxis::All(name.clone()) };
            FileAxis::One { name: name.clone(), size: size.expect("layers are counted"), at: at.clone() }
        };
        (ValueName { layer: None, ..local(&name) }, all.iter().map(of).collect())
    }

    /// The inputs of which every layer of `f` reads an entry of its own, once each and in the order of the inputs.
    pub(super) fn entries(&self, f: FunctionId) -> Vec<ValueId> {
        let has = |v: &ValueId| self.calls[&f].has_entry(*v);
        self.ir.plan.functions[TOP].values.ids().filter(has).collect()
    }

    /// An input of the function that is placed, as the model reads it.
    pub(super) fn input(&self, v: ValueId, copy: Which) -> Made {
        if let Some((stack, layer)) = self.in_stacks.get(&v) {
            return self.input(*stack, Which::Layer(*layer));
        }
        let (name, at) = self.loaded(v, copy);
        let Loaded { first_pad, pads, .. } = self.loads[&v];
        if pads == 0 {
            return (name, at);
        }
        let suffix = named(&self.ir.bodies[TOP].values[v].name, Some(PADDED)).suffix;
        (ValueName { suffix, ..name }, InstrRef { id: InstrId { name: Series::Pad.id(first_pad + pads - 1), layer: self.layer(copy) }, ..at })
    }

    /// What `load` gives.
    fn loaded(&self, v: ValueId, copy: Which) -> Made {
        let id = InstrId { name: Series::Load.id(self.loads[&v].number), layer: self.layer(copy) };
        let name = match &self.ir.plan.functions[TOP].values[v].own_file {
            // like the entry of a layer in a repeat over all of them
            Some((name, layer)) => ValueName { layer: Some(Layer::Number(*layer)), ..local(&Name::new(name).expect("a name of the model")) },
            None => ValueName { layer: self.layer(copy), ..local(&self.ir.bodies[TOP].values[v].name) },
        };
        (name, InstrRef { section: None, binary: self.leaf.clone(), id })
    }
}

/// How the instructions for an input are counted.
pub(super) struct Loaded {
    /// Of the `load`.
    number: usize,
    /// How many layers have an entry of their own.
    layers: Option<usize>,
    /// The number of the first `pad`, and how many there are.
    first_pad: usize,
    pads: usize,
}

impl Loaded {
    /// Counts the instructions for the inputs that are loaded by themselves, those without a layer and those with one by themselves. The last result is the number of
    /// `pad` instructions of both.
    pub(super) fn all(ir: &Divided) -> (HashMap<ValueId, Loaded>, [usize; 2]) {
        let (mut all, in_stacks) = (HashMap::new(), ir.in_stacks());
        let (mut loaded, mut padded) = ([0, 0], [0, 0]);
        for v in ir.plan.functions[TOP].values.ids() {
            if in_stacks.contains_key(&v) {
                continue;
            }
            let layers = ir.repeats().find(|r| r.has_entry(v)).map(|r| r.layers);
            let k = layers.is_some() as usize;
            loaded[k] += 1;
            let pads = ir.bodies[TOP].values[v].shape.axes.iter().filter(|x| x.padded.is_some()).count();
            all.insert(v, Loaded { number: loaded[k], layers, first_pad: padded[k] + 1, pads });
            padded[k] += pads;
        }
        (all, padded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, looped, value};

    /// A layer that a repeat loads is not counted again, and what comes after it has the next number.
    #[test]
    fn numbers_without_what_a_repeat_loads() {
        let d = looped(&context(1, 2, ""), "dim layer:2\n\nparams P:\n  w : {h}\n\ng(x, w):\n  return x * w\n\nf(x : {t:7, h:4}, p : P over layer, z : {h}):\n  y = repeat g over layer (x ; p.w)\n  return repeat g over layer[1..1] (y ; p.w) * z\n");
        let (all, _) = Loaded::all(&d);
        assert_eq!((all[&value(&d, "x")].number, all[&value(&d, "z")].number, all.len()), (1, 2, 3));
        assert_eq!(d.in_stacks(), HashMap::from([(value(&d, "p_w_l1"), (value(&d, "p_w"), 1))]));
    }

    /// Inputs with and without a layer are counted by themselves, and `pad` instructions apart from `load`.
    #[test]
    fn numbers_of_inputs() {
        let d = looped(&context(1, 6, "  chip: (t:2 · h:3)"), "g(x, w, v):\n  return x * w * v\n\nf(x : {t:7, h:4}, v : {layer:2, h}, c : {k:2}, w : {layer, t}):\n  return repeat g over layer (x ; w, v)\n");
        let (all, padded) = Loaded::all(&d);
        let of = |n: &str| {
            let l = &all[&value(&d, n)];
            ((l.number, l.layers), (l.pads > 0).then_some((l.first_pad, l.pads)))
        };
        assert_eq!(of("x"), ((1, None), Some((1, 2))));
        assert_eq!(of("v"), ((1, Some(2)), Some((1, 1))));
        assert_eq!(of("c"), ((2, None), None));
        assert_eq!(of("w"), ((2, Some(2)), Some((2, 1))));
        assert_eq!(padded, [2, 2]);
    }
}
