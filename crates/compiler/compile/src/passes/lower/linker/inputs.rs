use super::{Linker, Made, Which};
use crate::divided::Divided;
use crate::passes::lower::TOP;
use crate::passes::lower::names::Series;
use crate::plan::shape::local;
use crate::plan::AxisInfo;
use crate::plan::table::{AxisId, FunctionId, ValueId};
use moonlet::{FileAxis, Instr, InstrId, InstrRef, Layer, Name, Op, Placed, Value, ValueName};
use std::collections::HashMap;

impl<'a> Linker<'a> {
    pub(super) fn load(&self) -> Vec<Placed> {
        let mut all = vec![];
        for v in self.ir.plan.functions[TOP].values.ids() {
            if self.calls.iter().any(|(f, c)| !c.loops.is_empty() && self.entries(*f).contains(&v)) {
                continue; // every round loads its own
            }
            if self.in_stacks.contains_key(&v) {
                continue; // the repeat that reads all entries loads it
            }
            for copy in self.loads[&v].layers.map_or(vec![Which::Top], |n| (0..n).map(Which::Layer).collect()) {
                let layer = if let Which::Layer(l) = copy { Some(l) } else { None };
                self.load_one(v, copy, self.ir.loaded_by(v, layer), &mut all);
            }
        }
        all
    }

    pub(super) fn load_one(&self, v: ValueId, copy: Which, group: Option<usize>, all: &mut Vec<Placed>) {
        let mut shape = self.ir.bodies[TOP].values[v].shape.clone();
        let stack = self.ir.stack(v);
        let (source, file) = self.file(v, stack, copy);
        if let Some(axis) = stack {
            shape.axes.retain(|x| x.axis != axis);
        }
        let ty = self.ir.plan.on(self.ir.plan.shape_type(&shape), self.ir.plan.owner(group));
        let (name, at) = self.loaded(v, copy);
        let op = Op::load(source, file).expect("load is always there");
        all.push(Placed { binary: self.leaf.clone(), instr: Instr { id: at.id, op, out: Value { name, ty }, more: vec![], after: vec![], bodies: vec![] } });
    }

    /// The name of the file of an input, and the axes of the file if only one entry of it is read. An input that the function gets directly has one
    /// file for all layers, and a weight in a group has one for each, `p_w@1`. `stack`: the axis of the layers, if each reads its own entry.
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

    /// The inputs of which every layer of `f` reads an entry of its own. Once each, in the order of the inputs.
    pub(super) fn entries(&self, f: FunctionId) -> Vec<ValueId> {
        let has = |v: &ValueId| self.calls[&f].has_entry(*v);
        self.ir.plan.functions[TOP].values.ids().filter(has).collect()
    }

    pub(super) fn input(&self, v: ValueId, copy: Which) -> Made {
        if let Some((stack, layer)) = self.in_stacks.get(&v) {
            return self.input(*stack, Which::Layer(*layer));
        }
        self.loaded(v, copy)
    }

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

pub(super) struct Loaded {
    /// The number in the name of the `load`.
    number: usize,
    /// How many layers have an entry of their own. `None` if the input is not read by layers.
    layers: Option<usize>,
}

impl Loaded {
    /// Inputs without a layer and with one are counted by themselves.
    pub(super) fn all(ir: &Divided) -> HashMap<ValueId, Loaded> {
        let (mut all, in_stacks) = (HashMap::new(), ir.in_stacks());
        let mut loaded = [0, 0];
        for v in ir.plan.functions[TOP].values.ids() {
            if in_stacks.contains_key(&v) {
                continue;
            }
            let layers = ir.repeats().find(|r| r.has_entry(v)).map(|r| r.layers);
            let k = layers.is_some() as usize;
            loaded[k] += 1;
            all.insert(v, Loaded { number: loaded[k], layers });
        }
        all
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
        let all = Loaded::all(&d);
        assert_eq!((all[&value(&d, "x")].number, all[&value(&d, "z")].number, all.len()), (1, 2, 3));
        assert_eq!(d.in_stacks(), HashMap::from([(value(&d, "p_w_l1"), (value(&d, "p_w"), 1))]));
    }

    /// Inputs with and without a layer are counted by themselves, and padding needs no line.
    #[test]
    fn numbers_of_inputs() {
        let d = looped(&context(1, 6, "  chip: (t:2 · h:3)"), "g(x, w, v):\n  return x * w * v\n\nf(x : {t:7, h:4}, v : {layer:2, h}, c : {k:2}, w : {layer, t}):\n  return repeat g over layer (x ; w, v)\n");
        let all = Loaded::all(&d);
        let of = |n: &str| {
            let l = &all[&value(&d, n)];
            (l.number, l.layers)
        };
        assert_eq!(of("x"), (1, None));
        assert_eq!(of("v"), (1, Some(2)));
        assert_eq!(of("c"), (2, None));
        assert_eq!(of("w"), (2, Some(2)));
    }
}
