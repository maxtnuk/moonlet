//! Functions that are repeated over layers.

use super::{Divider, Work};
use crate::divided::{Argument, Gathering, Repeat, Step};
use crate::error::{Reported, Res};
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, FunctionId, Id, ValueId};
use moonlet_logical::flat::{self, Compute};

impl<'a> Divider<'a> {
    /// One entry of the results of layers: only the last one.
    pub(super) fn entry(&mut self, w: &mut Work<'a>, s: &'a flat::Step, input: &str, axis: &str, index: usize) -> Res<()> {
        match w.stacks.get(input) {
            Some((v, layers)) if index + 1 == *layers => {
                let name = s.outputs[0].name.as_str();
                // the value has one name in the IR: the one that is read, and that of a result before all others
                let result = w.function.returns.iter().any(|r| w.known.get(r.as_str()) == Some(&Some(*v)));
                w.known.insert(name, Some(*v));
                if !result {
                    w.body.values[*v].name = w.name(name).ok_or(Reported)?;
                }
                Ok(())
            }
            None if w.known.get(input) == Some(&None) => Err(Reported),
            _ => self.fail(w.site, format!("not supported yet: {}: one entry of {axis}, in '{s}'", w.function.name), "the last layer of a repeat is possible"),
        }
    }

    /// Looks at the function once for all layers, and adds one step for them. `calls`: the function, and the axis of the layers.
    pub(super) fn repeat(&mut self, w: &mut Work<'a>, s: &'a flat::Step, calls: (&str, &str), first: &[String], args: &[String]) -> Res<()> {
        let (function, axis) = calls;
        let always = matches!(s.compute, Compute::Loop { .. });
        let id = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function).expect("the plan has every repeated function");
        let layer = self.plan.axes.ids().find(|a| self.plan.axes[*a].name.as_str() == axis);
        let Some((layer, layers)) = layer.and_then(|a| Some((a, self.plan.axes[a].size?))) else {
            return self.fail(w.site, format!("{}: the number of layers of {axis} is not known, in '{s}'", w.function.name), "");
        };
        if let Some(l) = self.plan.layers.as_ref().filter(|_| always && self.plan.divides_layers(layer)) {
            let message = format!("not supported yet: a loop over {axis}, which is divided, so other devices compute other layers");
            return Err(self.mistake(w.site, message, "", &[l.extent()]));
        }
        let first: Vec<ValueId> = first.iter().map(|n| self.read(w, n)).collect::<Res<_>>()?;
        first.iter().try_for_each(|v| self.no_pieces(w, *v, "the layers read"))?;
        let mut given: Vec<Shape> = first.iter().map(|v| w.body.values[*v].shape.clone()).collect();
        let before = given.clone();
        let mut others = vec![];
        for a in args {
            let (argument, shape) = self.argument(w, s, layer, a, always)?;
            others.push(argument);
            given.push(shape);
        }
        let inputs = given.len();
        let mut after = self.function(id, Some(given.clone())).ok_or(Reported)?;
        while let Some((k, v, how, asked)) = self.gathers_before(w, id, layer, first.len(), &others) {
            given[first.len() + k] = how.after(&w.body.values[v].shape);
            others[k] = Argument::Shared(w.gathered(v, given[first.len() + k].clone(), how, asked));
            self.bodies.retain(|(f, _)| *f != id);
            after = self.function(id, Some(given.clone())).ok_or(Reported)?;
        }
        before.iter().zip(&after).try_for_each(|(x, y)| self.gives_what_it_gets(w, function, x, y))?;
        let body = &self.bodies.iter().find(|(f, _)| *f == id).expect("it was looked at above").1;
        let uses = body.uses(inputs);
        if let Some(l) = self.plan.layers.as_ref().filter(|_| body.returned.iter().any(|r| r.value.index() < inputs)) {
            let message = format!("not supported yet: the layers of {function} give back one of their inputs, so no layer computes the result");
            return Err(self.mistake(w.site, message, "", &[l.extent()]));
        }
        let (mut makes, mut joined) = (vec![], vec![]);
        for (k, (o, shape)) in s.outputs.iter().zip(after).enumerate() {
            if k < first.len() {
                makes.push(self.add(w, &o.name, shape)?);
            } else if w.reads(&o.name) {
                joined.push((k, self.add(w, &o.name, shape.along(layer))?));
            }
        }
        if !always {
            w.stacks.insert(&s.outputs[0].name, (makes[0], layers));
        }
        w.body.steps.push(Step::Repeat(Repeat { function: id, axis: layer, layers, first, others, uses, makes, joined, always, loops: vec![] }));
        Ok(())
    }

    /// What the layers of `f` gather of a value that all of them read, if other devices compute other layers: which of `others` it is, and the value. All
    /// devices have it, so they gather it together, once and before the layers. A layer alone could not: `all_gather` gives its result to all that have
    /// what it reads.
    fn gathers_before(&self, w: &Work<'a>, f: FunctionId, layer: AxisId, first: usize, others: &[Argument]) -> Option<(usize, ValueId, Gathering, Option<usize>)> {
        let body = &self.bodies.iter().find(|(g, _)| *g == f && self.plan.divides_layers(layer))?.1;
        body.steps.iter().find_map(|s| {
            let Step::Gather { from, how, asked, .. } = s else { return None };
            let k = from.index().checked_sub(first)?;
            let Argument::Shared(v) = *others.get(k)? else { return None };
            (!w.comes_from_layers(self.plan, v)).then(|| (k, v, how.clone(), *asked))
        })
    }

    /// What every layer gets as one of its inputs: the same value, or its own entry if the value has the axis of the layers. A loop can look
    /// that up (`lookup`).
    fn argument(&mut self, w: &mut Work<'a>, s: &'a flat::Step, layer: AxisId, name: &str, lookup: bool) -> Res<(Argument, Shape)> {
        let known = w.known.get(name).copied().flatten().ok_or(Reported)?;
        let mut shape = w.body.values[known].shape.clone();
        let Some(own) = shape.axis(layer).cloned() else {
            self.no_pieces(w, known, "the layers read")?;
            return Ok((Argument::Shared(self.read(w, name)?), shape));
        };
        shape.axes.retain(|x| x.axis != layer);
        if known.index() < w.function.inputs.len() {
            w.entries.push(known);
            return Ok((Argument::Entry(known), shape));
        }
        if !lookup {
            return self.fail(w.site, format!("not supported yet: {}: the layers read entries of {name}, which is computed, in '{s}'", w.function.name), "");
        }
        if !own.digits.is_empty() {
            let message = format!("not supported yet: {}: the layers look up entries of {name}, but every device has only a piece of {}", w.function.name, self.plan.axes[layer].name);
            return Err(self.mistake(w.site, message, "", &[own]));
        }
        self.no_pieces(w, known, "the layers read")?;
        Ok((Argument::Lookup(self.read(w, name)?), shape))
    }

    fn gives_what_it_gets(&mut self, w: &Work<'a>, function: &str, before: &Shape, after: &Shape) -> Res<()> {
        if after == before {
            return Ok(());
        }
        let (x, y) = (self.plan.shape_type(before), self.plan.shape_type(after));
        let message = format!("the layers of {function} have to give what they get, because each reads the result of the one before. They get {x} and give {y}");
        let axes: Vec<Extent> = before.divided().chain(after.divided()).cloned().collect();
        Err(self.mistake(w.site, message, "", &axes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::divided::Divided;
    use crate::passes::testing::{context, divided};

    fn divide(chips: usize, lines: &str, model: &str) -> Divided {
        divided(&context(1, chips, lines), model)
    }

    /// What all layers need whole is gathered before them only if they are on different devices.
    #[test]
    fn who_gathers() {
        let model = "g(x, w, c):\n  return x * w * softmax(c, over=h)\n\nf(x : {h:4}, c : {h}, w : {layer:2, h}):\n  return repeat g over layer (x ; w, c)\n";
        let gathers = |nodes: usize, lines: &str| divided(&context(nodes, 2, lines), model).bodies.iter().map(|b| b.steps.iter().filter(|s| matches!(s, Step::Gather { .. })).count()).collect::<Vec<_>>();
        assert_eq!((gathers(1, "  chip: h"), gathers(2, "  chip: h\n  node: layer")), (vec![0, 1], vec![1, 0]));
    }

    /// An argument with the axis of the layers gives each its own entry.
    #[test]
    fn what_a_layer_gets() {
        let d = divide(2, "  chip: h", "g(x, w, c):\n  return x * w * c\n\nf(x : {h:4}, c : {h}, w : {layer:1, h}):\n  return repeat g over layer (x ; w, c)\n");
        let [Step::Repeat(Repeat { layers, others, uses, .. })] = &d.bodies[FunctionId::FIRST].steps[..] else { panic!("one repeat") };
        assert_eq!((*layers, &others[..], &uses[..]), (1, &[Argument::Entry(ValueId::new(2)), Argument::Shared(ValueId::new(1))][..], &[0, 1, 2][..]));
        assert_eq!(d.bodies[FunctionId::new(1)].values[ValueId::new(1)].shape.axes.len(), 1);
    }
}
