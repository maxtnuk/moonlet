//! Functions that are repeated over layers.

use super::{Divider, Work};
use crate::divided::{Argument, Repeat, Step};
use crate::error::{Reported, Res};
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, Id};
use moonlet_logical::flat;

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

    /// Looks at the function once for all layers, and adds one step for them.
    pub(super) fn repeat(&mut self, w: &mut Work<'a>, s: &'a flat::Step, function: &str, axis: &str, first: &str, args: &[String]) -> Res<()> {
        let id = self.plan.functions.ids().find(|f| self.plan.functions[*f].name == function).expect("the plan has every repeated function");
        let layer = self.plan.axes.ids().find(|a| self.plan.axes[*a].name.as_str() == axis);
        let Some((layer, layers)) = layer.and_then(|a| Some((a, self.plan.axes[a].size?))) else {
            return self.fail(w.site, format!("{}: the number of layers of {axis} is not known, in '{s}'", w.function.name), "");
        };
        let first = self.read(w, first)?;
        self.no_pieces(w, first, "the layers read")?;
        let mut given = vec![w.body.values[first].shape.clone()];
        let mut others = vec![];
        for a in args {
            let (argument, shape) = self.argument(w, s, layer, a)?;
            others.push(argument);
            given.push(shape);
        }
        let before = given[0].clone();
        let after = self.function(id, Some(given)).ok_or(Reported)?;
        self.gives_what_it_gets(w, function, &before, &after)?;
        let body = &self.bodies.iter().find(|(f, _)| *f == id).expect("it was looked at above").1;
        let uses = body.uses(args.len() + 1);
        if let Some(l) = self.plan.layers.as_ref().filter(|_| body.passed_on().index() <= args.len()) {
            let message = format!("not supported yet: the layers of {function} give back one of their inputs, so no layer computes the result");
            return Err(self.mistake(w.site, message, "", &[l.extent()]));
        }
        let makes = self.add(w, &s.outputs[0].name, after)?;
        w.stacks.insert(&s.outputs[0].name, (makes, layers));
        w.body.steps.push(Step::Repeat(Repeat { function: id, axis: layer, layers, first, others, uses, makes, loops: vec![] }));
        Ok(())
    }

    /// What every layer gets as one of its inputs: the same value, or its own entry if the value has the axis of the layers.
    fn argument(&mut self, w: &mut Work<'a>, s: &'a flat::Step, layer: AxisId, name: &str) -> Res<(Argument, Shape)> {
        let known = w.known.get(name).copied().flatten().ok_or(Reported)?;
        let mut shape = w.body.values[known].shape.clone();
        if shape.axis(layer).is_none() {
            self.no_pieces(w, known, "the layers read")?;
            return Ok((Argument::Shared(self.read(w, name)?), shape));
        }
        if known.index() >= w.function.inputs.len() {
            return self.fail(w.site, format!("not supported yet: {}: the layers read entries of {name}, which is computed, in '{s}'", w.function.name), "");
        }
        shape.axes.retain(|x| x.axis != layer);
        w.entries.push(known);
        Ok((Argument::Entry(known), shape))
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
    use crate::plan::table::{FunctionId, ValueId};

    fn divide(chips: usize, lines: &str, model: &str) -> Divided {
        divided(&context(1, chips, lines), model)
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
