//! Functions that are repeated over layers.

use super::{Divider, Reported, Res, Work};
use crate::passes::divided::{Argument, Extent, Shape, Step};
use crate::table::{AxisId, FunctionId, Id};
use moonlet_logical::flat;

impl<'a> Divider<'a> {
    /// One entry of the results of layers: only the last one.
    pub(super) fn entry(&mut self, w: &mut Work<'a>, s: &'a flat::Step, input: &str, axis: &str, index: usize) -> Res<()> {
        match w.stacks.get(input) {
            Some((v, layers)) if index + 1 == *layers => {
                let name = s.outputs[0].name.as_str();
                w.known.insert(name, Some(*v));
                // the value has one name in the IR: the one that is read, and that of the result before all others
                let result = w.function.returns.first().and_then(|r| w.renamed.get(r.as_str()));
                if result != Some(&w.body.values[*v].name) {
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
        let mut given = vec![w.body.values[first].shape.clone()];
        let mut others = vec![];
        for a in args {
            let (argument, shape) = self.argument(w, s, layer, a)?;
            others.push(argument);
            given.push(shape);
        }
        let (before, after) = self.any_layer(id, given)?;
        self.gives_what_it_gets(w, function, &before, &after)?;
        let body = &self.bodies.iter().find(|(f, _)| *f == id).expect("it was looked at above").1;
        let uses = body.uses(args.len() + 1);
        if let Some(l) = self.plan.layers.as_ref().filter(|_| body.returned.index() <= args.len()) {
            let message = format!("not supported yet: the layers of {function} give back one of their inputs, so no layer computes the result");
            return Err(self.mistake(w.site, message, "", &[l.extent()]));
        }
        let makes = self.add(w, &s.outputs[0].name, after)?;
        w.stacks.insert(&s.outputs[0].name, (makes, layers));
        w.body.steps.push(Step::Repeat { function: id, axis: layer, layers, first, others, uses, makes, loops: vec![] });
        Ok(())
    }

    /// What every layer gets as one of its inputs: the same value, or its own entry if the value has the axis of the layers.
    fn argument(&mut self, w: &mut Work<'a>, s: &'a flat::Step, layer: AxisId, name: &str) -> Res<(Argument, Shape)> {
        let known = w.known.get(name).copied().flatten().ok_or(Reported)?;
        let mut shape = w.body.values[known].shape.clone();
        if shape.axis(layer).is_none() {
            return Ok((Argument::Shared(self.read(w, name)?), shape));
        }
        if known.index() >= w.function.inputs.len() {
            return self.fail(w.site, format!("not supported yet: {}: the layers read entries of {name}, which is computed, in '{s}'", w.function.name), "");
        }
        shape.axes.retain(|x| x.axis != layer);
        w.entries.push(known);
        Ok((Argument::Entry(known), shape))
    }

    /// Looks at the function with something that is true of what every layer gets, and gives this and what a layer makes of it.
    ///
    /// After a layer, less can be known of the padding than before it. Then the next one has to do with less, so the function is looked
    /// at again.
    fn any_layer(&mut self, id: FunctionId, mut given: Vec<Shape>) -> Res<(Shape, Shape)> {
        let done = self.bodies.len();
        loop {
            let after = self.function(id, Some(given.clone())).ok_or(Reported)?;
            match after.common(&given[0]) {
                Some(both) if both == given[0] => return Ok((given.swap_remove(0), both)),
                Some(both) => {
                    given[0] = both;
                    self.bodies.truncate(done);
                }
                None => return Ok((given.swap_remove(0), after)),
            }
        }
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
    use crate::passes::divided::Divided;
    use crate::table::ValueId;
    use crate::testing::{context, divided};

    fn divide(chips: usize, lines: &str, model: &str) -> Divided {
        divided(&context(1, chips, lines), model)
    }

    /// `t` has padding that is 0 in `x`, but not after a layer. So no layer can rely on it, and the function is looked at again.
    #[test]
    fn what_is_true_before_every_layer() {
        let model = |body: &str| format!("g(x, w):\n  return {body}\n\nf(x : {{t:7}}, w : {{layer:3, t}}):\n  return repeat g over layer (x ; w)\n");
        let zero = |d: &Divided, v: usize| d.bodies[FunctionId::new(1)].values[ValueId::new(v)].shape.axes[0].padded.unwrap().zero;
        let d = divide(4, "  chip: t", &model("silu(x * w)"));
        assert_eq!((d.bodies.ids().count(), zero(&d, 0), zero(&d, 1)), (2, false, true));
        let d = divide(4, "  chip: t", &model("x * w"));
        assert_eq!((d.bodies.ids().count(), zero(&d, 0), zero(&d, 1)), (2, true, true));
    }

    /// An argument with the axis of the layers gives each its own entry.
    #[test]
    fn what_a_layer_gets() {
        let d = divide(2, "  chip: h", "g(x, w, c):\n  return x * w * c\n\nf(x : {h:4}, c : {h}, w : {layer:1, h}):\n  return repeat g over layer (x ; w, c)\n");
        let [Step::Repeat { layers, others, uses, .. }] = &d.bodies[FunctionId::FIRST].steps[..] else { panic!("one repeat") };
        assert_eq!((*layers, &others[..], &uses[..]), (1, &[Argument::Entry(ValueId::new(2)), Argument::Shared(ValueId::new(1))][..], &[0, 1, 2][..]));
        assert_eq!(d.bodies[FunctionId::new(1)].values[ValueId::new(1)].shape.axes.len(), 1);
    }
}
