//! Functions that are repeated over layers.

use super::{Divider, Reported, Res, Work};
use crate::passes::divided::{Argument, Extent, Step};
use crate::placement::plan::Layers;
use crate::table::Id;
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
            let known = w.known.get(a.as_str()).copied().flatten().ok_or(Reported)?;
            let mut shape = w.body.values[known].shape.clone();
            if shape.axis(layer).is_some() {
                if known.index() >= w.function.inputs.len() {
                    return self.fail(w.site, format!("not supported yet: {}: the layers read entries of {a}, which is computed, in '{s}'", w.function.name), "");
                }
                shape.axes.retain(|x| x.axis != layer);
                w.entries.push(known);
                others.push(Argument::Entry(known));
            } else {
                others.push(Argument::Shared(self.read(w, a)?));
            }
            given.push(shape);
        }
        let done = self.bodies.len();
        let after = loop {
            let after = self.function(id, Some(given.clone())).ok_or(Reported)?;
            match after.common(&given[0]) {
                Some(both) if both == given[0] => break both,
                // less is known of the padding after a layer than before it, so the next one has to do with less
                Some(both) => {
                    given[0] = both;
                    self.bodies.truncate(done);
                }
                None => break after,
            }
        };
        let before = given[0].clone();
        if after != before {
            let (x, y) = (self.plan.shape_type(&before), self.plan.shape_type(&after));
            let message = format!("the layers of {function} have to give what they get, because each reads the result of the one before. They get {x} and give {y}");
            let axes: Vec<Extent> = before.axes.iter().chain(&after.axes).filter(|x| !x.digits.is_empty()).cloned().collect();
            return self.fail_divided(w.site, message, "", &axes);
        }
        let body = &self.bodies.iter().find(|(f, _)| *f == id).expect("it was looked at above").1;
        let uses = body.uses(args.len() + 1);
        if let Some(l) = self.plan.layers.as_ref().filter(|_| body.returned.index() <= args.len()) {
            return self.fail_divided(w.site, format!("not supported yet: the layers of {function} give back one of their inputs, so no layer computes the result"), "", &[l.extent()]);
        }
        let makes = self.add(w, &s.outputs[0].name, after)?;
        w.stacks.insert(&s.outputs[0].name, (makes, layers));
        w.body.steps.push(Step::Repeat { function: id, axis: layer, layers, first, others, uses, makes });
        Ok(())
    }
}

impl Layers {
    /// Their axis, as one of a value.
    pub(crate) fn extent(&self) -> Extent {
        Extent { axis: self.axis, digits: self.digits.clone(), padded: None }
    }
}
