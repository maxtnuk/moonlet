//! The values that are returned: their names, and how they become whole.

use super::gather::gathering;
use super::{Divider, Reported, Res, Work};
use crate::divided::{Gathering, Returned, Step};
use crate::plan::results::{is_input, new_names, own_name, NEW};
use crate::plan::shape::{local, Shape};
use crate::plan::table::{AxisId, Id, LevelId, ValueId};
use crate::plan::{Kept, Plan};
use moonlet::{Name, ValueName};
use moonlet_logical::Problem;
use std::collections::HashMap;

impl<'a> Divider<'a> {
    /// Notes what makes each result whole. `repeated`: it is that of a layer, which the next one reads as it is. Gives what a device
    /// has of the first one.
    pub(super) fn returned(&mut self, w: &mut Work<'a>, repeated: bool) -> Res<Shape> {
        let f = w.function;
        if f.returns.is_empty() || repeated && f.returns.len() > 1 {
            return self.fail(w.site, format!("not supported yet: {} returns {} values", f.name, f.returns.len()), "a function that is repeated can return one, and that which is placed any number but none");
        }
        let mut sources: Vec<(ValueId, &str)> = vec![];
        let new = if repeated { HashMap::new() } else { new_names(f) };
        for name in &f.returns {
            let id = self.read(w, name)?;
            let source = self.source(w, id);
            if let Some((_, other)) = sources.iter().find(|(s, _)| *s == source) {
                let what = if other == name { format!("{name} twice") } else { format!("{other} and {name}, which are one value") };
                return self.fail(w.site, format!("{} returns {what}. A result is found by its name, so it can be there only once", f.name), "return it once");
            }
            sources.push((source, name));
            if f.returns.len() > 1 && !is_input(f, name) && own_name(f, name).is_none() {
                return self.fail(w.site, format!("{} returns several values, and result {} has no name in it", f.name, sources.len()), "write a line 'name = …' for it, and return the name: the file with the result is called so");
            }
            let how = if repeated { Gathering::default() } else { self.made_whole(w, name, id, source)? };
            // a step can have needed all of it before
            let there = w.wholes.iter().find(|(from, whole)| *from == id && !how.is_empty() && w.body.values[*whole].shape == how.after(&w.body.values[id].shape));
            let (id, how) = there.map_or((id, how), |(_, whole)| (*whole, Gathering::default()));
            let name = new.get(name.as_str()).map_or_else(|| local(&w.body.values[id].name), |input| ValueName { suffix: vec![Name::new(NEW).expect("letters")], ..local(input) });
            w.body.returned.push(Returned { value: id, how, name });
        }
        let first = w.body.returned[0].value;
        if repeated {
            self.no_pieces(w, first, "the next layer reads")?;
        } else {
            (0..w.body.returned.len()).for_each(|k| w.name_result(w.body.returned[k].value));
        }
        Ok(w.body.values[first].shape.clone())
    }

    /// How a returned value becomes whole, but for the axes that a line of the placement keeps divided. It is `source`, perhaps changed
    /// by a line.
    fn made_whole(&mut self, w: &Work<'a>, name: &str, id: ValueId, source: ValueId) -> Res<Gathering> {
        let (f, value) = (w.function, &w.body.values[id]);
        if (value.shape.divided().next().is_some() || value.suffix.is_some()) && source.index() < f.inputs.len() {
            let name = &w.body.values[source].name;
            return self.fail(w.site, format!("not supported yet: {} returns its input {name}, which is divided. The gathered value would need another name", f.name), "");
        }
        let kept: Vec<&Kept> = self.plan.kept.iter().filter(|k| k.value == name).collect();
        for k in &kept {
            if let Err(why) = self.plan.keeps(&value.shape, k) {
                self.problems.push(why.into());
                return Err(Reported);
            }
        }
        let gone: Vec<AxisId> = value.shape.axes.iter().map(|x| x.axis).filter(|a| kept.iter().all(|k| k.axis != *a)).collect();
        match gathering(self.plan, self.links, &value.shape, &value.shape.whole(&gone)) {
            Ok(how) => Ok(how),
            Err(why) => self.fail(w.site, why.to_string(), ""),
        }
    }

    /// The value that this one is: layers can give back what they get, and a line of the placement can change a value.
    fn source(&self, w: &Work<'a>, mut v: ValueId) -> ValueId {
        while let Some(from) = w.body.steps.iter().find_map(|s| s.copied(v)) {
            v = from;
        }
        while let Some((function, first, others)) = w.body.steps.iter().find_map(|s| match s {
            Step::Repeat { function, first, others, makes, .. } if *makes == v => Some((function, first, others)),
            _ => None,
        }) {
            let body = &self.bodies.iter().find(|(f, _)| f == function).expect("a repeat looks at its function first").1;
            v = match body.passed_on().index() {
                0 => *first,
                k if k <= others.len() => others[k - 1].value(),
                _ => return v,
            };
        }
        v
    }
}

impl Plan {
    /// Whether the axis is divided over the levels that the line names, and over no other.
    fn keeps(&self, shape: &Shape, k: &Kept) -> Result<(), Problem> {
        let mut levels: Vec<LevelId> = shape.axis(k.axis).iter().flat_map(|x| &x.digits).map(|d| self.digits[*d].level).collect();
        levels.sort();
        levels.dedup();
        if levels == k.levels {
            return Ok(());
        }
        let axis = &self.axes[k.axis].name;
        let list = |all: &[LevelId]| all.iter().map(|l| self.levels[*l].name.as_str()).collect::<Vec<_>>().join(",");
        let (problem, help) = if levels.is_empty() {
            (format!("{axis} of {} is not divided, so there is nothing to keep", k.of), format!("divide {axis} in the inputs that {} is made from, or leave this out", k.of))
        } else {
            (format!("{axis} of {} is divided over {}, and not over {}", k.of, list(&levels), list(&k.levels)), format!("write {}: {}.{axis}", list(&levels), k.of))
        };
        Err(Problem::error(k.pos, problem).help(help))
    }
}
