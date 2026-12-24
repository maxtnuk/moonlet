//! The values that are returned: their names, and how they become whole.

use super::{Divider, Work};
use crate::error::{Reported, Res};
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
    /// has of them.
    pub(super) fn returned(&mut self, w: &mut Work<'a>, repeated: bool) -> Res<Vec<Shape>> {
        let f = w.function;
        if f.returns.is_empty() {
            return self.fail(w.site, format!("not supported yet: {} returns no value", f.name), "");
        }
        let mut sources: Vec<(ValueId, &str)> = vec![];
        let new = if repeated { HashMap::new() } else { new_names(f) };
        for name in &f.returns {
            let id = self.read(w, name)?;
            let source = self.source(w, id);
            if let Some((_, other)) = sources.iter().find(|(s, _)| *s == source && !repeated) {
                let what = if other == name { format!("{name} twice") } else { format!("{other} and {name}, which are one value") };
                return self.fail(w.site, format!("{} returns {what}. A result is found by its name, so it can be there only once", f.name), "return it once");
            }
            sources.push((source, name));
            if !repeated && f.returns.len() > 1 && !is_input(f, name) && own_name(f, name).is_none() {
                return self.fail(w.site, format!("{} returns several values, and result {} has no name in it", f.name, sources.len()), "write a line 'name = …' for it, and return the name: the file with the result is called so");
            }
            let how = if repeated { Gathering::default() } else { self.made_whole(w, name, id, source)? };
            // a step can have needed all of it before
            let there = w.wholes.iter().find(|(from, whole)| *from == id && !how.is_empty() && w.body.values[*whole].shape == how.after(&w.body.values[id].shape));
            let (id, how) = there.map_or((id, how), |(_, whole)| (*whole, Gathering::default()));
            let name = new.get(name.as_str()).map_or_else(|| local(&w.body.values[id].name), |input| ValueName { suffix: vec![Name::new(NEW).expect("letters")], ..local(input) });
            w.body.returned.push(Returned { value: id, how, name });
        }
        if repeated {
            w.body.returned.iter().try_for_each(|r| self.no_pieces(w, r.value, "the next layer reads"))?;
        } else {
            (0..w.body.returned.len()).for_each(|k| w.name_result(w.body.returned[k].value));
        }
        Ok(w.body.returned.iter().map(|r| w.body.values[r.value].shape.clone()).collect())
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
        match self.plan.gathering(self.links, &value.shape, &value.shape.whole(&gone)) {
            Ok(how) => Ok(how),
            Err(why) => self.fail(w.site, why.to_string(), ""),
        }
    }

    /// The value that this one is: layers can give back what they get, and a line of the placement can change a value.
    fn source(&self, w: &Work<'a>, mut v: ValueId) -> ValueId {
        while let Some(from) = w.body.steps.iter().find_map(|s| s.copied(v)) {
            v = from;
        }
        let passed = |v: ValueId| w.body.steps.iter().find_map(|s| if let Step::Repeat(r) = s { Some((r, r.makes.iter().position(|m| *m == v)?)) } else { None });
        while let Some((r, mut k)) = passed(v) {
            let returned = &self.bodies.iter().find(|(f, _)| *f == r.function).expect("a repeat looks at its function first").1.returned;
            // from the last layer back to the first
            let from = (0..r.layers).find_map(|_| match returned[k].value.index() {
                n if n < r.first.len() => {
                    k = n;
                    None
                }
                n => Some(r.others.get(n - r.first.len()).map(|a| a.value())),
            });
            match from {
                Some(Some(other)) => v = other,
                Some(None) => return v,
                None => v = r.first[k],
            }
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
