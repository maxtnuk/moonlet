//! The value that is returned: its name, and how it becomes whole.

use super::{Divider, Res, Work};
use crate::passes::divided::{Shape, Step};
use crate::table::{AxisId, DigitId, Id, ValueId};
use moonlet::Name;
use moonlet_logical::flat::FlatFunction;
use std::collections::HashMap;

impl<'a> Divider<'a> {
    /// Notes what makes the result whole. `repeated`: it is that of a layer, which the next one reads as it is.
    pub(super) fn returned(&mut self, w: &mut Work<'a>, repeated: bool) -> Res<Shape> {
        let f = w.function;
        let [name] = &f.returns[..] else {
            return self.fail(w.site, format!("not supported yet: {} returns {} values. The IR has one result", f.name, f.returns.len()), "");
        };
        let id = self.read(w, name)?;
        w.body.returned = id;
        let shape = w.body.values[id].shape.clone();
        if repeated {
            return Ok(shape);
        }
        let axes: Vec<(AxisId, Vec<DigitId>)> = shape.divided().map(|x| (x.axis, x.digits.clone())).collect();
        let source = self.source(w, id);
        if !axes.is_empty() && source.index() < f.inputs.len() {
            let name = &w.body.values[source].name;
            return self.fail(w.site, format!("not supported yet: {} returns its input {name}, which is divided. The gathered value would need another name", f.name), "");
        }
        w.body.gathered = match self.links.gathering(self.plan, &axes) {
            Ok(all) => all,
            Err(why) => return self.fail(w.site, why.to_string(), ""),
        };
        let mut padded: Vec<AxisId> = shape.axes.iter().filter(|x| x.padded.is_some()).map(|x| x.axis).collect();
        // each is removed by itself, and any order gives the same values
        padded.sort_by(|a, b| self.plan.axes[*a].name.as_str().cmp(self.plan.axes[*b].name.as_str()));
        w.body.trimmed = padded;
        Ok(shape)
    }

    /// The value that this one is: layers can give back what they get.
    fn source(&self, w: &Work<'a>, mut v: ValueId) -> ValueId {
        while let Some((function, first, others)) = w.body.steps.iter().find_map(|s| match s {
            Step::Repeat { function, first, others, makes, .. } if *makes == v => Some((function, first, others)),
            _ => None,
        }) {
            let body = &self.bodies.iter().find(|(f, _)| f == function).expect("a repeat looks at its function first").1;
            v = match body.returned.index() {
                0 => *first,
                k if k <= others.len() => others[k - 1].value(),
                _ => return v,
            };
        }
        v
    }
}

/// The result of the function that is placed has the name of the function, whatever the model calls it, so that it does
/// not depend on the placement. The names of inputs come from outside, so they stay: an input that is returned keeps its
/// own, and next to an input with the name of the function the result is `f_2`. Another value with that name takes the one
/// that the result had.
pub(super) fn result_names(f: &FlatFunction) -> HashMap<&str, Name> {
    let input = |n: &str| f.inputs.iter().any(|i| i.value.name == n);
    let [returned] = &f.returns[..] else { return HashMap::new() };
    if input(returned) {
        return HashMap::new();
    }
    let mut result = f.name.clone();
    let mut k = 1;
    while input(&result) {
        k += 1;
        result = format!("{}_{k}", f.name);
    }
    let other = f.steps.iter().flat_map(|s| &s.outputs).find(|v| v.name == result && v.name != *returned);
    let mut names = HashMap::new();
    names.extend(other.and_then(|v| Some((v.name.as_str(), Name::new(returned)?))));
    names.extend(Name::new(&result).map(|n| (returned.as_str(), n)));
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::flat;
    use test_case::test_case;

    #[test_case("y : {t}", "z = silu(y)\n  return z", &[("z", "f")]; "the result has the name of the function")]
    #[test_case("f : {t}", "z = silu(f)\n  return z", &[("z", "f_2")]; "an input has that name")]
    #[test_case("f : {t}, f_2 : {t}", "z = f + f_2\n  return z", &[("z", "f_3")]; "two inputs have it")]
    #[test_case("y : {t}", "f = silu(y)\n  z = silu(f)\n  return z", &[("f", "z"), ("z", "f")]; "another value has it")]
    #[test_case("y : {t}", "z = silu(y)\n  return y", &[]; "an input is returned")]
    fn names(inputs: &str, body: &str, want: &[(&str, &str)]) {
        let model = flat(&format!("dim t:8\nf({inputs}):\n  {body}\n"));
        let mut all: Vec<(String, String)> = result_names(&model.functions[0]).into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        all.sort();
        assert_eq!(all, want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>());
    }
}
