//! The values that are returned: their names, and how they become whole.

use super::gather::gathering;
use super::{Divider, Reported, Res, Work};
use crate::passes::divided::{local, Gathering, Returned, Shape, Step};
use crate::placement::plan::{Kept, Plan};
use crate::table::{AxisId, Id, LevelId, ValueId};
use moonlet::{Name, ValueName};
use moonlet_logical::flat::FlatFunction;
use moonlet_logical::Problem;
use std::collections::HashMap;

/// What a result has after its name if an input is called like it.
pub(crate) const NEW: &str = "new";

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

/// What the results of the function that is placed are to be called, with their names in the flat program. This does not depend on
/// the placement. A single one has the name of the function, whatever the model calls it. If there are several, each has the name
/// that a line of this function gives it. An input that is returned is not here: it keeps its name, which comes from outside.
fn wishes(f: &FlatFunction) -> Vec<(&str, &str)> {
    let made = f.returns.iter().filter(|r| !is_input(f, r));
    made.map(|r| (r.as_str(), if f.returns.len() == 1 { &f.name } else { own_name(f, r).unwrap_or(r) })).collect()
}

fn is_input(f: &FlatFunction, name: &str) -> bool {
    f.inputs.iter().any(|i| i.value.name == name)
}

/// Results that would have the name of an input, and that name: next to the input `kc`, the result is `kc.new`. Until it is whole, it
/// has the name of the flat program.
pub(crate) fn new_names(f: &FlatFunction) -> HashMap<&str, Name> {
    wishes(f).into_iter().filter(|(_, wish)| is_input(f, wish)).filter_map(|(r, wish)| Some((r, Name::new(wish)?))).collect()
}

/// Values that have another name in the IR than in the flat program: the other [`wishes`], and what had such a name. That takes one
/// that a result had.
pub(crate) fn result_names(f: &FlatFunction) -> HashMap<&str, Name> {
    let results: Vec<(&str, &str)> = wishes(f).into_iter().filter(|(_, wish)| !is_input(f, wish)).collect();
    let mut left = results.iter().map(|(r, _)| *r).filter(|r| !results.iter().any(|(_, wish)| wish == r));
    let others = f.steps.iter().flat_map(|s| &s.outputs).map(|v| v.name.as_str()).filter(|v| results.iter().all(|(r, _)| r != v) && results.iter().any(|(_, wish)| wish == v));
    let others: Vec<(&str, &str)> = others.filter_map(|v| Some((v, left.next()?))).collect();
    let all = others.into_iter().chain(results.iter().copied());
    all.filter(|(from, to)| from != to).filter_map(|(from, to)| Some((from, Name::new(to)?))).collect()
}

/// What the function itself calls a value at its end. A name that a later line gives to another value is no longer one.
fn own_names<'a>(f: &'a FlatFunction, value: &str) -> impl Iterator<Item = &'a str> {
    let all = || f.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written)).flat_map(|(v, w)| w.0.iter().map(move |n| (v, n))).filter(|(_, n)| n.function == f.name);
    let last = move |name: &str| all().filter(|(_, n)| n.name == name).max_by_key(|(_, n)| n.pos.byte()).map(|(v, _)| v.name.as_str());
    all().filter(move |(v, _)| v.name == value).map(|(_, n)| n.name.as_str()).filter(move |n| last(n) == Some(value))
}

fn own_name<'a>(f: &'a FlatFunction, value: &str) -> Option<&'a str> {
    own_names(f, value).next()
}

/// The returned value that a line of the placement calls `name`, by its name in the flat program: `k`, or `kc.new` next to an input `kc`.
/// A result without a name has that of the function.
pub(crate) fn called<'a>(f: &'a FlatFunction, name: &str) -> Option<&'a str> {
    let is = |n: &str| if is_input(f, n) { name.strip_suffix(NEW).and_then(|x| x.strip_suffix('.')) == Some(n) } else { n == name };
    f.returns.iter().map(|r| r.as_str()).filter(|r| !is_input(f, r)).find(|r| own_names(f, r).any(is) || own_name(f, r).is_none() && is(r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::flat;
    use test_case::test_case;

    #[test_case("y : {t}", "z = silu(y)\n  return z", &[("z", "f")]; "the result has the name of the function")]
    #[test_case("f : {t}", "z = silu(f)\n  return z", &[]; "an input has that name")]
    #[test_case("y : {t}", "f = silu(y)\n  z = silu(f)\n  return z", &[("f", "z"), ("z", "f")]; "another value has it")]
    #[test_case("y : {t}", "z = silu(y)\n  return y", &[]; "an input is returned")]
    #[test_case("y : {t}", "z = silu(y)\n  f = exp(z)\n  return f, y, z", &[]; "several have the names of the model")]
    #[test_case("y : {t}", "z = silu(y)\n  z = exp(z)\n  return z, y", &[("z", "z_2"), ("z_2", "z")]; "the last of two lines with one name")]
    #[test_case("y : {t}", "y = silu(y)\n  z = exp(y)\n  return z, y", &[]; "a name that an input has")]
    #[test_case("y : {t}", "z = silu(y)\n  return exp(z), z", &[]; "one without a name")]
    #[test_case("y : {t}", "z = silu(y)\n  a = z\n  z = exp(z)\n  return a, z", &[("z", "a"), ("z_2", "z")]; "a name that means something else later")]
    #[test_case("y : {t}", "y = silu(y)\n  y_2 = exp(y)\n  return y, y_2", &[("y_2", "y_2_2"), ("y_2_2", "y_2")]; "a result has the name that another one had")]
    fn names(inputs: &str, body: &str, want: &[(&str, &str)]) {
        assert_eq!(found(inputs, body, result_names), want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>());
    }

    fn found(inputs: &str, body: &str, names: for<'a> fn(&'a FlatFunction) -> HashMap<&'a str, Name>) -> Vec<(String, String)> {
        let model = flat(&format!("dim t:8\nf({inputs}):\n  {body}\n"));
        let mut all: Vec<(String, String)> = names(&model.functions[0]).into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        all.sort();
        all
    }

    #[test_case("z = silu(y)\n  return z", "z" => Some("z".into()); "a single one has the name of its line")]
    #[test_case("z = silu(y)\n  return z", "f" => None; "and not that of the function")]
    #[test_case("return silu(y)", "f" => Some("f".into()); "it has no name but that")]
    #[test_case("z = silu(y)\n  a = z\n  return a", "a" => Some("z".into()); "one of two names")]
    #[test_case("z = silu(y)\n  z = exp(z)\n  return z", "z" => Some("z_2".into()); "the last value with this name")]
    #[test_case("y = silu(y)\n  z = exp(y)\n  return z, y", "y.new" => Some("y_2".into()); "next to an input")]
    #[test_case("y = silu(y)\n  z = exp(y)\n  return z, y", "z.new" => None; "there is no input z")]
    #[test_case("z = silu(y)\n  a = exp(z)\n  return a", "z" => None; "it is not returned")]
    #[test_case("z = silu(y)\n  return z, y", "y" => None; "an input is no result")]
    fn a_line_calls_a_result(body: &str, name: &str) -> Option<String> {
        called(&flat(&format!("dim t:8\nf(y : {{t}}):\n  {body}\n")).functions[0], name).map(String::from)
    }

    #[test_case("f : {t}", "z = silu(f)\n  return z", &[("z", "f")]; "the function is called like an input")]
    #[test_case("y : {t}, k : {t}", "y = silu(y)\n  k = exp(k)\n  z = y * k\n  return z, k, y", &[("k_2", "k"), ("y_2", "y")]; "two of three results")]
    #[test_case("y : {t}, k : {t}", "y = silu(y)\n  z = y * k\n  return z, k", &[]; "a value that is not returned, and an input that is")]
    fn next_to_an_input(inputs: &str, body: &str, want: &[(&str, &str)]) {
        assert_eq!(found(inputs, body, new_names), want.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>());
    }
}
