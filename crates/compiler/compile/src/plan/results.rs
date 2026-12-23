//! What the returned values are called, in the IR and in a placement.

use moonlet::Name;
use moonlet_logical::flat::FlatFunction;
use std::collections::HashMap;

/// What a result has after its name if an input is called like it.
pub(crate) const NEW: &str = "new";

/// What the results of the function that is placed are to be called, with their names in the flat program. This does not depend on
/// the placement. A single one has the name of the function, whatever the model calls it. If there are several, each has the name
/// that a line of this function gives it. An input that is returned is not here: it keeps its name, which comes from outside.
fn wishes(f: &FlatFunction) -> Vec<(&str, &str)> {
    let made = f.returns.iter().filter(|r| !is_input(f, r));
    made.map(|r| (r.as_str(), if f.returns.len() == 1 { &f.name } else { own_name(f, r).unwrap_or(r) })).collect()
}

pub(crate) fn is_input(f: &FlatFunction, name: &str) -> bool {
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

pub(crate) fn own_name<'a>(f: &'a FlatFunction, value: &str) -> Option<&'a str> {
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
    use crate::passes::testing::flat;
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
