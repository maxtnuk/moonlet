//! `t` of `k = rename(x, tok -> t)` is `tok` of `x`.

use moonlet::code;
use moonlet_logical::flat::{Compute, FlatFunction};
use std::collections::BTreeSet;

struct Source<'a> {
    axis: &'a str,
    /// For a `rename`, the value that it is an axis of, if a line of the model gives it a name.
    renamed: Option<Option<String>>,
}

/// `x`, `p.w`, or `block.k` in a function that is called.
fn called(f: &FlatFunction, placed: &str, value: &str) -> Option<String> {
    if let Some(i) = f.inputs.iter().find(|i| i.value.name == value) {
        return Some(i.path.clone());
    }
    let written = f.steps.iter().flat_map(|s| s.outputs.iter().zip(&s.written)).find(|(v, _)| v.name == value)?.1;
    written.0.last().map(|n| if n.function == placed { n.name.clone() } else { format!("{}.{}", n.function, n.name) })
}

/// The axes that `axis` is made from in one step, each once.
fn sources<'a>(functions: &[&'a FlatFunction], placed: &str, axis: &str) -> Vec<Source<'a>> {
    let mut all: Vec<Source> = vec![];
    for f in functions {
        for s in &f.steps {
            let found: Vec<Source> = match &s.compute {
                Compute::Rename { input, from, to, .. } if to == axis => vec![Source { axis: from, renamed: Some(called(f, placed, input)) }],
                Compute::Unflatten { from, to, .. } | Compute::Cut { from, to, .. } if to.iter().any(|(x, _)| x == axis) => vec![Source { axis: from, renamed: None }],
                Compute::Flatten { from, to, .. } | Compute::Join { from, to, .. } if to == axis => from.iter().map(|x| Source { axis: x, renamed: None }).collect(),
                _ => vec![],
            };
            for x in found {
                if all.iter().all(|k| k.axis != x.axis) {
                    all.push(x);
                }
            }
        }
    }
    all
}

/// Whether other axes are made from it. Then the compiler can refuse to divide it.
pub(super) fn regrouped(functions: &[&FlatFunction], axis: &str) -> bool {
    let (mut next, mut seen) = (vec![axis], BTreeSet::new());
    while let Some(a) = next.pop() {
        if !seen.insert(a) {
            continue;
        }
        for s in functions.iter().flat_map(|f| &f.steps) {
            match &s.compute {
                Compute::Rename { from, to, .. } if from == a => next.push(to),
                Compute::Unflatten { from, .. } | Compute::Cut { from, .. } if from == a => return true,
                Compute::Flatten { from, .. } | Compute::Join { from, .. } if from.iter().any(|x| x == a) => return true,
                _ => {}
            }
        }
    }
    false
}

/// Which axis to divide instead, and why. `None` if that cannot be told, as for an axis of `position`.
pub(super) fn instead(functions: &[&FlatFunction], placed: &str, axis: &str, of_input: impl Fn(&str) -> bool) -> Option<String> {
    let direct = sources(functions, placed, axis);
    // back to the inputs, over other axes that are made on the way
    let (mut found, mut seen) = (vec![], BTreeSet::from([axis]));
    let mut next: Vec<&str> = direct.iter().rev().map(|s| s.axis).collect();
    while let Some(a) = next.pop() {
        if !seen.insert(a) {
            continue;
        }
        if of_input(a) {
            found.push(a);
        } else {
            next.extend(sources(functions, placed, a).iter().rev().map(|s| s.axis));
        }
    }
    if found.is_empty() {
        return None;
    }
    let made = if direct.iter().all(|s| s.renamed.is_some()) {
        let each = direct.iter().map(|s| s.renamed.iter().flatten().next().map_or(code(s.axis), |v| format!("`{}` of `{v}`", s.axis)));
        format!("`{axis}` is {}, renamed", each.collect::<Vec<_>>().join(" or "))
    } else {
        format!("`{axis}` is made from {}", direct.iter().map(|s| code(s.axis)).collect::<Vec<_>>().join(" or "))
    };
    let divide = found.into_iter().map(code).collect::<Vec<_>>().join(" or ");
    let on_the_way = if direct.iter().all(|s| of_input(s.axis)) { String::new() } else { format!(", which comes from {divide}") };
    Some(format!("{made}{on_the_way}, so divide {divide}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::flat;
    use test_case::test_case;

    #[test_case("  k = rename(x, t -> s)\n  return k", "s" => "`s` is `t` of `x`, renamed, so divide `t`"; "of an input")]
    #[test_case("  k = silu(x)\n  return rename(k, t -> s)", "s" => "`s` is `t` of `k`, renamed, so divide `t`"; "of a computed value")]
    #[test_case("  return rename(silu(x), t -> s)", "s" => "`s` is `t`, renamed, so divide `t`"; "of a value without a name")]
    #[test_case("  return rename(p.w, h -> s)", "s" => "`s` is `h` of `p.w`, renamed, so divide `h`"; "of a weight")]
    #[test_case("  return part(rename(x, t -> s))", "s" => "`s` is `t` of `x`, renamed, so divide `t`"; "for a function that is called")]
    #[test_case("  return inner(x)", "s" => "`s` is `t` of `inner.k`, renamed, so divide `t`"; "in a function that is called")]
    #[test_case("  return rename(x, t -> s) *[s] rename(x, j -> s)", "s" => "`s` is `t` of `x` or `j` of `x`, renamed, so divide `t` or `j`"; "two axes")]
    #[test_case("  return rename(x, t -> s) *[h] rename(silu(x), t -> s)", "s" => "`s` is `t` of `x`, renamed, so divide `t`"; "the same axis twice")]
    #[test_case("  return rename(unflatten(x, t -> a:2, b), b -> s)", "s" => "`s` is `b`, renamed, which comes from `t`, so divide `t`"; "over an axis that is made too")]
    #[test_case("  return flatten(rename(x, t -> a), a, h -> s)", "s" => "`s` is made from `a` or `h`, which comes from `t` or `h`, so divide `t` or `h`"; "two ways")]
    #[test_case("  return rename(rename(x, t -> s), s -> u) *[h] rename(rename(silu(x), t -> u), u -> s)", "s" => "`s` is `t` of `x` or `u`, renamed, which comes from `t`, so divide `t`"; "around in a circle")]
    #[test_case("  return rename(position(t), t -> s)", "q" => "nothing"; "no such axis")]
    fn what_to_divide(lines: &str, axis: &str) -> String {
        // a function that nothing calls would need types
        let called = [("part(", "part(b):\n  return silu(b)\n\n"), ("inner(", "inner(b):\n  k = silu(b)\n  return rename(k, t -> s)\n\n")];
        let called: String = called.iter().filter(|(name, _)| lines.contains(name)).map(|(_, text)| *text).collect();
        let model = format!("params P:\n  w : {{h:6}}\n\n{called}f(x : {{t:4, h:6, j:4}}, p : P):\n{lines}\n");
        let flat = flat(&model);
        let f: Vec<&FlatFunction> = flat.functions.iter().filter(|f| f.name == "f").collect();
        instead(&f, "f", axis, |a| f[0].inputs.iter().any(|i| i.value.axes.iter().any(|(x, _)| x == a))).unwrap_or("nothing".to_string())
    }

    #[test_case("  return silu(x)", "t" => false; "only computed with")]
    #[test_case("  return rename(x, t -> s)", "t" => false; "renamed")]
    #[test_case("  return unflatten(x, t -> a:2, b)", "t" => true; "cut into two")]
    #[test_case("  return unflatten(x, t -> a:2, b)", "h" => false; "next to one that is")]
    #[test_case("  return flatten(x, t, h -> s)", "h" => true; "one of two that are joined")]
    #[test_case("  return unflatten(rename(x, t -> s), s -> a:2, b)", "t" => true; "after another name")]
    fn axes_that_others_are_made_from(lines: &str, axis: &str) -> bool {
        let flat = flat(&format!("f(x : {{t:4, h:6}}):\n{lines}\n"));
        regrouped(&flat.functions.iter().collect::<Vec<_>>(), axis)
    }
}
