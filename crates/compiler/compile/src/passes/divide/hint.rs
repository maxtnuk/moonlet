//! What to write for an axis that no input has. `chip: t` is a mistake if `t` is only made on the way, in `k = rename(x, tok -> t)`, and
//! `k → chip: t` divides it from there on. Such a line is told only if the model can be divided with it.

use super::divided;
use crate::pass::Context;
use crate::placement::{LineKind, Target, ValueRef, What};
use moonlet_logical::flat::Flat;
use moonlet_logical::{Help, Ident, Problem};

/// So many values are tried, and each time the whole model is divided.
const TRIED: usize = 4;

pub(super) fn with_lines(cx: &Context, model: &Flat, mut problems: Vec<Problem>) -> Vec<Problem> {
    for (k, line) in cx.placement.lines.iter().enumerate() {
        let LineKind::Divide { levels, what: What::Axis(axis) } = &line.kind else { continue };
        let Some(p) = problems.iter_mut().find(|p| p.pos.byte() == axis.pos.byte()) else { continue };
        for value in made_with(model, cx.placement.function.as_str(), axis).into_iter().take(TRIED) {
            let mut cx = cx.clone();
            let to = Target::Over { levels: levels.clone(), axis: Some(axis.clone()) };
            let instead = LineKind::Change { values: vec![value.clone()], to };
            cx.placement.lines[k].kind = instead.clone();
            // a warning at the line says that it changes nothing
            let made = cx.placement.bind(model, &cx.topology).ok().and_then(|bound| divided(&cx, model.clone(), bound).ok());
            if made.is_some_and(|(_, warnings)| warnings.iter().all(|w| w.pos.byte() != axis.pos.byte())) {
                p.help.push(Help::from(format!("to divide it from `{value}` on, write ")).with(&instead));
                break;
            }
        }
    }
    problems
}

/// In the order in which they are made, those of the function that is placed first. None if an input has the axis: then the mistake is another one.
fn made_with(model: &Flat, placed: &str, axis: &Ident) -> Vec<ValueRef> {
    let has = |v: &moonlet_logical::flat::Value| v.axes.iter().any(|(a, _)| a == axis.as_str());
    let of_placed = |own: bool| model.functions.iter().filter(move |f| (f.name == placed) == own);
    if of_placed(true).flat_map(|f| &f.inputs).any(|i| has(&i.value) || i.whole.as_ref().is_some_and(has)) {
        return vec![];
    }
    let mut all: Vec<ValueRef> = vec![];
    for step in of_placed(true).chain(of_placed(false)).flat_map(|f| &f.steps) {
        for (_, written) in step.outputs.iter().zip(&step.written).filter(|(v, _)| has(v)) {
            // the outermost function comes last, and there the name is what somebody who reads the model sees first
            let Some(name) = written.0.last() else { continue };
            let words = if name.function == placed { vec![&name.name] } else { vec![&name.function, &name.name] };
            let at_axis = |w: &String| Ident::new(w).map(|mut w| {
                w.pos = axis.pos;
                w
            });
            let words: Option<Vec<Ident>> = words.into_iter().map(at_axis).collect();
            all.extend(words.map(ValueRef).filter(|v| !all.contains(v)));
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, flat};
    use test_case::test_case;

    /// The help for `line`, and the same model with the line that it gives is divided.
    #[test_case("  k = rename(x, t -> s)\n  return silu(k)", "chip: s" => "`s` is `t` of `x`, renamed, so divide `t`; to divide it from `k` on, write `k → chip: s`"; "a new name")]
    #[test_case("  k = rename(x, t -> s)\n  return silu(k)", "node,chip: s" => "`s` is `t` of `x`, renamed, so divide `t`; to divide it from `k` on, write `k → node,chip: s`"; "over two levels")]
    #[test_case("  return part(rename(x, t -> s))", "chip: s" => "`s` is `t` of `x`, renamed, so divide `t`; to divide it from `part.k` on, write `part.k → chip: s`"; "in a function that is called")]
    #[test_case("  return silu(rename(x, t -> s))", "chip: s" => "`s` is `t` of `x`, renamed, so divide `t`"; "no value has a name")]
    #[test_case("  k = rename(x, t -> s)\n  return silu(k)", "chip: s\n  chip: t" => "`s` is `t` of `x`, renamed, so divide `t`"; "it is divided like this already")]
    #[test_case("  k = unflatten(x, h -> a:2, b)\n  return silu(k)", "chip: b" => "`b` is made from `h`, so divide `h`; to divide it from `k` on, write `k → chip: b`"; "a part")]
    #[test_case("  k = convert(position(q), to=f32)\n  y = outer(x, k)\n  return silu(y)", "chip: q" => "computed values are divided like the inputs they are made of; to divide it from `k` on, write `k → chip: q`"; "of no input")]
    // pieces of `s` cannot be put together with `t` in front, so neither `k` nor `m` is told, and `n` comes after that
    #[test_case("  k = rename(x, h -> s)\n  m = flatten(k, t, s -> all)\n  return silu(m)", "chip: s" => "`s` is `h` of `x`, renamed, so divide `h`"; "a line that would not work")]
    #[test_case("  k = rename(x, h -> s)\n  m = silu(k) * k\n  n = flatten(k, t, s -> all)\n  return outer(sum(n, over=all), sum(m, over=t))", "chip: s" => "`s` is `h` of `x`, renamed, so divide `h`; to divide it from `m` on, write `m → chip: s`"; "the second value works")]
    fn a_line_that_works(lines: &str, line: &str) -> String {
        let part = if lines.contains("part(") { "part(b):\n  k = silu(b)\n  return silu(k)\n\n" } else { "" };
        let model = flat(&format!(r#"dim q:4

{}f(x : {{t:8, h:4}}):
{lines}
"#, part));
        let help = super::super::run(&context(2, 2, &format!("  {line}")), model.clone()).unwrap_err().remove(0).problem.help.iter().map(|h| h.to_string()).collect::<Vec<_>>().join("; ");
        if let Some((_, line)) = help.split_once("write `") {
            super::super::run(&context(2, 2, &format!("  {}", line.trim_end_matches('`'))), model).unwrap();
        }
        help
    }

    #[test_case("x : {t:8, s:4}", "  return silu(x)" => 0; "an input has it")]
    #[test_case("x : {t:8, h:4}", "  k = rename(x, h -> s)\n  k = silu(k)\n  return k" => 1; "one name")]
    #[test_case("x : {t:8, h:4}", "  k = rename(x, h -> s)\n  m = silu(k)\n  return sum(m, over=s)" => 2; "without those that do not have it")]
    fn values(input: &str, lines: &str) -> usize {
        made_with(&flat(&format!("f({input}):\n{lines}\n")), "f", &Ident::new("s").unwrap()).len()
    }
}
