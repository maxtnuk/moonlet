//! The pass `loops`: which layers are written as a loop, if the context asks for loops.

use crate::pass::{Context, Outcome};
use crate::passes::divided::{Argument, Divided, Run, Step, TOP};
use crate::table::{Id, ValueId};
use moonlet_logical::{Pos, Problem};

/// See [`Run`].
pub(crate) fn run(cx: &Context, mut ir: Divided) -> Outcome<Divided> {
    if !cx.loops {
        return Ok((ir, vec![]));
    }
    let mut warnings = vec![];
    let mut number = 0;
    for k in 0..ir.bodies[TOP].steps.len() {
        let Step::Repeat { function, .. } = &ir.bodies[TOP].steps[k] else { continue };
        if let Some(why) = one_by_one(&ir, k) {
            let message = format!("the layers of {} are written one by one and not as a loop: {why}", ir.plan.functions[*function].name);
            warnings.push(Problem { warning: true, ..Problem::error(Pos::NONE, message) });
            continue;
        }
        let found = runs(&ir.groups(&ir.bodies[TOP].steps[k]), &mut number);
        if let Step::Repeat { loops, .. } = &mut ir.bodies[TOP].steps[k] {
            *loops = found;
        }
    }
    Ok((ir, warnings))
}

/// Why the layers of step number `step` cannot be a loop.
fn one_by_one(ir: &Divided, step: usize) -> Option<&'static str> {
    let steps = &ir.bodies[TOP].steps;
    let Step::Repeat { function, .. } = &steps[step] else { return None };
    if ir.bodies[*function].returned.index() < ir.plan.functions[*function].values.ids().count() {
        return Some("a layer gives back what it gets, so there is nothing to repeat");
    }
    let own = entries(&steps[step]);
    if steps.iter().enumerate().any(|(k, s)| k != step && entries(s).iter().any(|v| own.contains(v))) {
        return Some("another repeat reads the same stack of inputs");
    }
    let elsewhere = |v: &ValueId| ir.groups(&steps[step]).iter().enumerate().any(|(l, g)| ir.loaded_by(*v, Some(l)) != *g);
    own.iter().any(elsewhere).then_some("an input that has an entry for every layer is on other devices than the layers")
}

/// The inputs of which every layer reads an entry of its own.
fn entries(s: &Step) -> Vec<ValueId> {
    let Step::Repeat { others, .. } = s else { return vec![] };
    others.iter().filter_map(|a| if let Argument::Entry(v) = a { Some(*v) } else { None }).collect()
}

/// Layers that follow each other in the same group are one loop. `number` counts the loops of the program.
fn runs(groups: &[Option<usize>], number: &mut usize) -> Vec<Run> {
    let mut all: Vec<Run> = vec![];
    for (l, group) in groups.iter().enumerate() {
        match all.last_mut().filter(|r| r.group == *group) {
            Some(r) => r.count += 1,
            None => {
                *number += 1;
                all.push(Run { first: l, count: 1, group: *group, number: *number });
            }
        }
    }
    all
}
