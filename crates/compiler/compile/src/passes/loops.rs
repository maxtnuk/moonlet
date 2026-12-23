//! The pass `loops`, divided IR → divided IR: from the layers of a repeat to the loops that they are written as.
//!
//! # Example
//!
//! The program `stack` (see [`crate::passes`]) has three layers on two nodes. Before:
//!
//! ```text
//! # stack after locate
//!       layers 0 to 1: on node:0
//!       layer 2: on node:1
//!       layer 2 reads the result of layer 1: send from node:0 to node:1
//! ```
//!
//! After:
//!
//! ```text
//! # stack after loops
//!       layers 0 to 1: on node:0
//!       layer 2: on node:1
//!       layer 2 reads the result of layer 1: send from node:0 to node:1
//!       layers 0 to 1: written as loop 1
//!       layer 2: written as loop 2
//! ```
//!
//! If [`Context::loops`] is not set, it changes nothing.
//!
//! # What is decided here
//!
//! - Which layers are one loop: those that follow each other on the same devices.
//! - Whether the layers of a repeat can be loops at all. If not, they are written one by one, and a warning says why.
//!
//! # What is not decided here
//!
//! - Which devices compute a layer: `locate`, which has to run before.
//! - The lines of a loop: `lower`. This pass comes before it because the system IR no longer says which lines are a layer, and because
//!   400 layers would be written only to be put together again.

use crate::divided::{Argument, Divided, Run, Step, TOP};
use crate::pass::{Context, Outcome};
use crate::plan::table::{Id, ValueId};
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
    if ir.bodies[*function].passed_on().index() < ir.plan.functions[*function].values.ids().count() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, located};
    use test_case::test_case;

    #[test_case(&[], &[]; "no layers")]
    #[test_case(&[None], &[(0, 1)]; "one layer")]
    #[test_case(&[Some(0), Some(0), Some(1)], &[(0, 2), (2, 1)]; "two groups")]
    #[test_case(&[Some(0), Some(1), Some(0)], &[(0, 1), (1, 1), (2, 1)]; "a group that comes again is another loop")]
    fn layers_of_one_group(groups: &[Option<usize>], want: &[(usize, usize)]) {
        let mut number = 4;
        let all = runs(groups, &mut number);
        assert_eq!(all.iter().map(|r| (r.first, r.count)).collect::<Vec<_>>(), want);
        assert_eq!(all.iter().map(|r| r.number).collect::<Vec<_>>(), (5..5 + want.len()).collect::<Vec<_>>());
        assert_eq!(number, 4 + want.len());
    }

    const TWICE: &str = "f(x : {t:8}, w : {layer:2, t}):\n  y = repeat g over layer (x ; w)\n  z = repeat g over layer (y ; w)\n  return z\n";
    const ONCE: &str = "f(x : {t:8}, w : {layer:2, t}):\n  return repeat g over layer (x ; w)\n";

    #[test_case("x * w", ONCE, &[None]; "a loop")]
    #[test_case("x", ONCE, &[Some("a layer gives back")]; "nothing is computed")]
    #[test_case("x * w", TWICE, &[Some("another repeat"), Some("another repeat")]; "a stack that two repeats read")]
    #[test_case("x", TWICE, &[Some("a layer gives back"), Some("a layer gives back")]; "the first of two reasons")]
    fn why_not(body: &str, f: &str, want: &[Option<&str>]) {
        let cx = Context { loops: true, ..context(1, 2, "") };
        let ir = located(&cx, &format!("g(x, w):\n  return {body}\n\n{f}"));
        let all: Vec<_> = (0..ir.bodies[TOP].steps.len()).filter(|k| matches!(ir.bodies[TOP].steps[*k], Step::Repeat { .. })).map(|k| one_by_one(&ir, k)).collect();
        assert!(all.len() == want.len() && all.iter().zip(want).all(|(a, w)| a.is_some() == w.is_some() && a.unwrap_or("").starts_with(w.unwrap_or(""))), "{all:?}");
        let (after, warnings) = run(&cx, ir.clone()).unwrap();
        assert_eq!(warnings.len(), want.iter().flatten().count());
        assert_eq!(after == ir, want.iter().all(|w| w.is_some()));
        // nothing changes if nobody asks
        assert_eq!(run(&context(1, 2, ""), ir.clone()).unwrap(), (ir, vec![]));
    }
}
