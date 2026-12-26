//! The pass `lower`, divided IR → system IR: from what every device has of each value to the instructions that make it.
//!
//! # Example
//!
//! In the program `mlp` (see [`crate::passes`]) every chip has a part of a sum. Before:
//!
//! ```text
//! # mlp after divide
//!   mlp : {tok:8, hidden:6} f32 ^
//!       matmul h[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn
//!       ffn is summed away but divided, so each device has a part of the sum (+chip): all_reduce over chip
//! ```
//!
//! After:
//!
//! ```text
//! # mlp after lower
//!   chip:m2: matmul h[tok, ffn/chip], down[ffn/chip, hidden] contract=ffn → mlp.p : {tok:8, hidden:6} f32 +chip  after(chip:m1, chip:ld3)
//!   nvswitch:ar1: all_reduce mlp.p group=chip op=sum order=[0 1] → mlp : {tok:8, hidden:6} f32 ^  after(chip:m2)
//! ```
//!
//! The two loops of `stack`, with what is sent between them:
//!
//! ```text
//! # stack after lower
//!   node:lp1: loop l:2 carry x@l=x → block@1 : {tok:8} f32 @node:0  after(node:ld1)
//! …
//!   ib:sd1@1: send block@1 group=node from=0 to=1 → block@1.to1 : {tok:8} f32 @node:1  after(node:lp1)
//!   node:lp2: loop l:2..2 carry x@l=block@1.to1 → stack : {tok:8} f32 @node:1  after(ib:sd1@1)
//! ```
//!
//! # What is decided here
//!
//! The names of instructions and values, which instruction waits for which, and the link of each communication. That is the link of the level, but
//! an `all_gather`, an `all_to_all` or a `send` uses faster ones if they join all its devices ([`faster`]).
//!
//! # What is not decided here
//!
//! - What is added up, gathered, padded and trimmed: `divide`. What is sent: `locate`. What is a loop: `loops`.
//!
//! # How it works
//!
//! Every function becomes one [`template::Template`], and a [`Linker`] copies it for each layer or writes it as a loop. These are independent jobs, put
//! together in the order of the text, so the result does not depend on the number of threads.

mod faster;
mod linker;
mod names;
mod padding;
mod rounds;
mod template;

use crate::divided::{Divided, TOP};
use crate::error::{LowerError, Mistake};
use crate::pass::jobs::in_order;
use crate::pass::memory::{too_much, HELP};
use crate::pass::{Context, Outcome};
use crate::plan::table::{FunctionId, Table};
use linker::Linker;
use moonlet::error::DefinitionError;
use moonlet::ops::Instructions;
use moonlet::{OpDef, Program, System};
use moonlet_logical::{Pos, Problem};
use std::sync::Arc;
use template::Template;

pub(crate) fn run(cx: &Context, ir: Divided) -> Outcome<System> {
    let wrong = |e: LowerError| vec![Problem::error(Pos::NONE, e.to_string()).into()];
    let levels = cx.topology.levels().map_err(|e| wrong(e.into()))?;
    let ids: Vec<FunctionId> = ir.bodies.ids().collect();
    let mut templates = Table::new();
    let mut problems = vec![];
    for t in in_order(cx.threads, ids, |f| Template::of(cx, &ir, &levels, f)) {
        match t {
            Ok(t) => {
                let _: FunctionId = templates.add(t);
            }
            Err(e) => problems.push(*e),
        }
    }
    if !problems.is_empty() {
        return Err(problems);
    }
    let l = Linker::new(&ir, templates, &levels.leaf);
    let instrs = in_order(cx.threads, l.jobs(), |j| l.copy(j)).concat();
    // `divide` has looked at all other instructions, but `pad`, `trim` and those of `rounds` are added here, also in a loop
    let lines: Vec<_> = instrs.iter().flat_map(|p| std::iter::once(p).chain(p.instr.bodies.iter().flat_map(|b| &b.lines))).collect();
    if let Some(why) = ["pad", "trim"].iter().chain(rounds::ADDED).filter(|name| lines.iter().any(|p| p.instr.op.computes(name).is_some())).find_map(|name| cx.elsewhere(name)) {
        return Err(vec![Mistake::from(Problem::error(Pos::NONE, why)).help(HELP)]);
    }
    let returns = l.templates[TOP].returned.iter().map(|s| l.outer(*s).0).collect();
    let mut system = faster::links(System::new(cx.topology.clone(), Program { splits: ir.plan.splits(), instrs }, returns)).map_err(|e| wrong(e.into()))?;
    system.ops = definitions(&system, &cx.instructions).map_err(|e| wrong(e.into()))?;
    // the pass `time` cuts large values into smaller ones, and looks at their sizes itself
    if cx.placement.time().is_none() && let Some(m) = too_much(&system).map_err(|e| wrong(e.into()))? {
        return Err(vec![m]);
    }
    Ok((system, vec![]))
}

/// The definitions of the instructions that are not standard. The text has to have them, because not every program knows them.
fn definitions(s: &System, known: &Instructions) -> Result<Vec<Arc<OpDef>>, DefinitionError> {
    let standard = Instructions::standard();
    let mut all: Vec<Arc<OpDef>> = vec![];
    for p in s.program.every() {
        let def = p.instr.op.def();
        if standard.find(def.name()).is_some() || all.iter().any(|d| d.name() == def.name()) {
            continue;
        }
        if let Some(d) = def.definition() {
            known.declare(&mut all, d.clone())?;
        }
    }
    all.sort_by_key(|d| d.name());
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Within;
    use moonlet::Topology;

    /// The placed program always fits its topology, so this gives it another one.
    #[test]
    fn mistakes_are_in_the_model() {
        let text = "f(x : {t:8, h:8}, w : {h, o:4}):\n  y = x *[h] w\n  return y\n";
        let topology = |level: &str| Topology::parse("g", &format!("level {level} device\nlevel node = {level} × 4  nvswitch bw=900\n")).unwrap();
        for (axis, line) in [("h", 2), ("t", 3)] {
            let cx = Context::new(format!("place f on G:\n  chip: {axis}\n").parse().unwrap(), topology("chip"));
            let divided = crate::passes::testing::divided(&cx, text);
            let all = run(&Context { topology: topology("tile"), ..cx }, divided).unwrap_err();
            assert_eq!(all.len(), 1);
            assert!(all[0].within == Within::Model && all[0].problem.message.contains("no link of the topology"), "{all:?}");
            assert_eq!(all[0].problem.pos.place(text).unwrap().line, line);
        }
    }
}
