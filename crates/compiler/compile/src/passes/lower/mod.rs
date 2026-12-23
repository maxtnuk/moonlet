//! The pass `lower`: writes the instructions.
//!
//! Every function is translated by itself and once, into a [`template::Template`]. The layers of a repeated function are
//! copies of its template with their own names, or one loop, which a [`Linker`] makes. Templates and copies are independent jobs; what
//! they give is put together in the order of the text, so the result does not depend on the number of threads.

mod linker;
mod names;
mod padding;
mod template;

use crate::error::LowerError;
use crate::mistake::Mistake;
use crate::pass::{Context, Pass};
use crate::passes::divided::Divided;
use crate::passes::jobs::in_order;
use crate::table::{FunctionId, Table};
use linker::Linker;
use moonlet::error::DefinitionError;
use moonlet::ops::Instructions;
use moonlet::{OpDef, Program, System};
use moonlet_logical::{Pos, Problem};
use std::sync::Arc;
use template::Maker;

/// See [`System`].
pub(crate) struct Lower;

impl Pass for Lower {
    type From = Divided;
    type To = System;

    fn name(&self) -> &str {
        "lower"
    }

    fn run(&self, cx: &Context, ir: Divided) -> Result<(System, Vec<Problem>), Vec<Mistake>> {
        let wrong = |e: LowerError| vec![Problem::error(Pos::NONE, e.to_string()).into()];
        let levels = cx.topology.levels().map_err(|e| wrong(e.into()))?;
        let maker = Maker { cx, ir: &ir, levels: &levels };
        let ids: Vec<FunctionId> = ir.bodies.ids().collect();
        let mut templates = Table::new();
        let mut problems = vec![];
        for t in in_order(cx.threads, ids, |f| maker.template(f)) {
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
        let l = Linker::new(&ir, templates, &levels.leaf, &cx.instructions, cx.loops);
        let instrs = in_order(cx.threads, l.jobs(), |j| l.copy(j)).concat();
        let returns = l.outer(l.templates[TOP].returned).0;
        let mut system = System::new(cx.topology.clone(), Program { splits: ir.plan.splits(), instrs }, returns);
        system.ops = definitions(&system, &cx.instructions).map_err(|e| wrong(e.into()))?;
        Ok((system, l.warnings()))
    }
}

/// The function that is placed.
const TOP: FunctionId = FunctionId::FIRST;

/// Those that a file has to bring, because not every program knows them.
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
        let model = moonlet_logical::flatten(&text.parse().unwrap(), Default::default()).unwrap().0;
        let topology = |level: &str| Topology::parse("g", &format!("level {level} device\nlevel node = {level} × 4  nvswitch bw=900\n")).unwrap();
        for (axis, line) in [("h", 2), ("t", 3)] {
            let cx = Context::new(format!("place f on G:\n  chip: {axis}\n").parse().unwrap(), topology("chip"));
            let (divided, _) = crate::passes::divide::Divide.run(&cx, model.clone()).unwrap();
            let all = Lower.run(&Context { topology: topology("tile"), ..cx }, divided).unwrap_err();
            assert_eq!(all.len(), 1);
            assert!(all[0].within == Within::Model && all[0].problem.message.contains("no link of the topology"), "{all:?}");
            assert_eq!(all[0].problem.pos.place(text).unwrap().line, line);
        }
    }
}
