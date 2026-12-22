//! The pass `lower`: writes the instructions.
//!
//! Every function is translated by itself and once, into a [`template::Template`]. The layers of a repeated function are
//! copies of its template with their own names, which a [`Linker`] makes. Templates and copies are independent jobs; what
//! they give is put together in the order of the text, so the result does not depend on the number of threads.

mod linker;
mod template;

use crate::pass::{Context, Pass};
use crate::passes::divided::*;
use crate::passes::jobs::in_order;
use crate::table::*;
use linker::Linker;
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

    fn run(&self, cx: &Context, ir: Divided) -> Result<(System, Vec<Problem>), Vec<Problem>> {
        let wrong = |e: String| vec![Problem::error(Pos::NONE, e)];
        let levels = cx.topology.levels().map_err(wrong)?;
        let maker = Maker { cx, ir: &ir, levels: &levels };
        let ids: Vec<FunctionId> = ir.bodies.ids().collect();
        let mut templates = Table::new();
        let mut problems = vec![];
        for t in in_order(cx.threads, ids, |f| maker.template(f)) {
            match t {
                Ok(t) => {
                    let _: FunctionId = templates.add(t);
                }
                Err(e) => problems.push(Problem::error(Pos::NONE, e)),
            }
        }
        if !problems.is_empty() {
            return Err(problems);
        }
        let l = Linker::new(&ir, templates, &levels.leaf, &cx.instructions);
        let instrs = in_order(cx.threads, l.jobs(), |j| l.copy(j)).concat();
        let returns = l.outer(l.templates[TOP].returned).0;
        let mut system = System::new(cx.topology.clone(), Program { splits: ir.plan.splits(), instrs }, returns);
        system.ops = definitions(&system, &cx.instructions).map_err(wrong)?;
        Ok((system, vec![]))
    }
}

/// The function that is placed.
const TOP: FunctionId = FunctionId::FIRST;

/// Those that a file has to bring, because not every program knows them.
fn definitions(s: &System, known: &Instructions) -> Result<Vec<Arc<OpDef>>, String> {
    let standard = Instructions::standard();
    let mut all: Vec<Arc<OpDef>> = vec![];
    for p in &s.program.instrs {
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
