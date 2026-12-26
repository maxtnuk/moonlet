//! Instructions that compute or copy every cell by itself.

use super::loops::{cell, float, operand, Find, OPERANDS};
use super::Emit;
use crate::numbers::Num;
use crate::Error;
use moonlet_cpu::loops::{Applied, Plan, Selected};
use moonlet_split::Step;

impl Emit<'_> {
    /// In `each`, `{a}`, `{b}`, `{c}` and `{y}` stand for the cells.
    pub(crate) fn cells<const N: usize>(&mut self, s: &Step, plan: Find<Plan<N>>, each: &str) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            let loops = e.write_loops(plans, |p| &p.0)?;
            let depth = e.open(1, &loops);
            let mut text = each.replace("{y}", &cell("y", &loops, N - 1));
            for (k, name) in OPERANDS.iter().enumerate().take(N - 1) {
                text = text.replace(&format!("{{{name}}}"), &cell(name, &loops, k));
            }
            e.line(depth, &text);
            e.close(1, depth);
            Ok(())
        })
    }

    /// For instructions that only copy cells. If all of them stay in their places, the result shares them with the operand.
    pub(crate) fn same(&mut self, s: &Step, plan: Find<Plan<2>>) -> Result<(), Error> {
        let (shape, plans) = (self.shape()?, self.plans(s, plan)?);
        // the cells must stay in their places for every size
        let cells = Num::product(&shape);
        if !plans.values().flat_map(|all| all.iter().zip(&cells.0)).all(|(p, n)| p.keeps_places(*n)) {
            return self.cells(s, plan, "{y} = {a};");
        }
        let (_, cuts) = self.reads(s)?;
        let call = self.function(s, "Tensor", |e| {
            e.bring(cuts)?;
            e.line(1, &format!("in0.reshaped(vec!{})", e.formulas.list(&shape)?));
            Ok(())
        })?;
        self.put(s, &call);
        Ok(())
    }

    /// `select`, and also `cut`: both read from a first cell on.
    pub(crate) fn select(&mut self, s: &Step, plan: Find<Selected>) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            let first = plans.part(|all| Num(all.iter().map(|p| p.first).collect()));
            if first.values().any(|n| n.largest() > 0) {
                e.choose(1, "first", &first.try_map(|n| e.formulas.num(&n))?);
                e.line(1, "let a = &a[first..];");
            }
            let loops = e.write_loops(plans, |p| &p.cells.0)?;
            let depth = e.open(1, &loops);
            e.line(depth, &format!("{} = {};", cell("y", &loops, 1), cell("a", &loops, 0)));
            e.close(1, depth);
            Ok(())
        })
    }

    pub(crate) fn join(&mut self, s: &Step, plan: Find<Vec<Selected>>) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            for k in 0..plans.first()[0].len() {
                let first = plans.part(|all| Num(all.iter().map(|p| p[k].first).collect()));
                e.choose(1, "first", &first.try_map(|n| e.formulas.num(&n))?);
                e.line(1, "let part = &mut y[first..];");
                let loops = e.write_loops(plans, |p| &p[k].cells.0)?;
                let depth = e.open(1, &loops);
                e.line(depth, &format!("{} = {};", cell("part", &loops, 0), cell(&operand(k), &loops, 1)));
                e.close(1, depth);
            }
            Ok(())
        })
    }

    /// For instructions with a number on the line, such as `scale`. `of` writes what is made of the cell and the number on the line.
    pub(crate) fn with_number(&mut self, s: &Step, plan: Find<Plan<2>>, of: fn(&str, &str) -> String) -> Result<(), Error> {
        let by = s.placed.instr.op.decimal("by")?;
        let by = match by {
            f64::INFINITY => "f64::INFINITY".to_string(),
            f64::NEG_INFINITY => "f64::NEG_INFINITY".to_string(),
            by => format!("{by:?}"),
        };
        self.cells(s, plan, &format!("{{y}} = {};", of("{a}", &by)))
    }

    pub(crate) fn rmsnorm_apply(&mut self, s: &Step, plan: Find<Applied>) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            // `count` and `eps` are the same on all devices
            let first = plans.first();
            let (n, eps) = (e.formulas.num(&Num(first.iter().map(|p| p.count).collect()))?, first[0].eps);
            let loops = e.write_loops(plans, |p| &p.cells.0)?;
            let depth = e.open(1, &loops);
            e.line(depth, &format!("{} = {} / ({} / {} + {eps:?}).sqrt();", cell("y", &loops, 2), cell("a", &loops, 0), cell("b", &loops, 1), float(&n)));
            e.close(1, depth);
            Ok(())
        })
    }
}
