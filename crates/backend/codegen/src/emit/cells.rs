//! Instructions that compute or copy every cell by itself.

use super::loops::{cell, float, operand, OPERANDS};
use super::{line, product, Emit};
use crate::numbers::Num;
use crate::Error;
use moonlet_cpu::loops::{Applied, Plan, Selected};
use moonlet_cpu::PlanError;
use moonlet_runtime::Compute;
use moonlet_split::Step;

impl Emit<'_> {
    /// Computes every cell by itself. In `each`, `{a}`, `{b}` and `{y}` stand for the cells.
    pub(crate) fn cells<const N: usize>(&mut self, s: &Step, plan: fn(&Compute) -> Result<Plan<N>, PlanError>, each: &str) -> Result<(), Error> {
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

    /// An instruction that changes no number. If all cells also stay in their places, the result shares them with the operand.
    pub(crate) fn same(&mut self, s: &Step, plan: fn(&Compute) -> Result<Plan<2>, PlanError>) -> Result<(), Error> {
        let (id, shape) = self.site(s)?;
        let plans = self.cases(|d| self.versions(|p, s| Ok(plan(&p.compute(s, d)?)?))).map_err(|e| line(id, e))?;
        // for every size
        let cells = product(&shape);
        if !plans.iter().flat_map(|(_, all)| all.iter().zip(&cells.0)).all(|(p, n)| p.keeps_places(*n)) {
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

    /// Some cells of the operand, as `select` and `cut` take them.
    pub(crate) fn select(&mut self, s: &Step, plan: fn(&Compute) -> Result<Selected, PlanError>) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            let first = e.regroup(plans, |all| Num(all.iter().map(|p| p.first).collect()));
            if first.iter().any(|(_, n)| n.largest() > 0) {
                e.choose(1, "first", &e.texts(first, |f, n| f.num(n))?);
                e.line(1, "let a = &a[first..];");
            }
            let loops = e.write_loops(plans, |p| &p.cells.0)?;
            let depth = e.open(1, &loops);
            e.line(depth, &format!("{} = {};", cell("y", &loops, 1), cell("a", &loops, 0)));
            e.close(1, depth);
            Ok(())
        })
    }

    /// The cells of every operand, one after the other.
    pub(crate) fn join(&mut self, s: &Step) -> Result<(), Error> {
        self.computed(s, Selected::joined, false, |e, plans| {
            for k in 0..plans[0].1[0].len() {
                let first = e.regroup(plans, |all| Num(all.iter().map(|p| p[k].first).collect()));
                e.choose(1, "first", &e.texts(first, |f, n| f.num(n))?);
                e.line(1, "let part = &mut y[first..];");
                let loops = e.write_loops(plans, |p| &p[k].cells.0)?;
                let depth = e.open(1, &loops);
                e.line(depth, &format!("{} = {};", cell("part", &loops, 0), cell(&operand(k), &loops, 1)));
                e.close(1, depth);
            }
            Ok(())
        })
    }

    /// A cell and the number on the line, such as for `scale`. `of` writes what is made of the two.
    pub(crate) fn with_number(&mut self, s: &Step, of: fn(&str, &str) -> String) -> Result<(), Error> {
        let by = s.placed.instr.op.decimal("by")?;
        let by = match by {
            f64::INFINITY => "f64::INFINITY".to_string(),
            f64::NEG_INFINITY => "f64::NEG_INFINITY".to_string(),
            by => format!("{by:?}"),
        };
        self.cells(s, Plan::one, &format!("{{y}} = {};", of("{a}", &by)))
    }

    pub(crate) fn rmsnorm_apply(&mut self, s: &Step) -> Result<(), Error> {
        self.computed(s, Applied::of, false, |e, plans| {
            // the same on all devices
            let first = &plans[0].1;
            let (n, eps) = (e.formulas.num(&Num(first.iter().map(|p| p.count).collect()))?, first[0].eps);
            let loops = e.write_loops(plans, |p| &p.cells.0)?;
            let depth = e.open(1, &loops);
            e.line(depth, &format!("{} = {} / ({} / {} + {eps:?}).sqrt();", cell("y", &loops, 2), cell("a", &loops, 0), cell("b", &loops, 1), float(&n)));
            e.close(1, depth);
            Ok(())
        })
    }
}
