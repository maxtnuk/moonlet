//! Instructions that need all cells along one axis.

use super::loops::{cell_of, float, Distance, Versions};
use super::{line, product, Cases, Emit};
use crate::numbers::Num;
use crate::Error;
use moonlet_cpu::loops::{Best, Lines};
use moonlet_split::Step;

impl Emit<'_> {
    pub(crate) fn softmax(&mut self, s: &Step) -> Result<(), Error> {
        self.lines_along(s, Lines::over, |e, depth, [i, n], [a, y]| {
            e.line(depth, &format!("let largest = (0..{n}).fold(f64::NEG_INFINITY, |m, {i}| m.max({a}));"));
            e.line(depth, &format!("let sum = (0..{n}).fold(0.0, |s, {i}| s + ({a} - largest).exp());"));
            e.line(depth, &format!("for {i} in 0..{n} {{"));
            e.line(depth + 1, &format!("{y} = ({a} - largest).exp() / sum;"));
            e.line(depth, "}");
        })
    }

    pub(crate) fn amax(&mut self, s: &Step) -> Result<(), Error> {
        self.lines_along(s, Lines::extreme, |e, depth, [i, n], [a, y]| {
            e.line(depth, &format!("{y} = (0..{n}).fold(f64::NEG_INFINITY, |m, {i}| maximum(m, {a}));"));
        })
    }

    pub(crate) fn topk(&mut self, s: &Step) -> Result<(), Error> {
        let (id, shape) = self.site(s)?;
        let plans: Cases<Versions<Best>> = self.cases(|d| self.versions(|p, s| Ok(Best::of(&p.compute(s, d)?)?))).map_err(|e| line(id, e))?;
        let (_, cuts) = self.reads(s)?;
        let call = self.function(s, "(Tensor, Tensor)", |e| {
            e.bring(cuts)?;
            e.line(1, "let a = in0.data();");
            let (cells, shape) = (e.formulas.num(&product(&shape))?, e.formulas.list(&shape)?);
            e.line(1, &format!("let (mut y, mut at) = (vec![0.0; {cells}], vec![0.0; {cells}]);"));
            let others = e.write_loops(&plans, |p| &p.others.0)?;
            let depth = e.open(1, &others);
            // both axes are the same on all devices: neither is split or padded, or has only an upper bound
            let one = &plans[0].1;
            let from = e.distance(Num(one.iter().map(|p| p.line.step[0]).collect()))?;
            let to = e.distance(Num(one.iter().map(|p| p.places.step[0]).collect()))?;
            let at = |array, k: usize, i: &str, step: &Distance| cell_of(array, others.iter().map(|l| (l.variable.clone(), l.step[k].clone())).chain([(i.to_string(), step.clone())]));
            e.line(depth, &format!("for (n, j) in largest({}, {}, |j| {}).into_iter().enumerate() {{", one[0].line.count, one[0].places.count, at("a", 0, "j", &from)));
            e.line(depth + 1, &format!("{} = {};", at("y", 1, "n", &to), at("a", 0, "j", &from)));
            e.line(depth + 1, &format!("{} = j as f64;", at("at", 1, "n", &to)));
            e.line(depth, "}");
            e.close(1, depth);
            e.line(1, &format!("(Tensor::new(vec!{shape}, y), Tensor::new(vec!{shape}, at))"));
            Ok(())
        })?;
        self.put_both(s, &call);
        Ok(())
    }

    pub(crate) fn rmsnorm(&mut self, s: &Step) -> Result<(), Error> {
        let eps = s.placed.instr.op.decimal("eps")?;
        self.lines_along(s, Lines::over, |e, depth, [i, n], [a, y]| {
            e.line(depth, &format!("let squares = (0..{n}).fold(0.0, |s, {i}| s + {a} * {a});"));
            // the line is not padded, so its end is the same on all devices
            e.line(depth, &format!("let size = (squares / {} + {eps:?}).sqrt();", float(n)));
            e.line(depth, &format!("for {i} in 0..{n} {{"));
            e.line(depth + 1, &format!("{y} = {a} / size;"));
            e.line(depth, "}");
        })
    }

    pub(crate) fn rotate_half(&mut self, s: &Step) -> Result<(), Error> {
        self.computed(s, Lines::halves, false, |e, plans| {
            let (others, line) = e.write_lines(plans)?;
            // an axis with an upper bound is not cut into halves
            let half = e.formulas.num(&Num(plans[0].1.iter().map(|p| p.line.count / 2).collect()))?;
            let depth = e.open(1, &others);
            let at = |array, k: usize, variable: String| cell_of(array, others.iter().map(|l| (l.variable.clone(), l.step[k].clone())).chain([(variable, line.step[k].clone())]));
            let (first, second) = (line.variable.clone(), format!("({} + {half})", line.variable));
            e.line(depth, &format!("for {} in 0..{half} {{", line.variable));
            e.line(depth + 1, &format!("{} = -{};", at("y", 1, first.clone()), at("a", 0, second.clone())));
            e.line(depth + 1, &format!("{} = {};", at("y", 1, second), at("a", 0, first)));
            e.line(depth, "}");
            e.close(1, depth);
            Ok(())
        })
    }
}
