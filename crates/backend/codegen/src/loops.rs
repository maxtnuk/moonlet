//! The source of the instructions that `moonlet-cpu` computes with loops over named axes.
//!
//! The axis `tok` has the variable `i_tok`. The operands are `a`, `b` and `c`, and the result is `y`.

use crate::bounds::{nums, span, Num};
use crate::emit::{line, plain, product, Cases, Emit};
use crate::Error;
use moonlet_cpu::loops::{Applied, Best, Lines, Loop, Lookup, Plan, Selected, Update};
use moonlet_cpu::PlanError;
use moonlet_runtime::Compute;
use moonlet_split::Step;

/// What the operands are called. In the arrays of a plan the result comes after them.
const OPERANDS: [&str; 3] = ["a", "b", "c"];

/// Only `join` has more than three.
fn operand(k: usize) -> String {
    OPERANDS.get(k).map_or_else(|| format!("x{k}"), |name| name.to_string())
}

/// One loop in the source.
struct Written<const N: usize> {
    variable: String,
    /// A number, or the name of a variable if devices have different numbers of cells that are not padding, or if it is a longer formula.
    count: String,
    step: [Distance; N],
}

/// How far apart neighbouring cells are: the number in the source, and one to sort by.
#[derive(Clone)]
struct Distance {
    text: String,
    largest: usize,
}

/// What a plan is in every version of the program.
type Versions<P> = Vec<P>;

/// A number of cells as an `f64` of the source.
fn float(n: &str) -> String {
    if n.parse::<usize>().is_ok() { format!("{n}.0") } else { format!("({n}) as f64") }
}

impl<'a> Emit<'a> {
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

    pub(crate) fn lookup(&mut self, s: &Step) -> Result<(), Error> {
        self.computed(s, Lookup::of, true, |e, plans| e.by_number(s, plans, None, ["a", "y"], |table, y| format!("{y} = {table};")))
    }

    /// The rows are written into the table itself, as in the interpreter, or into a copy if the table has other cells than the result.
    pub(crate) fn update(&mut self, s: &Step) -> Result<(), Error> {
        let (id, shape) = self.site(s)?;
        let plans = self.cases(|d| self.versions(|p, s| Ok(Update::of(&p.compute(s, d)?)?))).map_err(|e| line(id, e))?;
        let (inputs, mut cuts) = self.reads(s)?;
        let cells = product(&shape);
        let stays = |all: &Versions<Update>| all.iter().zip(&cells.0).all(|(p, n)| p.kept.keeps_places(*n));
        if inputs[0] == shape && cuts.iter().all(|(k, _)| *k != 0) && plans.iter().all(|(_, all)| stays(all)) {
            let call = self.function_over(s, Some(0), "Result<Tensor, Error>", |e| {
                e.bring(std::mem::take(&mut cuts))?;
                e.line(1, "let (y, b, c) = (in0.data_mut(), in1.data(), in2.data());");
                e.rows_written(s, &plans)?;
                e.line(1, "Ok(in0)");
                Ok(())
            })?;
            self.put(s, &format!("{call}?"));
            return Ok(());
        }
        self.computed(s, Update::of, true, |e, plans: &Cases<Versions<Update>>| {
            let kept = e.write_loops(plans, |p| &p.kept.0)?;
            let depth = e.open(1, &kept);
            e.line(depth, &format!("{} = {};", cell("y", &kept, 1), cell("a", &kept, 0)));
            e.close(1, depth);
            e.rows_written(s, plans)
        })
    }

    fn rows_written(&mut self, s: &Step, plans: &Cases<Versions<Update>>) -> Result<(), Error> {
        let rows = plans.iter().map(|(d, all)| (d.clone(), all.iter().map(|p| p.written.clone()).collect())).collect();
        self.by_number(s, &rows, Some(&plans[0].1[0].beside), ["y", "c"], |table, x| format!("{table} = {x};"))
    }

    /// Goes through the numbers in `b`, and writes what `each` makes of the cells of the two `arrays`: that of the table, in the row with
    /// this number, and that of the other value. With `beside`, a row can be there only once for every place along these axes of the numbers.
    fn by_number(&mut self, s: &Step, plans: &Cases<Versions<Lookup>>, beside: Option<&[usize]>, arrays: [&str; 2], each: impl Fn(&str, &str) -> String) -> Result<(), Error> {
        let (id, one) = (s.id(), &plans[0].1[0]);
        let loops = self.write_loops(plans, |p| &p.cells.0)?;
        let rows = self.formulas.num(&Num(plans[0].1.iter().map(|p| p.rows).collect()))?;
        // those that are here and no padding
        let here = self.regroup(plans, |all| (span(all.iter().map(|p| p.row.cells.clone())), Num(all.iter().map(|p| p.row.count).collect())));
        let here = self.texts(here, |f, (cells, count)| match (cells[0].fixed(), count.fixed()) {
            (Some(from), Some(n)) => Ok(format!("{:?}", from..from + n)),
            _ => Ok(format!("{0}..{0} + {1}", f.num(&cells[0])?, f.count(&one.row.name, cells, count)?)),
        })?;
        self.choose(1, "here", &here);
        let starts = self.regroup(plans, |all| nums(&all.iter().map(|p| p.ids.0.iter().map(|l| l.cells.start).collect()).collect::<Vec<_>>()));
        // only for the message
        let from: Vec<String> = match &starts[..] {
            [(_, all)] => all.iter().map(|n| self.formulas.num(n)).collect::<Result<_, _>>()?,
            _ => {
                self.choose(1, "from", &self.texts(starts, |f, all| f.list(all))?);
                (0..one.ids.0.len()).map(|k| format!("from[{k}]")).collect()
            }
        };
        let (ids, rest) = loops.split_at(one.ids.0.len());
        let find = match beside {
            None => format!("row({}, {rows}", cell("b", ids, 0)),
            Some(axes) => {
                self.line(1, "let mut once = RowsOnce::default();");
                let beside = axes.iter().map(|k| ids[*k].variable.as_str()).collect::<Vec<_>>().join(", ");
                format!("once.row({}, {rows}, &[{beside}]", cell("b", ids, 0))
            }
        };
        let depth = self.open(1, ids);
        let place = ids.iter().zip(&from).map(|(l, n)| if n == "0" { l.variable.clone() } else { format!("{n} + {}", l.variable) }).collect::<Vec<_>>().join(", ");
        let message = format!("the cell {} of {}", if ids.is_empty() { "[]" } else { "{:?}" }, one.name);
        let message = if ids.is_empty() { format!("{message:?}.to_string()") } else { format!("format!({message:?}, [{place}])") };
        self.line(depth, &format!("let row = {find}, || {message}).map_err(at(\"{id}\"))?;"));
        self.line(depth, "if here.contains(&row) {");
        let inner = self.open(depth + 1, rest);
        let first = if plans.iter().all(|p| p.1.iter().all(|p| p.row.cells.start == 0)) { "row" } else { "(row - here.start)" };
        let row = self.distance(Num(plans[0].1.iter().map(|p| p.row.step[1]).collect()))?;
        let table = cell_of(arrays[0], loops.iter().map(|l| (l.variable.clone(), l.step[1].clone())).chain([(first.to_string(), row)]));
        self.line(inner, &each(&table, &cell(arrays[1], &loops, 2)));
        self.close(depth + 1, inner);
        self.line(depth, "}");
        self.close(1, depth);
        Ok(())
    }

    /// Lets `body` write what happens to every line along an axis. It gets the depth, the variable along the line and its end,
    /// and the cells of `a` and `y`.
    fn lines_along(&mut self, s: &Step, plan: fn(&Compute) -> Result<Lines, PlanError>, body: impl Fn(&mut Self, usize, [&str; 2], [&str; 2])) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            let (others, line) = e.write_lines(plans)?;
            let depth = e.open(1, &others);
            let at = |array, k: usize| cell_of(array, others.iter().chain([&line]).map(|l| (l.variable.clone(), l.step[k].clone())));
            body(e, depth, [&line.variable, &line.count], [&at("a", 0), &at("y", 1)]);
            e.close(1, depth);
            Ok(())
        })
    }

    /// Writes an instruction with one result: the operands, the result with 0 in every cell, and what `body` makes of it. With
    /// `fails`, `body` can end with an error.
    fn computed<P: PartialEq>(&mut self, s: &Step, plan: fn(&Compute) -> Result<P, PlanError>, fails: bool, body: impl FnOnce(&mut Self, &Cases<Versions<P>>) -> Result<(), Error>) -> Result<(), Error> {
        let (id, shape) = self.site(s)?;
        let plans = self.cases(|d| self.versions(|p, s| Ok(plan(&p.compute(s, d)?)?))).map_err(|e| line(id, e))?;
        let (inputs, cuts) = self.reads(s)?;
        let call = self.function(s, if fails { "Result<Tensor, Error>" } else { "Tensor" }, |e| {
            e.bring(cuts)?;
            match inputs.len() {
                1 => e.line(1, "let a = in0.data();"),
                n => {
                    let (names, data): (Vec<_>, Vec<_>) = (0..n).map(|k| (operand(k), format!("in{k}.data()"))).unzip();
                    e.line(1, &format!("let ({}) = ({});", names.join(", "), data.join(", ")));
                }
            }
            e.line(1, &format!("let mut y = vec![0.0; {}];", e.formulas.num(&product(&shape))?));
            body(e, &plans)?;
            let made = format!("Tensor::new(vec!{}, y)", e.formulas.list(&shape)?);
            e.line(1, &if fails { format!("Ok({made})") } else { made });
            Ok(())
        })?;
        self.put(s, &if fails { format!("{call}?") } else { call });
        Ok(())
    }

    /// The loops of all devices. They have the same axes and steps, since the shapes are the same, but they can end at different
    /// cells where there is padding.
    fn write_loops<P, const N: usize>(&mut self, plans: &Cases<Versions<P>>, loops: impl Fn(&P) -> &Vec<Loop<N>>) -> Result<Vec<Written<N>>, Error> {
        let mut all: Vec<Written<N>> = vec![];
        for (k, l) in loops(&plans[0].1[0]).iter().enumerate() {
            let name = format!("i_{}", plain(&l.name));
            let free = |n: &String| all.iter().all(|w| w.variable != *n);
            // only names with other letters than those of ASCII can be the same
            let variable = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}"))).find(free).expect("endless");
            let each = |p: &Versions<P>, of: &dyn Fn(&Loop<N>) -> usize| Num(p.iter().map(|p| of(&loops(p)[k])).collect());
            let counts = self.regroup(plans, |p| (span(p.iter().map(|p| loops(p)[k].cells.clone())), each(p, &|l| l.count)));
            // devices can have different cells but the same number of them
            let counts = self.texts(counts, |f, (cells, count)| f.count(&l.name, cells, count))?;
            let counts = self.regroup(&counts, |n| n.clone());
            let count = match &counts[..] {
                [(_, n)] if !n.contains('.') => n.clone(),
                _ => {
                    let end = variable.replacen("i_", "n_", 1);
                    self.choose(1, &end, &counts);
                    end
                }
            };
            let mut step = vec![];
            for array in 0..N {
                step.push(self.distance(each(&plans[0].1, &|l| l.step[array]))?);
            }
            all.push(Written { variable, count, step: step.try_into().unwrap_or_else(|_| unreachable!("one for every array")) });
        }
        Ok(all)
    }

    fn distance(&self, n: Num) -> Result<Distance, Error> {
        Ok(Distance { text: self.formulas.num(&n)?, largest: n.largest() })
    }

    /// The loops over the other axes, and the one along the line.
    fn write_lines(&mut self, plans: &Cases<Versions<Lines>>) -> Result<(Vec<Written<2>>, Written<2>), Error> {
        let one = |p: &Lines| -> Vec<Loop<2>> { p.others.0.iter().chain([&p.line]).cloned().collect() };
        let joined: Cases<Versions<Vec<Loop<2>>>> = plans.iter().map(|(d, all)| (d.clone(), all.iter().map(one).collect())).collect();
        let mut all = self.write_loops(&joined, |p| p)?;
        let line = all.pop().expect("the line is the last of them");
        Ok((all, line))
    }

    /// Opens loops, and returns the depth inside of them.
    fn open<const N: usize>(&mut self, depth: usize, loops: &[Written<N>]) -> usize {
        loops.iter().enumerate().for_each(|(k, l)| self.line(depth + k, &format!("for {} in 0..{} {{", l.variable, l.count)));
        depth + loops.len()
    }

    fn close(&mut self, from: usize, to: usize) {
        (from..to).rev().for_each(|n| self.line(n, "}"));
    }
}

/// The cell of the array `k` in the loops.
fn cell<const N: usize>(array: &str, loops: &[Written<N>], k: usize) -> String {
    cell_of(array, loops.iter().map(|l| (l.variable.clone(), l.step[k].clone())))
}

/// `a[i_tok * 4 + i_hidden]`, from the places along the axes and the steps. An array does not have the axes with the step 0.
fn cell_of(array: &str, at: impl Iterator<Item = (String, Distance)>) -> String {
    let mut at: Vec<_> = at.filter(|(_, step)| step.largest > 0).collect();
    at.sort_by_key(|(_, step)| std::cmp::Reverse(step.largest));
    let terms: Vec<_> = at.into_iter().map(|(i, step)| if step.text == "1" { i } else { format!("{i} * {}", step.text) }).collect();
    if terms.is_empty() { format!("{array}[0]") } else { format!("{array}[{}]", terms.join(" + ")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_of_cells() {
        let at = |steps: &[usize]| cell_of("a", steps.iter().enumerate().map(|(k, s)| (format!("i{k}"), Distance { text: s.to_string(), largest: *s })));
        assert_eq!(at(&[]), "a[0]");
        assert_eq!(at(&[1, 0, 12, 4]), "a[i2 * 12 + i3 * 4 + i0]");
    }
}
