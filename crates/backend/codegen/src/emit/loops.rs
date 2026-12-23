//! The source of the instructions that `moonlet-cpu` computes with loops over named axes.
//!
//! The axis `tok` has the variable `i_tok`. The operands are `a`, `b` and `c`, and the result is `y`.

use super::{plain, Cases, Emit};
use crate::numbers::{Num, Span};
use crate::Error;
use moonlet_cpu::loops::{Lines, Loop};
use moonlet_cpu::PlanError;
use moonlet_runtime::Compute;
use moonlet_split::Step;

/// What the operands are called. In the arrays of a plan the result comes after them.
pub(super) const OPERANDS: [&str; 3] = ["a", "b", "c"];

/// Only `join` has more than three.
pub(super) fn operand(k: usize) -> String {
    OPERANDS.get(k).map_or_else(|| format!("x{k}"), |name| name.to_string())
}

/// One loop in the source.
pub(super) struct Written<const N: usize> {
    pub variable: String,
    /// A number, or the name of a variable if devices have different numbers of cells that are not padding, or if it is a longer formula.
    pub count: String,
    pub step: [Distance; N],
}

/// How far apart neighbouring cells are: the number in the source, and one to sort by.
#[derive(Clone)]
pub(super) struct Distance {
    pub text: String,
    pub largest: usize,
}

/// What finds the loops of a line on one device.
pub(crate) type Find<P> = fn(&Compute) -> Result<P, PlanError>;

impl<'a> Emit<'a> {
    /// Lets `body` write what happens to every line along an axis. It gets the depth, the variable along the line and its end,
    /// and the cells of `a` and `y`.
    pub(super) fn lines_along(&mut self, s: &Step, plan: Find<Lines>, body: impl Fn(&mut Self, usize, [&str; 2], [&str; 2])) -> Result<(), Error> {
        self.computed(s, plan, false, |e, plans| {
            let (others, line) = e.write_lines(plans)?;
            let depth = e.open(1, &others);
            let at = |array, k: usize| cell_of(array, others.iter().chain([&line]).map(|l| (l.variable.clone(), l.step[k].clone())));
            body(e, depth, [&line.variable, &line.count], [&at("a", 0), &at("y", 1)]);
            e.close(1, depth);
            Ok(())
        })
    }

    /// The loops of a line on every device, in every version.
    pub(super) fn plans<P: PartialEq>(&self, s: &Step, plan: Find<P>) -> Result<Cases<Vec<P>>, Error> {
        self.cases(|d| self.versions(|p, s| Ok(plan(&p.compute(s, d)?)?))).map_err(|e| e.at(s.id()))
    }

    /// Writes an instruction with one result: the operands, the result with 0 in every cell, and what `body` makes of it. With
    /// `fails`, `body` can end with an error.
    pub(super) fn computed<P: PartialEq>(&mut self, s: &Step, plan: Find<P>, fails: bool, body: impl FnOnce(&mut Self, &Cases<Vec<P>>) -> Result<(), Error>) -> Result<(), Error> {
        let (shape, plans) = (self.shape()?, self.plans(s, plan)?);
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
            e.line(1, &format!("let mut y = vec![0.0; {}];", e.formulas.num(&Num::product(&shape))?));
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
    pub(super) fn write_loops<P, const N: usize>(&mut self, plans: &Cases<Vec<P>>, loops: impl Fn(&P) -> &Vec<Loop<N>>) -> Result<Vec<Written<N>>, Error> {
        let mut all: Vec<Written<N>> = vec![];
        for (k, l) in loops(&plans.first()[0]).iter().enumerate() {
            let name = format!("i_{}", plain(&l.name));
            let free = |n: &String| all.iter().all(|w| w.variable != *n);
            // only names with other letters than those of ASCII can be the same
            let variable = std::iter::once(name.clone()).chain((2..).map(|k| format!("{name}_{k}"))).find(free).expect("endless");
            let each = |p: &Vec<P>, of: &dyn Fn(&Loop<N>) -> usize| Num(p.iter().map(|p| of(&loops(p)[k])).collect());
            let counts = plans.part(|p| (Span::new(p.iter().map(|p| loops(p)[k].cells.clone())), each(p, &|l| l.count)));
            // devices can have different cells but the same number of them
            let counts = counts.try_map(|(cells, count)| self.formulas.count(&l.name, &cells, &count))?.part(|n| n.clone());
            let count = match counts.one() {
                Some(n) if !n.contains('.') => n.clone(),
                _ => {
                    let end = variable.replacen("i_", "n_", 1);
                    self.choose(1, &end, &counts);
                    end
                }
            };
            let mut step = vec![];
            for array in 0..N {
                step.push(self.distance(each(plans.first(), &|l| l.step[array]))?);
            }
            all.push(Written { variable, count, step: step.try_into().unwrap_or_else(|_| unreachable!("one for every array")) });
        }
        Ok(all)
    }

    pub(super) fn distance(&self, n: Num) -> Result<Distance, Error> {
        Ok(Distance { text: self.formulas.num(&n)?, largest: n.largest() })
    }

    /// The loops over the other axes, and the one along the line.
    pub(super) fn write_lines(&mut self, plans: &Cases<Vec<Lines>>) -> Result<(Vec<Written<2>>, Written<2>), Error> {
        let one = |p: &Lines| -> Vec<Loop<2>> { p.others.0.iter().chain([&p.line]).cloned().collect() };
        let joined = plans.part(|all| all.iter().map(one).collect::<Vec<_>>());
        let mut all = self.write_loops(&joined, |p| p)?;
        let line = all.pop().expect("the line is the last of them");
        Ok((all, line))
    }

    /// Opens loops, and returns the depth inside of them.
    pub(super) fn open<const N: usize>(&mut self, depth: usize, loops: &[Written<N>]) -> usize {
        loops.iter().enumerate().for_each(|(k, l)| self.line(depth + k, &format!("for {} in 0..{} {{", l.variable, l.count)));
        depth + loops.len()
    }

    pub(super) fn close(&mut self, from: usize, to: usize) {
        (from..to).rev().for_each(|n| self.line(n, "}"));
    }
}

/// The cell of the array `k` in the loops.
pub(super) fn cell<const N: usize>(array: &str, loops: &[Written<N>], k: usize) -> String {
    cell_of(array, loops.iter().map(|l| (l.variable.clone(), l.step[k].clone())))
}

/// `a[i_tok * 4 + i_hidden]`, from the places along the axes and the steps. An array does not have the axes with the step 0.
pub(super) fn cell_of(array: &str, at: impl Iterator<Item = (String, Distance)>) -> String {
    let mut at: Vec<_> = at.filter(|(_, step)| step.largest > 0).collect();
    at.sort_by_key(|(_, step)| std::cmp::Reverse(step.largest));
    let terms: Vec<_> = at.into_iter().map(|(i, step)| if step.text == "1" { i } else { format!("{i} * {}", step.text) }).collect();
    if terms.is_empty() { format!("{array}[0]") } else { format!("{array}[{}]", terms.join(" + ")) }
}

/// A number of cells as an `f64` of the source.
pub(super) fn float(n: &str) -> String {
    if n.parse::<usize>().is_ok() { format!("{n}.0") } else { format!("({n}) as f64") }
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
