//! `lookup` and `update`: the rows of a table that numbers name.

use super::loops::{cell, cell_of, Find};
use super::{Cases, Emit};
use crate::numbers::{Num, Span};
use crate::Error;
use moonlet_cpu::loops::{Lookup, Update};
use moonlet_split::Step;

impl Emit<'_> {
    pub(crate) fn lookup(&mut self, s: &Step, plan: Find<Lookup>) -> Result<(), Error> {
        self.computed(s, plan, true, |e, plans| e.by_number(s, plans, None, ["a", "y"], |table, y| format!("{y} = {table};")))
    }

    /// The rows go into the table itself, as in the interpreter, or into a copy if the table has other cells than the result.
    pub(crate) fn update(&mut self, s: &Step, plan: Find<Update>) -> Result<(), Error> {
        let (shape, plans) = (self.shape()?, self.plans(s, plan)?);
        let (inputs, mut cuts) = self.reads(s)?;
        let cells = Num::product(&shape);
        let stays = |all: &Vec<Update>| all.iter().zip(&cells.0).all(|(p, n)| p.kept.keeps_places(*n));
        if inputs[0] == shape && cuts.iter().all(|(k, _)| *k != 0) && plans.values().all(stays) {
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
        self.computed(s, plan, true, |e, plans| {
            let kept = e.write_loops(plans, |p| &p.kept.0)?;
            let depth = e.open(1, &kept);
            e.line(depth, &format!("{} = {};", cell("y", &kept, 1), cell("a", &kept, 0)));
            e.close(1, depth);
            e.rows_written(s, plans)
        })
    }

    fn rows_written(&mut self, s: &Step, plans: &Cases<Vec<Update>>) -> Result<(), Error> {
        let rows = plans.part(|all| all.iter().map(|p| p.written.clone()).collect());
        self.by_number(s, &rows, Some(&plans.first()[0].beside), ["y", "c"], |table, x| format!("{table} = {x};"))
    }

    /// `each` gets the cells of the two `arrays`: that of the table, in the row that a number of `b` names, and that of the other value. With
    /// `beside`, a row can be there only once for every place along these axes of the numbers.
    fn by_number(&mut self, s: &Step, plans: &Cases<Vec<Lookup>>, beside: Option<&[usize]>, arrays: [&str; 2], each: impl Fn(&str, &str) -> String) -> Result<(), Error> {
        let (id, one) = (s.id(), &plans.first()[0]);
        let loops = self.write_loops(plans, |p| &p.cells.0)?;
        let rows = self.formulas.num(&Num(plans.first().iter().map(|p| p.rows).collect()))?;
        self.choose_rows(plans)?;
        let from = self.first_numbers(plans)?;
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
        let first = if plans.values().all(|all| all.iter().all(|p| p.row.cells.start == 0)) { "row" } else { "(row - here.start)" };
        let row = self.distance(Num(plans.first().iter().map(|p| p.row.step[1]).collect()))?;
        let table = cell_of(arrays[0], loops.iter().map(|l| (l.variable.clone(), l.step[1].clone())).chain([(first.to_string(), row)]));
        self.line(inner, &each(&table, &cell(arrays[1], &loops, 2)));
        self.close(depth + 1, inner);
        self.line(depth, "}");
        self.close(1, depth);
        Ok(())
    }
    /// Defines `here`: the rows that the device has and that are no padding.
    fn choose_rows(&mut self, plans: &Cases<Vec<Lookup>>) -> Result<(), Error> {
        let here = plans.part(|all| (Span::new(all.iter().map(|p| p.row.cells.clone())), Num(all.iter().map(|p| p.row.count).collect())));
        let f = &self.formulas;
        let here = here.try_map(|(cells, count)| match (cells.from.fixed(), count.fixed()) {
            (Some(from), Some(n)) => Ok(format!("{:?}", from..from + n)),
            _ => Ok(format!("{0}..{0} + {1}", f.num(&cells.from)?, f.count(&plans.first()[0].row.name, &cells, &count)?)),
        })?;
        self.choose(1, "here", &here);
        Ok(())
    }

    /// Where the numbers that are here begin along each axis of the whole value. A message names the cell in it.
    fn first_numbers(&mut self, plans: &Cases<Vec<Lookup>>) -> Result<Vec<String>, Error> {
        let starts = plans.part(|all| Num::all(&all.iter().map(|p| p.ids.0.iter().map(|l| l.cells.start).collect()).collect::<Vec<_>>()));
        match starts.one() {
            Some(all) => all.iter().map(|n| self.formulas.num(n)).collect(),
            _ => {
                self.choose(1, "from", &starts.try_map(|all| self.formulas.list(&all))?);
                Ok((0..plans.first()[0].ids.0.len()).map(|k| format!("from[{k}]")).collect())
            }
        }
    }
}
