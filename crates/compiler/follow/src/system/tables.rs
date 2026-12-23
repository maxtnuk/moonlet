//! The values of a system that need no input, such as `position axis=tok` and a causal mask, with all their cells.

use moonlet_same::{Expr, Id};
use std::collections::HashMap;
use crate::cells::{Cell, Cells, cell, indices, rounding};
use crate::cells::number::is_whole;
use crate::piece::Piece;
use crate::piece::digit::Digit;
use crate::system::{Program, full};

/// A value of the system with its axes.
pub(crate) struct Table {
    pub(crate) axes: Vec<(String, usize)>,
    pub(crate) cells: Cells,
}

/// What a system computes without inputs.
pub(crate) struct Tables {
    values: HashMap<Id, Table>,
    /// For each `causal_inf` that sees numbers from here, which cells it hides.
    masks: HashMap<Id, Table>,
    /// Whether every mask is here and hides something. One that hides nothing is right to leave out.
    pub(crate) complete: bool,
}

impl Tables {
    pub(crate) fn none() -> Tables {
        Tables { values: HashMap::new(), masks: HashMap::new(), complete: true }
    }

    pub(crate) fn of(program: &Program) -> Tables {
        let mut all = Tables::none();
        for (id, e) in program.whole.all().iter().enumerate() {
            if e.op == "causal_inf" {
                let hidden = all.hidden(e);
                all.complete &= hidden.as_ref().is_some_and(|t| t.cells.cells.iter().any(|c| c.0 != 0.0));
                hidden.and_then(|t| all.masks.insert(id, t));
            } else if e.op != "input" && e.reads.iter().all(|r| all.values.contains_key(r)) {
                let axes: Vec<(String, usize)> = program.axes(id).into_iter().map(|(a, n)| (a.to_string(), n)).collect();
                let table = all.value(program, id, e, &axes).filter(|c| c.is_known(is_whole(&e.elem)));
                table.and_then(|cells| all.values.insert(id, Table { axes, cells }));
            }
        }
        all
    }

    fn value(&self, program: &Program, id: Id, e: &Expr, axes: &[(String, usize)]) -> Option<Cells> {
        let digit = rounding(&e.elem)?;
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let own = Piece { of: id, dims: axes.iter().map(|(a, n)| full(a, *n)).collect(), fixed: Default::default(), sums: vec![] };
        let read = |k: usize| Cells::new(&shape, |i| self.values[&e.reads[k]].named(axes, &i));
        let by = || e.attrs.iter().find_map(|a| a.strip_prefix("by=")?.parse::<f64>().ok());
        match (e.op.as_str(), e.reads.len()) {
            ("position", 0) => Cells::new(&shape, |i| (i[0] as f64, 0.0)),
            ("scale", 1) => mapped("mul", digit, &read(0)?, by()?),
            ("offset", 1) => mapped("add", digit, &read(0)?, by()?),
            ("convert" | "exp" | "log" | "cos" | "sin", 1) => mapped(&e.op, digit, &read(0)?, 0.0),
            ("add" | "sub" | "mul" | "div", 2) => both(&e.op, digit, &shape, &read(0)?, &read(1)?),
            // the same cells under other names
            ("rename" | "flatten" | "unflatten" | "select", 1) => program.alike(vec![own]).iter().find(|p| p.of == e.reads[0]).and_then(|p| self.cells(p)),
            _ => None,
        }
    }

    fn hidden(&self, e: &Expr) -> Option<Table> {
        let (pos, t) = (self.values.get(e.reads.get(1)?)?, self.values.get(e.reads.get(2)?)?);
        let mut axes = pos.axes.clone();
        axes.extend(t.axes.iter().filter(|a| !pos.axes.contains(a)).cloned());
        let shape: Vec<usize> = axes.iter().map(|a| a.1).collect();
        let cells = Cells::new(&shape, |i| (f64::from(t.named(&axes, &i).0 > pos.named(&axes, &i).0), 0.0))?;
        Some(Table { axes, cells })
    }

    /// The cells of a piece of a value.
    pub(crate) fn cells(&self, p: &Piece) -> Option<Cells> {
        if p.sums.is_empty() { self.values.get(&p.of)?.piece(p, &p.shape()) } else { None }
    }

    /// The last cell of a value. It stays the last one in every view.
    pub(crate) fn last(&self, id: Id) -> Option<f64> {
        self.values.get(&id)?.cells.last()
    }

    /// The last cell of the other half, if `half` says which half it is.
    pub(crate) fn last_but(&self, id: Id, half: &Digit) -> Option<f64> {
        let t = self.values.get(&id)?;
        let last: Vec<usize> = t.axes.iter().map(|(a, n)| n - 1 - if *a == half.axis { half.inner } else { 0 }).collect();
        Some(t.cells.at(&last).0)
    }

    /// Every value that has these cells, and every half of a table for an axis that is rotated.
    pub(crate) fn find(&self, program: &Program, cells: &Cells, elem: &str) -> Vec<Piece> {
        let mut found = vec![];
        for (id, t) in &self.values {
            let own = &program.whole.all()[*id].elem;
            if own != elem && !(is_whole(own) && is_whole(elem)) || t.cells.cells.len() != cells.cells.len() {
                continue;
            }
            let long: Vec<Digit> = t.axes.iter().filter(|a| a.1 > 1).map(|(a, n)| Digit::new(a, 1, *n)).collect();
            for order in orders(long) {
                let row = Piece { of: *id, dims: vec![order], fixed: Default::default(), sums: vec![] };
                let Some(p) = row.viewed(&cells.shape) else { continue };
                if self.cells(&p).is_some_and(|own| cells.is(&own, elem)) {
                    found.push(p);
                }
            }
        }
        for (id, t) in &self.values {
            let own = &program.whole.all()[*id].elem;
            let Some((half, n)) = t.axes.iter().find_map(|(a, n)| Some((program.halves.get(a)?, *n))) else { continue };
            if own != elem || t.cells.cells.len() != 2 * cells.cells.len() {
                continue;
            }
            // the cells before and after the digit that says which half
            let rest = [Digit::new(&half.axis, 2 * half.inner, n / (2 * half.inner)), Digit::new(&half.axis, 1, half.inner)];
            let others = t.axes.iter().filter(|(a, n)| *a != half.axis && *n > 1).map(|(a, n)| Digit::new(a, 1, *n));
            for order in orders(others.chain(rest).filter(|d| d.count > 1).collect()) {
                for k in 0..2 {
                    let row = Piece { of: *id, dims: vec![order.clone()], fixed: [(half.clone(), k)].into(), sums: vec![] };
                    let Some(p) = row.viewed(&cells.shape) else { continue };
                    if self.cells(&p).is_some_and(|own| cells.is(&own, elem)) {
                        found.push(p);
                    }
                }
            }
        }
        // the order of a map is another one each time
        found.sort_by(|a, b| a.of.cmp(&b.of).then_with(|| a.dims.cmp(&b.dims)).then_with(|| a.fixed.cmp(&b.fixed)));
        found
    }

    /// Whether a mask that hides these cells of `x` is that of this line.
    pub(crate) fn hides(&self, id: Id, x: &Piece, hidden: &Cells) -> Option<bool> {
        let mask = self.masks.get(&id)?;
        let shape = x.shape();
        let new = shape.len().checked_sub(hidden.shape.len())?;
        // where neither of them has several cells, one says it all
        let varies = |k: usize| k >= new && hidden.shape[k - new] > 1 || x.dims[k].iter().any(|d| mask.axes.iter().any(|(a, _)| *a == d.axis));
        let few: Vec<usize> = shape.iter().enumerate().map(|(k, n)| if varies(k) { *n } else { 1 }).collect();
        let own = mask.piece(x, &few)?;
        Some(indices(&few).zip(&*own.cells).all(|(i, c)| hidden.at(&i).0 == c.0))
    }
}

fn orders(all: Vec<Digit>) -> Vec<Vec<Digit>> {
    if all.len() <= 1 || all.len() > 4 {
        return vec![all];
    }
    (0..all.len()).flat_map(|k| {
        let mut rest = all.clone();
        let first = rest.remove(k);
        orders(rest).into_iter().map(move |o| [vec![first.clone()], o].concat())
    }).collect()
}

impl Table {
    /// The cell where the axes in `axes` have these numbers.
    pub(crate) fn named(&self, axes: &[(String, usize)], index: &[usize]) -> Cell {
        let own: Vec<usize> = self.axes.iter().map(|(a, _)| axes.iter().position(|(b, _)| a == b).map_or(0, |k| index[k])).collect();
        self.cells.at(&own)
    }

    /// The first cells of a piece, as many as `shape` says. It can have more axes than this table, and longer ones: these are padded, with 0.
    pub(crate) fn piece(&self, p: &Piece, shape: &[usize]) -> Option<Cells> {
        let place = |d: &Digit, k: usize| self.axes.iter().position(|(a, _)| *a == d.axis).map(|x| (x, d.inner * k));
        let mut start = vec![0; self.axes.len()];
        p.fixed.iter().filter_map(|(d, k)| place(d, *k)).for_each(|(x, k)| start[x] += k);
        Cells::new(shape, |index| {
            let mut own = start.clone();
            for (dim, k) in p.dims.iter().zip(index) {
                let mut k = k;
                for d in dim.iter().rev() {
                    place(d, k % d.count).into_iter().for_each(|(x, n)| own[x] += n);
                    k /= d.count;
                }
            }
            let there = own.iter().zip(&self.axes).all(|(k, (_, n))| k < n);
            if there { self.cells.at(&own) } else { (0.0, 0.0) }
        })
    }
}

pub(crate) fn mapped(op: &str, digit: f64, x: &Cells, n: f64) -> Option<Cells> {
    both(op, digit, &x.shape, x, &Cells::text(n, digit))
}

pub(crate) fn both(op: &str, digit: f64, shape: &[usize], x: &Cells, y: &Cells) -> Option<Cells> {
    cell(op, digit, (1.0, 0.0), (1.0, 0.0))?;
    Cells::new(shape, |i| cell(op, digit, x.at(&i), y.at(&i)).expect("the operation is known"))
}
