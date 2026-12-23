//! `lookup` and `update`: numbers in a value name the rows of a table that are read or written.

use super::plan::{axes, reads, size, Axis, Loop, Plan};
use crate::PlanError;
use moonlet::ValueName;
use moonlet_runtime::{row, Compute, RowError, RowsOnce};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    /// `ids`, the table and the value with the rows that are read or to be written, without the rows of the table. Those over `ids` are the first `outer`.
    pub cells: Plan<3>,
    pub outer: usize,
    /// The rows of the table that this device has.
    pub row: Loop<3>,
    /// The number of the first one in the whole table.
    pub first: usize,
    /// The number of rows of the whole table, without padding.
    pub rows: usize,
    /// The value with the ids, and where the piece that is read starts in it.
    pub name: ValueName,
    pub starts: Vec<usize>,
    each_id: Plan<1>,
    ids: Vec<Axis>,
}

/// The loops of `update`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Update {
    /// The table as it was and the result: all cells are copied first.
    pub kept: Plan<2>,
    /// Here the table is the result.
    pub written: Lookup,
    /// The axes of `ids`, by number, that the table has too.
    pub beside: Vec<usize>,
}

/// The loops of `lookup`.
pub fn rows(c: &Compute) -> Result<Lookup, PlanError> {
    by_number(c, reads(c, 0)?, axes(c, c.out)?)
}

/// The loops of `update`.
pub fn written(c: &Compute) -> Result<Update, PlanError> {
    let (table, made, ids) = (reads(c, 0)?, axes(c, c.out)?, reads(c, 1)?);
    let beside = ids.iter().enumerate().filter(|(_, a)| table.iter().any(|b| b.name == a.name)).map(|(k, _)| k).collect();
    Ok(Update { kept: Plan::new([table, made.clone()], &[])?, written: by_number(c, made, reads(c, 2)?)?, beside })
}

/// `others` has the axes of the numbers instead of the one that they are along.
fn by_number(c: &Compute, table: Vec<Axis>, others: Vec<Axis>) -> Result<Lookup, PlanError> {
    let (axis, ids) = (c.op.axis("axis")?, reads(c, 1)?);
    let held = table.iter().find(|a| a.name == *axis).ok_or_else(|| PlanError::NoTableAxis { axis: axis.clone() })?;
    if ids.iter().any(|a| a.name == *axis) {
        return Err(PlanError::TableAxisInIds { axis: axis.clone() });
    }
    let rows = size(c, 0, axis)?;
    let (first, each_id) = (held.cells.start, Plan::new([ids.clone()], &[])?);
    let mut cells = Plan::new([ids.clone(), table, others], std::slice::from_ref(axis))?;
    let row = cells.take(axis)?;
    let starts = ids.iter().map(|a| a.cells.start).collect();
    Ok(Lookup { cells, outer: ids.len(), row, first, rows, name: c.op.operands()[1].value.clone(), starts, each_id, ids })
}

/// Rows that other devices have stay 0, so the results of all devices add up to the whole one.
pub(crate) fn lookup(p: &Lookup, x: &[&[f64]], y: &mut [f64]) -> Result<(), RowError> {
    let mut wrong = None;
    p.each_id.each(|[i]| {
        if let (None, Err(e)) = (&wrong, row(x[1][i], p.rows, || format!("the cell {:?} of {}", place(&p.ids, i), p.name))) {
            wrong = Some(e);
        }
    });
    if let Some(e) = wrong {
        return Err(e);
    }
    p.cells.each(|[i, t, k]| {
        let here = (x[1][i] as usize).checked_sub(p.first).filter(|r| *r < p.row.count);
        y[k] = here.map_or(0.0, |r| x[0][t + r * p.row.step[1]]);
    });
    Ok(())
}

/// All numbers are checked, also those of rows that only other devices have, so all devices find the same mistake.
pub(crate) fn update(p: &Update, x: &[&[f64]], y: &mut [f64]) -> Result<(), RowError> {
    p.kept.each(|[i, k]| y[k] = x[0][i]);
    put(p, x[1], x[2], y)
}

/// Only the rows with these numbers. `y` has all others already.
pub(crate) fn put(p: &Update, ids: &[f64], value: &[f64], y: &mut [f64]) -> Result<(), RowError> {
    let (w, mut once, mut wrong) = (&p.written, RowsOnce::default(), None);
    w.each_id.each(|[i]| {
        let cell = place(&w.ids, i);
        let beside: Vec<usize> = p.beside.iter().map(|k| cell[*k]).collect();
        if let (None, Err(e)) = (&wrong, once.row(ids[i], w.rows, &beside, || format!("the cell {cell:?} of {}", w.name))) {
            wrong = Some(e);
        }
    });
    if let Some(e) = wrong {
        return Err(e);
    }
    w.cells.each(|[i, t, k]| {
        if let Some(r) = (ids[i] as usize).checked_sub(w.first).filter(|r| *r < w.row.count) {
            y[t + r * w.row.step[1]] = value[k];
        }
    });
    Ok(())
}

/// The cell of the whole value that is at `at` in the piece of this device.
fn place(axes: &[Axis], mut at: usize) -> Vec<usize> {
    let mut cell: Vec<usize> = axes.iter().rev().map(|a| {
        let i = a.cells.start + at % a.cells.len();
        at /= a.cells.len();
        i
    }).collect();
    cell.reverse();
    cell
}
