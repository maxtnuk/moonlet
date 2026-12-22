//! `lookup`: the rows of a table that numbers in another value name.

use crate::plan::{axes, reads, Axis, Loop, Plan};
use moonlet::{Size, ValueName};
use moonlet_runtime::Compute;

pub(crate) struct Lookup {
    /// `ids`, the table and the result, without the rows of the table.
    cells: Plan<3>,
    /// `ids` alone.
    each_id: Plan<1>,
    /// The step from one row of the table to the next.
    row: Loop<3>,
    /// The first row of the table that this device has. It has `row.count`.
    first: usize,
    /// The number of rows of the whole table, without padding.
    rows: usize,
    name: ValueName,
    ids: Vec<Axis>,
}

pub(crate) fn rows(c: &Compute) -> Result<Lookup, String> {
    let axis = c.op.axis("axis")?;
    let (table, ids) = (reads(c, 0)?, reads(c, 1)?);
    let (Some(held), Some(size)) = (table.iter().find(|a| a.name == *axis), c.inputs[0].ty.axes.iter().find(|a| a.name == *axis).map(|a| a.size)) else {
        return Err(format!("the table has no axis {axis}"));
    };
    if ids.iter().any(|a| a.name == *axis) {
        return Err(format!("the axis {axis} of the table is also one of the ids, so its name does not say which one is meant"));
    }
    let rows = match size {
        Size::Exact(n) | Size::Padded { actual: n, .. } => n,
        Size::Unknown => return Err(format!("the axis {axis} has no size")),
    };
    let (first, each_id) = (held.cells.start, Plan::new([ids.clone()], &[])?);
    let mut cells = Plan::new([ids.clone(), table, axes(c, c.out)?], std::slice::from_ref(axis))?;
    let row = cells.take(axis)?;
    Ok(Lookup { cells, each_id, row, first, rows, name: c.op.operands()[1].value.clone(), ids })
}

/// Rows that other devices have stay 0, so the results of all devices add up to the whole one.
pub(crate) fn lookup(p: &Lookup, x: &[&[f64]], y: &mut [f64]) -> Result<(), String> {
    let mut wrong = None;
    p.each_id.each(|[i]| {
        let id = x[1][i];
        let why = if id.fract() != 0.0 {
            "is not an integer".to_string() // also NaN and infinity
        } else if id < 0.0 || id >= p.rows as f64 {
            format!("is not a row of the table, which has {} of them, counted from 0", p.rows)
        } else {
            return;
        };
        wrong.get_or_insert_with(|| format!("the cell {:?} of {} is {id}, which {why}", place(&p.ids, i), p.name));
    });
    if let Some(e) = wrong {
        return Err(e);
    }
    p.cells.each(|[i, t, k]| {
        let row = (x[1][i] as usize).checked_sub(p.first).filter(|r| *r < p.row.count);
        y[k] = row.map_or(0.0, |r| x[0][t + r * p.row.step[1]]);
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
