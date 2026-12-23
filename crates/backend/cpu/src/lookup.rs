//! `lookup`: the rows of a table that numbers in another value name.

use crate::plan::{axes, reads, Axis, Loop, Plan};
use crate::PlanError;
use moonlet::{Size, ValueName};
use moonlet_runtime::{row, Compute, RowError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lookup {
    /// `ids`, the table and the result, without the rows of the table. Those over `ids` are the first `outer`.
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

/// The loops of `lookup`.
pub fn rows(c: &Compute) -> Result<Lookup, PlanError> {
    let axis = c.op.axis("axis")?;
    let (table, ids) = (reads(c, 0)?, reads(c, 1)?);
    let (Some(held), Some(size)) = (table.iter().find(|a| a.name == *axis), c.inputs[0].ty.axes.iter().find(|a| a.name == *axis).map(|a| a.size)) else {
        return Err(PlanError::NoTableAxis { axis: axis.clone() });
    };
    if ids.iter().any(|a| a.name == *axis) {
        return Err(PlanError::TableAxisInIds { axis: axis.clone() });
    }
    let rows = match size {
        Size::Exact(n) | Size::Padded { actual: n, .. } => n,
        Size::Unknown => return Err(PlanError::NoSize { axis: axis.clone() }),
        Size::UpTo(_) | Size::PaddedUpTo { .. } => return Err(PlanError::SizeAtStart { axis: axis.clone() }),
    };
    let (first, each_id) = (held.cells.start, Plan::new([ids.clone()], &[])?);
    let mut cells = Plan::new([ids.clone(), table, axes(c, c.out)?], std::slice::from_ref(axis))?;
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
