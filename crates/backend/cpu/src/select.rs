//! `select`: one entry of an axis.

use crate::plan::{axes, reads, Plan};
use moonlet_runtime::Compute;

/// The loops over the other axes, and where the entry begins in the operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selected {
    pub first: usize,
    pub cells: Plan<2>,
}

pub fn selected(c: &Compute) -> Result<Selected, String> {
    let (axis, index) = (c.op.axis("axis").map_err(|e| e.to_string())?, c.op.number("index").map_err(|e| e.to_string())? as usize);
    let mut cells = Plan::new([reads(c, 0)?, axes(c, c.out)?], std::slice::from_ref(axis))?;
    let along = cells.take(axis)?;
    if index >= along.count {
        return Err(format!("{axis} has {} entries here, so there is no {index}, counted from 0", along.count));
    }
    Ok(Selected { first: index * along.step[0], cells })
}

pub(crate) fn select(s: &Selected, x: &[&[f64]], y: &mut [f64]) {
    s.cells.each(|[i, k]| y[k] = x[0][s.first + i]);
}
