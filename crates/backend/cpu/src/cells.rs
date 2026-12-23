//! Instructions that compute every cell of the result by itself: `matmul`, `mul`, `add`, `silu` and `rename`.

use crate::plan::{axes, reads, Plan};
use moonlet::ops::Attr;
use moonlet_runtime::Compute;

/// The loops of `matmul`. Products are added in the order of the axes in `contract`, the last one fastest.
pub fn contracted(c: &Compute) -> Result<Plan<3>, String> {
    Plan::new([reads(c, 0)?, reads(c, 1)?, axes(c, c.out)?], c.op.axes("contract").map_err(|e| e.to_string())?)
}

pub(crate) fn matmul(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] += x[0][a] * x[1][b]);
}

/// The loops over the cells of two operands. One that does not have an axis has the same value everywhere along it.
pub fn two(c: &Compute) -> Result<Plan<3>, String> {
    Plan::new([reads(c, 0)?, reads(c, 1)?, axes(c, c.out)?], &[])
}

pub(crate) fn mul(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = x[0][a] * x[1][b]);
}

pub(crate) fn add(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = x[0][a] + x[1][b]);
}

/// The loops over the cells of one operand.
pub fn one(c: &Compute) -> Result<Plan<2>, String> {
    Plan::new([reads(c, 0)?, axes(c, c.out)?], &[])
}

pub(crate) fn silu(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i] / (1.0 + (-x[0][i]).exp()));
}

/// The loops of `rename`: the axis of the operand gets the name that it has in the result.
pub fn renamed(c: &Compute) -> Result<Plan<2>, String> {
    let Attr::Renaming { from, to, range } = c.op.attr("").map_err(|e| e.to_string())? else { return Err("rename needs <old axis>→<new axis>".to_string()) };
    if range.is_some() {
        return Err("a range condition on the new axis is not implemented".to_string());
    }
    let mut x = reads(c, 0)?;
    x.iter_mut().filter(|a| a.name == *from).for_each(|a| a.name = to.clone());
    Plan::new([x, axes(c, c.out)?], &[])
}

pub(crate) fn copy(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i]);
}
