//! Instructions that compute every cell of the result by itself: `matmul`, `mul`, `add`, `sub`, `div`, `scale`, `offset`, `maximum`,
//! `minimum`, `clamp_min`, `clamp_max`, `sqrt`, `silu`, `exp`, `log`, `cos`, `sin`, `causal_inf`, `causal_zero` and `rename`.

use crate::plan::{axes, reads, Plan};
use crate::PlanError;
use moonlet::ops::Attr;
use moonlet_runtime::{maximum as larger, minimum as smaller, Compute};

/// The loops of `matmul`. Products are added in the order of the axes in `contract`, the last one fastest.
pub fn contracted(c: &Compute) -> Result<Plan<3>, PlanError> {
    Plan::new([reads(c, 0)?, reads(c, 1)?, axes(c, c.out)?], c.op.axes("contract")?)
}

pub(crate) fn matmul(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.rows(|[a, b, k], n, step| match step {
        // one number of the left side times neighbouring cells of the right side
        [0, 1, 1] => y[k..k + n].iter_mut().zip(&x[1][b..b + n]).for_each(|(y, b)| *y += x[0][a] * b),
        [i, j, l] => (0..n).for_each(|m| y[k + m * l] += x[0][a + m * i] * x[1][b + m * j]),
    });
}

/// The loops over the cells of two operands. One that does not have an axis has the same value everywhere along it.
pub fn two(c: &Compute) -> Result<Plan<3>, PlanError> {
    Plan::new([reads(c, 0)?, reads(c, 1)?, axes(c, c.out)?], &[])
}

pub(crate) fn mul(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = x[0][a] * x[1][b]);
}

pub(crate) fn add(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = x[0][a] + x[1][b]);
}

pub(crate) fn sub(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = x[0][a] - x[1][b]);
}

pub(crate) fn div(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = x[0][a] / x[1][b]);
}

/// The loops of `causal_inf` and `causal_zero`.
pub fn three(c: &Compute) -> Result<Plan<4>, PlanError> {
    Plan::new([reads(c, 0)?, reads(c, 1)?, reads(c, 2)?, axes(c, c.out)?], &[])
}

fn causal(p: &Plan<4>, x: &[&[f64]], y: &mut [f64], outside: f64) {
    p.each(|[s, pos, t, k]| y[k] = if x[2][t] <= x[1][pos] { x[0][s] } else { outside });
}

pub(crate) fn causal_inf(p: &Plan<4>, x: &[&[f64]], y: &mut [f64]) {
    causal(p, x, y, f64::NEG_INFINITY);
}

pub(crate) fn causal_zero(p: &Plan<4>, x: &[&[f64]], y: &mut [f64]) {
    causal(p, x, y, 0.0);
}

pub(crate) fn maximum(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = larger(x[0][a], x[1][b]));
}

pub(crate) fn minimum(p: &Plan<3>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[a, b, k]| y[k] = smaller(x[0][a], x[1][b]));
}

/// The loops over the cells of one operand.
pub fn one(c: &Compute) -> Result<Plan<2>, PlanError> {
    Plan::new([reads(c, 0)?, axes(c, c.out)?], &[])
}

/// The loops of `scale`, `offset`, `clamp_min` and `clamp_max`, and the number on the line.
pub(crate) fn by(c: &Compute) -> Result<(Plan<2>, f64), PlanError> {
    Ok((one(c)?, c.op.decimal("by")?))
}

pub(crate) fn scale((p, by): &(Plan<2>, f64), x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i] * by);
}

pub(crate) fn offset((p, by): &(Plan<2>, f64), x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i] + by);
}

pub(crate) fn clamp_min((p, by): &(Plan<2>, f64), x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = larger(x[0][i], *by));
}

pub(crate) fn clamp_max((p, by): &(Plan<2>, f64), x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = smaller(x[0][i], *by));
}

pub(crate) fn sqrt(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i].sqrt());
}

pub(crate) fn exp(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i].exp());
}

pub(crate) fn log(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i].ln());
}

pub(crate) fn cos(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i].cos());
}

pub(crate) fn sin(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i].sin());
}

pub(crate) fn silu(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i] / (1.0 + (-x[0][i]).exp()));
}

/// The loops of `rename`: the axis of the operand gets the name that it has in the result.
pub fn renamed(c: &Compute) -> Result<Plan<2>, PlanError> {
    let Attr::Renaming { from, to, range } = c.op.attr("")? else { return Err(PlanError::NoRenaming) };
    if range.is_some() {
        return Err(PlanError::Range);
    }
    let mut x = reads(c, 0)?;
    x.iter_mut().filter(|a| a.name == *from).for_each(|a| a.name = to.clone());
    Plan::new([x, axes(c, c.out)?], &[])
}

pub(crate) fn copy(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] = x[0][i]);
}
