//! Instructions that need all cells along one axis: `softmax`, `rmsnorm`, `rotate_half`, and the two halves of a `rmsnorm`
//! whose axis is split.

use crate::plan::{axes, reads, Loop, Plan};
use moonlet::Name;
use moonlet_runtime::Compute;

/// The loops over the other axes, and the one along the line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lines {
    pub others: Plan<2>,
    pub line: Loop<2>,
}

fn lines(c: &Compute, axis: &Name) -> Result<Lines, String> {
    let mut others = Plan::new([reads(c, 0)?, axes(c, c.out)?], &[])?;
    let line = others.take(axis)?;
    Ok(Lines { others, line })
}

/// The loops of `softmax` and `rmsnorm`.
pub fn over(c: &Compute) -> Result<Lines, String> {
    lines(c, c.op.axis("over").map_err(|e| e.to_string())?)
}

/// The largest value is subtracted first, so that no exponential is infinite.
pub(crate) fn softmax(p: &Lines, x: &[&[f64]], y: &mut [f64]) {
    let (n, [from, to]) = (p.line.count, p.line.step);
    p.others.each(|[i, k]| {
        let line = (0..n).map(|j| x[0][i + j * from]);
        let largest = line.clone().fold(f64::NEG_INFINITY, f64::max);
        let sum = line.clone().fold(0.0, |s, v| s + (v - largest).exp());
        line.enumerate().for_each(|(j, v)| y[k + j * to] = (v - largest).exp() / sum);
    });
}

/// The loops of `rmsnorm`, and what is added to the mean of the squares.
pub(crate) fn normed(c: &Compute) -> Result<(Lines, f64), String> {
    Ok((over(c)?, c.op.decimal("eps").map_err(|e| e.to_string())?))
}

pub(crate) fn rmsnorm((p, eps): &(Lines, f64), x: &[&[f64]], y: &mut [f64]) {
    let (n, [from, to]) = (p.line.count, p.line.step);
    p.others.each(|[i, k]| {
        let line = (0..n).map(|j| x[0][i + j * from]);
        let squares = line.clone().fold(0.0, |s, v| s + v * v);
        let size = (squares / n as f64 + eps).sqrt();
        line.enumerate().for_each(|(j, v)| y[k + j * to] = v / size);
    });
}

/// The loops of `rotate_half`.
pub fn halves(c: &Compute) -> Result<Lines, String> {
    let p = lines(c, c.op.axis("axis").map_err(|e| e.to_string())?)?;
    if p.line.count % 2 == 1 {
        return Err(format!("{} has {} cells, which cannot be cut into two halves", p.line.name, p.line.count));
    }
    Ok(p)
}

/// The halves (a, b) become (−b, a).
pub(crate) fn rotate_half(p: &Lines, x: &[&[f64]], y: &mut [f64]) {
    let (half, [from, to]) = (p.line.count / 2, p.line.step);
    p.others.each(|[i, k]| {
        for j in 0..half {
            y[k + j * to] = -x[0][i + (j + half) * from];
            y[k + (j + half) * to] = x[0][i + j * from];
        }
    });
}

/// The loops of `sumsq`.
pub fn summed(c: &Compute) -> Result<Plan<2>, String> {
    Plan::new([reads(c, 0)?, axes(c, c.out)?], std::slice::from_ref(c.op.axis("over").map_err(|e| e.to_string())?))
}

pub(crate) fn sumsq(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] += x[0][i] * x[0][i]);
}

/// The loops of `rmsnorm_apply`, the number of cells that the sum of squares was made of, and what is added to their mean.
pub fn applied(c: &Compute) -> Result<(Plan<3>, f64, f64), String> {
    Ok((Plan::new([reads(c, 0)?, reads(c, 1)?, axes(c, c.out)?], &[])?, c.op.number("n").map_err(|e| e.to_string())? as f64, c.op.decimal("eps").map_err(|e| e.to_string())?))
}

pub(crate) fn rmsnorm_apply((p, n, eps): &(Plan<3>, f64, f64), x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, s, k]| y[k] = x[0][i] / (x[1][s] / n + eps).sqrt());
}
