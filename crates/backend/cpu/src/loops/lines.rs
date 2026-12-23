//! Instructions that need all cells along one axis: `softmax`, `rmsnorm`, `rotate_half`, `amax`, `topk`, and the two halves of a `rmsnorm`
//! whose axis is split.

use super::plan::{axes, reads, size, Loop, Plan};
use crate::PlanError;
use moonlet::Name;
use moonlet_runtime::{largest, maximum, Compute};

/// The loops over the other axes, and the one along the line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lines {
    pub others: Plan<2>,
    pub line: Loop<2>,
}

fn lines(c: &Compute, axis: &Name) -> Result<Lines, PlanError> {
    let mut others = Plan::new([reads(c, 0)?, axes(c, c.out)?], &[])?;
    let line = others.take(axis)?;
    Ok(Lines { others, line })
}

/// The loops of `softmax` and `rmsnorm`.
pub fn over(c: &Compute) -> Result<Lines, PlanError> {
    lines(c, c.op.axis("over")?)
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
pub(crate) fn normed(c: &Compute) -> Result<(Lines, f64), PlanError> {
    Ok((over(c)?, c.op.decimal("eps")?))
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
pub fn halves(c: &Compute) -> Result<Lines, PlanError> {
    let p = lines(c, c.op.axis("axis")?)?;
    if p.line.count % 2 == 1 {
        return Err(PlanError::Halves { axis: p.line.name, cells: p.line.count });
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

/// The loops of `amax`. The result has no axis along the line.
pub fn extreme(c: &Compute) -> Result<Lines, PlanError> {
    let mut others = summed(c)?;
    let line = others.take(c.op.axis("over")?)?;
    Ok(Lines { others, line })
}

pub(crate) fn amax(p: &Lines, x: &[&[f64]], y: &mut [f64]) {
    let (n, from) = (p.line.count, p.line.step[0]);
    p.others.each(|[i, k]| y[k] = (0..n).fold(f64::NEG_INFINITY, |m, j| maximum(m, x[0][i + j * from])));
}

/// `topk`. Both results have the same cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Best {
    pub others: Plan<2>,
    /// Along the axis of the operand.
    pub line: Loop<1>,
    /// Along the new axis of the results.
    pub places: Loop<1>,
}

/// The loops of `topk`.
pub fn best(c: &Compute) -> Result<Best, PlanError> {
    let (over, (new, _)) = (c.op.axis("over")?, c.op.new_axis("k")?);
    let (others, line, places) = Plan::exchanged(reads(c, 0)?, over, axes(c, c.out)?, new)?;
    Ok(Best { others, line, places })
}

pub(crate) fn topk(p: &Best, x: &[f64], [y, at]: [&mut [f64]; 2]) {
    let ([from], [to]) = (p.line.step, p.places.step);
    p.others.each(|[i, k]| {
        for (n, j) in largest(p.line.count, p.places.count, |j| x[i + j * from]).into_iter().enumerate() {
            y[k + n * to] = x[i + j * from];
            at[k + n * to] = j as f64;
        }
    });
}

/// The loops of `sum` and `sumsq`.
pub fn summed(c: &Compute) -> Result<Plan<2>, PlanError> {
    Plan::new([reads(c, 0)?, axes(c, c.out)?], std::slice::from_ref(c.op.axis("over")?))
}

pub(crate) fn sum(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] += x[0][i]);
}

pub(crate) fn sumsq(p: &Plan<2>, x: &[&[f64]], y: &mut [f64]) {
    p.each(|[i, k]| y[k] += x[0][i] * x[0][i]);
}

/// `rmsnorm_apply`.
#[derive(Debug, Clone, PartialEq)]
pub struct Applied {
    pub cells: Plan<3>,
    /// The number of cells that the sum of squares was made of: all of the axis, on all devices, without padding.
    pub count: usize,
    /// What is added to their mean.
    pub eps: f64,
}

/// The loops of `rmsnorm_apply`.
pub fn applied(c: &Compute) -> Result<Applied, PlanError> {
    let cells = Plan::new([reads(c, 0)?, reads(c, 1)?, axes(c, c.out)?], &[])?;
    Ok(Applied { cells, count: size(c, 0, c.op.axis("over")?)?, eps: c.op.decimal("eps")? })
}

pub(crate) fn rmsnorm_apply(p: &Applied, x: &[&[f64]], y: &mut [f64]) {
    p.cells.each(|[i, s, k]| y[k] = x[0][i] / (x[1][s] / p.count as f64 + p.eps).sqrt());
}
