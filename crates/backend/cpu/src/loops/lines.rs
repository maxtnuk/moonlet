//! Instructions that need all cells along one axis: `softmax`, `rmsnorm`, `rotate_half`, `amax` and `topk`. And `rmsnorm_apply`, the second
//! half of a `rmsnorm` whose axis is split.

use super::plan::size;
use super::{Loop, Plan};
use crate::PlanError;
use moonlet::Name;
use moonlet_runtime::{largest, maximum, Compute};

/// The loops over the other axes, and the one along the line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lines {
    pub others: Plan<2>,
    pub line: Loop<2>,
}

impl Lines {
    fn along(mut others: Plan<2>, axis: &Name) -> Result<Lines, PlanError> {
        let line = others.take(axis)?;
        Ok(Lines { others, line })
    }

    /// The loops of `softmax` and `rmsnorm`.
    pub fn over(c: &Compute) -> Result<Lines, PlanError> {
        Lines::along(Plan::one(c)?, c.op.axis("over")?)
    }

    /// The loops of `rmsnorm`, with what is added to the mean of the squares.
    pub(crate) fn normed(c: &Compute) -> Result<(Lines, f64), PlanError> {
        Ok((Lines::over(c)?, c.op.decimal("eps")?))
    }

    /// The loops of `rotate_half`.
    pub fn halves(c: &Compute) -> Result<Lines, PlanError> {
        let p = Lines::along(Plan::one(c)?, c.op.axis("axis")?)?;
        if p.line.count % 2 == 1 {
            return Err(PlanError::Halves { axis: p.line.name, cells: p.line.count });
        }
        Ok(p)
    }

    /// The loops of `amax`. The result has no axis along the line.
    pub fn extreme(c: &Compute) -> Result<Lines, PlanError> {
        Lines::along(Plan::summed(c)?, c.op.axis("over")?)
    }

    /// The largest value is subtracted first, so that no exponential is infinite.
    pub(crate) fn softmax(&self, x: &[&[f64]], y: &mut [f64]) {
        let (n, [from, to]) = (self.line.count, self.line.step);
        self.others.each(|[i, k]| {
            let line = (0..n).map(|j| x[0][i + j * from]);
            let largest = line.clone().fold(f64::NEG_INFINITY, f64::max);
            let sum = line.clone().fold(0.0, |s, v| s + (v - largest).exp());
            line.enumerate().for_each(|(j, v)| y[k + j * to] = (v - largest).exp() / sum);
        });
    }

    pub(crate) fn rmsnorm(&self, eps: f64, x: &[&[f64]], y: &mut [f64]) {
        let (n, [from, to]) = (self.line.count, self.line.step);
        self.others.each(|[i, k]| {
            let line = (0..n).map(|j| x[0][i + j * from]);
            let squares = line.clone().fold(0.0, |s, v| s + v * v);
            let size = (squares / n as f64 + eps).sqrt();
            line.enumerate().for_each(|(j, v)| y[k + j * to] = v / size);
        });
    }

    /// The halves (a, b) become (−b, a).
    pub(crate) fn rotate_half(&self, x: &[&[f64]], y: &mut [f64]) {
        let (half, [from, to]) = (self.line.count / 2, self.line.step);
        self.others.each(|[i, k]| {
            for j in 0..half {
                y[k + j * to] = -x[0][i + (j + half) * from];
                y[k + (j + half) * to] = x[0][i + j * from];
            }
        });
    }

    pub(crate) fn amax(&self, x: &[&[f64]], y: &mut [f64]) {
        let (n, from) = (self.line.count, self.line.step[0]);
        self.others.each(|[i, k]| y[k] = (0..n).fold(f64::NEG_INFINITY, |m, j| maximum(m, x[0][i + j * from])));
    }
}

/// `topk`. Both results have the same cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Best {
    pub others: Plan<2>,
    /// The loop along the axis of the operand.
    pub line: Loop<1>,
    /// The loop along the new axis of the results.
    pub places: Loop<1>,
}

impl Best {
    pub fn of(c: &Compute) -> Result<Best, PlanError> {
        let (over, (new, _)) = (c.op.axis("over")?, c.op.new_axis("k")?);
        let (others, line, places) = Plan::exchanged(Plan::read(c, 0)?, over, Plan::held(c, c.out)?, new)?;
        Ok(Best { others, line, places })
    }

    pub(crate) fn topk(&self, x: &[f64], [y, at]: [&mut [f64]; 2]) {
        let ([from], [to]) = (self.line.step, self.places.step);
        self.others.each(|[i, k]| {
            for (n, j) in largest(self.line.count, self.places.count, |j| x[i + j * from]).into_iter().enumerate() {
                y[k + n * to] = x[i + j * from];
                at[k + n * to] = j as f64;
            }
        });
    }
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

impl Applied {
    pub fn of(c: &Compute) -> Result<Applied, PlanError> {
        Ok(Applied { cells: Plan::two(c)?, count: size(c, 0, c.op.axis("over")?)?, eps: c.op.decimal("eps")? })
    }

    pub(crate) fn rmsnorm_apply(&self, x: &[&[f64]], y: &mut [f64]) {
        self.cells.each(|[i, s, k]| y[k] = x[0][i] / (x[1][s] / self.count as f64 + self.eps).sqrt());
    }
}
