//! Instructions that compute every cell of the result by itself, such as `mul`, `exp` and `causal_inf`, and `matmul`. What is made of the
//! cells is in the table of the backend.

use super::Plan;
use crate::PlanError;
use moonlet::ops::Attr;
use moonlet_runtime::Compute;

impl Plan<2> {
    /// The loops over the cells of one operand.
    pub fn one(c: &Compute) -> Result<Plan<2>, PlanError> {
        Plan::new([Plan::read(c, 0)?, Plan::held(c, c.out)?], &[])
    }

    /// The loops of `scale`, `offset`, `clamp_min` and `clamp_max`, and the number on the line.
    pub(crate) fn by(c: &Compute) -> Result<(Plan<2>, f64), PlanError> {
        Ok((Plan::one(c)?, c.op.decimal("by")?))
    }

    /// The loops of `sum` and `sumsq`.
    pub fn summed(c: &Compute) -> Result<Plan<2>, PlanError> {
        Plan::new([Plan::read(c, 0)?, Plan::held(c, c.out)?], std::slice::from_ref(c.op.axis("over")?))
    }

    /// The loops of `rename`: the axis of the operand gets the name that it has in the result.
    pub fn renamed(c: &Compute) -> Result<Plan<2>, PlanError> {
        let Attr::Renaming { from, to, range } = c.op.attr("")? else { return Err(PlanError::NoRenaming) };
        if range.is_some() {
            return Err(PlanError::Range);
        }
        let mut x = Plan::read(c, 0)?;
        x.0.iter_mut().filter(|a| a.name == *from).for_each(|a| a.name = to.clone());
        Plan::new([x, Plan::held(c, c.out)?], &[])
    }

    /// Makes every cell of the result from one cell.
    pub(crate) fn map(&self, x: &[&[f64]], y: &mut [f64], f: impl Fn(f64) -> f64) {
        self.each(|[i, k]| y[k] = f(x[0][i]));
    }

    /// Adds up what `f` makes of the cells.
    pub(crate) fn sum(&self, x: &[&[f64]], y: &mut [f64], f: impl Fn(f64) -> f64) {
        self.each(|[i, k]| y[k] += f(x[0][i]));
    }
}

impl Plan<3> {
    /// The loops over the cells of two operands. One that does not have an axis has the same value everywhere along it.
    pub fn two(c: &Compute) -> Result<Plan<3>, PlanError> {
        Plan::new([Plan::read(c, 0)?, Plan::read(c, 1)?, Plan::held(c, c.out)?], &[])
    }

    /// The loops of `matmul`. Products are added in the order of the axes in `contract`, the last one fastest.
    pub fn contracted(c: &Compute) -> Result<Plan<3>, PlanError> {
        Plan::new([Plan::read(c, 0)?, Plan::read(c, 1)?, Plan::held(c, c.out)?], c.op.axes("contract")?)
    }

    /// Makes every cell of the result from two cells.
    pub(crate) fn zip(&self, x: &[&[f64]], y: &mut [f64], f: impl Fn(f64, f64) -> f64) {
        self.each(|[a, b, k]| y[k] = f(x[0][a], x[1][b]));
    }

    pub(crate) fn matmul(&self, x: &[&[f64]], y: &mut [f64]) {
        self.rows(|[a, b, k], n, step| match step {
            // one number of the left side times neighbouring cells of the right side
            [0, 1, 1] => y[k..k + n].iter_mut().zip(&x[1][b..b + n]).for_each(|(y, b)| *y += x[0][a] * b),
            [i, j, l] => (0..n).for_each(|m| y[k + m * l] += x[0][a + m * i] * x[1][b + m * j]),
        });
    }
}

impl Plan<4> {
    /// The loops of `causal_inf` and `causal_zero`.
    pub fn three(c: &Compute) -> Result<Plan<4>, PlanError> {
        Plan::new([Plan::read(c, 0)?, Plan::read(c, 1)?, Plan::read(c, 2)?, Plan::held(c, c.out)?], &[])
    }

    /// The cells of the first operand where the third one is at most the second one, and `outside` everywhere else.
    pub(crate) fn causal(&self, x: &[&[f64]], y: &mut [f64], outside: f64) {
        self.each(|[s, pos, t, k]| y[k] = if x[2][t] <= x[1][pos] { x[0][s] } else { outside });
    }
}
