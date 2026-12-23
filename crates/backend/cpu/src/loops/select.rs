//! `select`: one entry of an axis. `cut`: some neighbouring cells. `join`: the same in the other direction, for every operand.

use super::{Loop, Plan};
use crate::PlanError;
use moonlet::ops::Attr;
use moonlet::Name;
use moonlet_runtime::Compute;

/// The loops over the cells that are picked, and where they begin. The first array has more cells than these: it is the operand of a
/// `select` or a `cut`, and the result of a `join`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selected {
    pub first: usize,
    pub cells: Plan<2>,
}

impl Selected {
    /// The loops of `select`.
    pub fn entry(c: &Compute) -> Result<Selected, PlanError> {
        let (axis, index) = (c.op.axis("axis")?, c.op.number("index")? as usize);
        let mut cells = Plan::new([Plan::read(c, 0)?, Plan::held(c, c.out)?], std::slice::from_ref(axis))?;
        let along = cells.take(axis)?;
        if index >= along.count {
            return Err(PlanError::NoEntry { axis: axis.clone(), entries: along.count, index });
        }
        Ok(Selected { first: index * along.step[0], cells })
    }

    /// The cells of `mix` from the first one on that `mix→post:4 from=2` takes.
    pub fn cut(c: &Compute) -> Result<Selected, PlanError> {
        let Attr::Cut { from, to, .. } = c.op.attr("")? else { return Err(PlanError::NoRegrouping { attribute: c.op.attr("")?.to_string() }) };
        Selected::part((Plan::read(c, 0)?, from), c.op.number("from")? as usize, (&Plan::held(c, c.out)?, to))
    }

    /// For every operand of a `join` where its cells are in the result: one after the other.
    pub fn joined(c: &Compute) -> Result<Vec<Selected>, PlanError> {
        let Attr::Join { from, to } = c.op.attr("")? else { return Err(PlanError::NoRegrouping { attribute: c.op.attr("")?.to_string() }) };
        let (whole, mut first) = (Plan::held(c, c.out)?, 0);
        let all = from.iter().enumerate().map(|(k, axis)| {
            let x = Plan::read(c, k)?;
            let one = Selected::part((whole.clone(), to), first, (&x, axis))?;
            first += x.having(axis)?.cells.len();
            Ok(one)
        });
        let all = all.collect::<Result<_, PlanError>>()?;
        let made = whole.having(to)?.cells.len();
        // or some cells of the result would silently stay 0
        if first == made { Ok(all) } else { Err(PlanError::Together { axis: to.clone(), cells: made, together: first }) }
    }

    /// The cells of `some` along one axis are those of `whole` along another one, from `first` on. All other axes are the same.
    fn part((whole, axis): (Plan<1>, &Name), first: usize, (some, name): (&Plan<1>, &Name)) -> Result<Selected, PlanError> {
        let (all, taken) = (whole.having(axis)?.clone(), some.having(name)?);
        let (step, taken) = (taken.step[0], taken.cells.len());
        if first.checked_add(taken).is_none_or(|end| end > all.cells.len()) {
            return Err(PlanError::NoEntry { axis: axis.clone(), entries: all.cells.len(), index: first.saturating_add(taken).saturating_sub(1) });
        }
        // as if it had all cells of the axis, but as far apart as they are
        let mut as_whole = some.clone();
        for l in as_whole.0.iter_mut().filter(|l| l.name == *name) {
            *l = Loop { step: [step], ..all.clone() };
        }
        let mut cells = Plan::new([whole, as_whole], &[])?;
        let mut begins = 0;
        for l in cells.0.iter_mut().filter(|l| l.name == *axis) {
            begins = first * l.step[0];
            (l.cells, l.count) = (0..taken, taken);
        }
        Ok(Selected { first: begins, cells })
    }

    pub(crate) fn select(&self, x: &[&[f64]], y: &mut [f64]) {
        self.cells.each(|[i, k]| y[k] = x[0][self.first + i]);
    }

    /// Puts the cells of one operand of a `join` where they belong.
    pub(crate) fn join(&self, x: &[f64], y: &mut [f64]) {
        self.cells.each(|[i, k]| y[self.first + i] = x[k]);
    }
}
