//! `select`: one entry of an axis. `cut`: some neighbouring cells. `join`: the same in the other direction, for every operand.

use crate::plan::{axes, reads, step, Axis, Plan};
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

pub fn selected(c: &Compute) -> Result<Selected, PlanError> {
    let (axis, index) = (c.op.axis("axis")?, c.op.number("index")? as usize);
    let mut cells = Plan::new([reads(c, 0)?, axes(c, c.out)?], std::slice::from_ref(axis))?;
    let along = cells.take(axis)?;
    if index >= along.count {
        return Err(PlanError::NoEntry { axis: axis.clone(), entries: along.count, index });
    }
    Ok(Selected { first: index * along.step[0], cells })
}

/// The cells of `mix` from the first one on that `mix→post:4 from=2` takes.
pub fn cut(c: &Compute) -> Result<Selected, PlanError> {
    let Attr::Cut { from, to, .. } = c.op.attr("")? else { return Err(PlanError::NoRegrouping { attribute: c.op.attr("")?.to_string() }) };
    part((reads(c, 0)?, from), c.op.number("from")? as usize, (&axes(c, c.out)?, to))
}

/// For every operand where its cells are in the result: one after the other.
pub fn joined(c: &Compute) -> Result<Vec<Selected>, PlanError> {
    let Attr::Join { from, to } = c.op.attr("")? else { return Err(PlanError::NoRegrouping { attribute: c.op.attr("")?.to_string() }) };
    let (whole, mut first) = (axes(c, c.out)?, 0);
    let all = from.iter().enumerate().map(|(k, axis)| {
        let x = reads(c, k)?;
        let one = part((whole.clone(), to), first, (&x, axis))?;
        first += along(&x, axis)?.cells.len();
        Ok(one)
    });
    let all = all.collect::<Result<_, PlanError>>()?;
    let made = along(&whole, to)?.cells.len();
    // or some cells of the result would silently stay 0
    if first == made { Ok(all) } else { Err(PlanError::Together { axis: to.clone(), cells: made, together: first }) }
}

fn along<'a>(axes: &'a [Axis], name: &Name) -> Result<&'a Axis, PlanError> {
    axes.iter().find(|a| a.name == *name).ok_or_else(|| PlanError::NoSuchAxis { axis: name.clone() })
}

/// The cells of `some` along one axis are those of `whole` along another one, from `first` on. All other axes are the same.
fn part((whole, axis): (Vec<Axis>, &Name), first: usize, (some, name): (&[Axis], &Name)) -> Result<Selected, PlanError> {
    let (all, taken) = (along(&whole, axis)?.clone(), along(some, name)?.cells.len());
    if first.checked_add(taken).is_none_or(|end| end > all.cells.len()) {
        return Err(PlanError::NoEntry { axis: axis.clone(), entries: all.cells.len(), index: first.saturating_add(taken).saturating_sub(1) });
    }
    let as_whole = some.iter().map(|a| if a.name == *name { all.clone() } else { a.clone() }).collect();
    let mut cells = Plan::new([whole, as_whole], &[])?;
    for l in &mut cells.0 {
        l.step[1] = step(some, if l.name == *axis { name } else { &l.name });
        if l.name == *axis {
            (l.cells, l.count) = (0..taken, taken);
        }
    }
    let begins = cells.0.iter().find(|l| l.name == *axis).map_or(0, |l| first * l.step[0]);
    Ok(Selected { first: begins, cells })
}

pub(crate) fn join(parts: &[Selected], x: &[&[f64]], y: &mut [f64]) {
    for (s, x) in parts.iter().zip(x) {
        s.cells.each(|[i, k]| y[s.first + i] = x[k]);
    }
}

pub(crate) fn select(s: &Selected, x: &[&[f64]], y: &mut [f64]) {
    s.cells.each(|[i, k]| y[k] = x[0][s.first + i]);
}
