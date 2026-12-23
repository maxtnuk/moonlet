//! `unflatten` and `flatten`: the cells of several axes, and those of the one axis that they are together.

use super::Plan;
use crate::PlanError;
use moonlet::ops::Attr;
use moonlet::{Name, Type};
use moonlet_runtime::Compute;

impl Plan<2> {
    /// The loops of `unflatten` and `flatten`, over the several axes. Where the single axis is, its cells are as far apart as if the others stood in its place,
    /// so it makes no difference where the other value has them.
    pub fn regrouped(c: &Compute) -> Result<Plan<2>, PlanError> {
        let (x, y) = (Plan::read(c, 0)?, Plan::held(c, c.out)?);
        let read = &c.inputs.first().expect("operand 0 has just been read").ty;
        match c.op.attr("")? {
            Attr::Unflatten { from, to } => {
                let several: Vec<&Name> = to.iter().map(|(n, _)| n).collect();
                Plan::new([x.replaced(from, &several, &y, c.out)?, y], &[])
            }
            Attr::Flatten { from, to } => {
                let several: Vec<&Name> = from.iter().collect();
                let y = y.replaced(to, &several, &x, read)?;
                Plan::new([x, y], &[])
            }
            a => Err(PlanError::NoRegrouping { attribute: a.to_string() }),
        }
    }
}

impl Plan<1> {
    /// With the axes `several` of `other` in the place of `single`. An error if they are not the same cells. `ty` is the type of `other`.
    fn replaced(mut self, single: &Name, several: &[&Name], other: &Plan<1>, ty: &Type) -> Result<Plan<1>, PlanError> {
        let at = self.0.iter().position(|a| a.name == *single).ok_or_else(|| PlanError::NoSuchAxis { axis: single.clone() })?;
        let (mut first, mut cells, mut count, mut parts) = (0, 1, 1, vec![]);
        for name in several {
            let a = other.having(name)?;
            let whole = ty.axes.iter().find(|a| a.name == **name).and_then(|a| a.size.cells()).ok_or_else(|| PlanError::NoSize { axis: (*name).clone() })?;
            first = first * whole + a.cells.start;
            cells *= a.cells.len();
            count *= a.count;
            parts.push(a.clone());
        }
        let a = &self.0[at];
        if a.cells != (first..first + cells) || a.count != count {
            return Err(PlanError::OtherCells { axis: single.clone(), cells: a.cells.clone(), several: several.iter().map(|n| (*n).clone()).collect() });
        }
        self.0.splice(at..=at, parts);
        Ok(self.row_major())
    }
}
