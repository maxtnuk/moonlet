//! `unflatten` and `flatten`: the cells of several axes, and those of the one axis that they are together.

use crate::plan::{axes, reads, Axis, Plan};
use moonlet::ops::Attr;
use moonlet::{Name, Size, Type};
use moonlet_runtime::Compute;

/// The loops go over the several axes. Where the single axis is, its cells are as far apart as if the others stood in its place,
/// so it makes no difference where the other value has them.
pub fn regrouped(c: &Compute) -> Result<Plan<2>, String> {
    let (x, y) = (reads(c, 0)?, axes(c, c.out)?);
    let read = &c.inputs.first().ok_or("there is no operand")?.ty;
    match c.op.attr("").map_err(|e| e.to_string())? {
        Attr::Unflatten { from, to } => {
            let several: Vec<&Name> = to.iter().map(|(n, _)| n).collect();
            Plan::new([replaced(x, from, &several, &y, c.out)?, y], &[])
        }
        Attr::Flatten { from, to } => {
            let several: Vec<&Name> = from.iter().collect();
            let y = replaced(y, to, &several, &x, read)?;
            Plan::new([x, y], &[])
        }
        a => Err(format!("{a} does not say which axes belong together")),
    }
}

/// `one` with the axes `several` of `other` in the place of `single`. An error if they are not the same cells. `ty` is the type of `other`.
fn replaced(mut one: Vec<Axis>, single: &Name, several: &[&Name], other: &[Axis], ty: &Type) -> Result<Vec<Axis>, String> {
    let at = one.iter().position(|a| a.name == *single).ok_or_else(|| format!("there is no axis {single}"))?;
    let (mut first, mut cells, mut actual, mut parts) = (0, 1, 1, vec![]);
    for name in several {
        let a = other.iter().find(|a| a.name == **name).ok_or_else(|| format!("there is no axis {name}"))?;
        let whole = match ty.axes.iter().find(|a| a.name == **name).map(|a| a.size) {
            Some(Size::Exact(n) | Size::Padded { to: n, .. }) => n,
            _ => return Err(format!("the axis {name} has no size")),
        };
        first = first * whole + a.cells.start;
        cells *= a.cells.len();
        actual *= a.actual;
        parts.push(a.clone());
    }
    let a = &one[at];
    if a.cells != (first..first + cells) || a.actual != actual {
        return Err(format!("this device has the cells {:?} of {single}, which are not the cells that it has of {}", a.cells, several.iter().map(|n| n.as_str()).collect::<Vec<_>>().join(", ")));
    }
    one.splice(at..=at, parts);
    Ok(one)
}
