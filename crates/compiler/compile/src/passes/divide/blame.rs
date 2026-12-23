//! Which lines of the placement are the reason of a mistake.

use crate::passes::divided::{Extent, Shape};
use crate::placement::plan::{Division, Plan};
use crate::table::{AxisId, FunctionId};
use moonlet::Attr;
use moonlet_logical::Pos;

/// The lines of the placement that divide these axes.
pub(crate) fn lines(placement: &crate::Placement, plan: &Plan, axes: &[Extent]) -> Vec<Pos> {
    let name = |a: AxisId| plan.axes[a].name.as_str();
    let of = |x: &Extent| {
        let own = placement.divides(name(x.axis));
        // a computed value can have an axis that inputs have too, but divided as the axis that it was made from
        let values = || plan.functions[FunctionId::FIRST].values.iter();
        let same = |d: &Division| d.digits == x.digits;
        let as_said = plan.axes[x.axis].division.as_ref().is_some_and(same) || values().any(|v| v.own.iter().any(|(a, d)| *a == x.axis && same(d)));
        let made = plan.axes[x.axis].division.is_some() || values().any(|v| v.own.iter().any(|(a, _)| *a == x.axis));
        if !own.is_empty() && (as_said || !made) {
            return own;
        }
        // a rename gave it another name, but it is still divided over the same devices
        let all = plan.axes.ids().filter_map(|a| Some((a, plan.axes[a].division.as_ref()?)));
        let some = plan.functions[FunctionId::FIRST].values.iter().flat_map(|v| v.own.iter().map(|(a, d)| (*a, d)));
        let all: Vec<_> = all.chain(some).collect();
        let by = |fits: &dyn Fn(&Division) -> bool| -> Vec<Pos> { all.iter().filter(|(_, d)| fits(d)).flat_map(|(a, _)| placement.divides(name(*a))).collect() };
        let same = by(&|d| d.digits == x.digits);
        // it is a part of an axis that was taken apart, or several were put together
        if same.is_empty() { by(&|d| d.digits.iter().any(|d| x.digits.contains(d))) } else { same }
    };
    axes.iter().flat_map(of).collect()
}

/// The divided axes that are taken apart or put together.
pub(super) fn regrouped(plan: &Plan, attrs: &[Attr], made: &[Shape]) -> Vec<Extent> {
    let old = match attrs {
        [Attr::Unflatten { from, .. }] => std::slice::from_ref(from),
        [Attr::Flatten { from, .. }] => from,
        _ => return vec![],
    };
    made.iter().flat_map(|s| &s.axes).filter(|x| !x.digits.is_empty() && old.contains(&plan.axes[x.axis].name)).cloned().collect()
}
