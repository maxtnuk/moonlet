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
pub(crate) fn regrouped(plan: &Plan, attrs: &[Attr], made: &[Shape]) -> Vec<Extent> {
    // a renamed axis is still one
    let Some(r) = (if let [attr] = attrs { attr.regroup() } else { None }).filter(|r| r.from.len() + r.to.len() > 2) else { return vec![] };
    made.iter().flat_map(|s| s.divided()).filter(|x| r.from.contains(&&plan.axes[x.axis].name)).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, extent, plan, shape};
    use moonlet::Name;
    use test_case::test_case;

    const LINES: &str = "  node: w.h\n  node: v.k\n  chip: (a:2 · b)";

    /// `w.h` and `v.k` are divided over the nodes, `a` and `b` over parts of the chips. No line names `t`.
    #[test_case("a", &[1], &["a"]; "its own line")]
    #[test_case("h", &[0], &["h"]; "the line of a single input, and not that of another one")]
    #[test_case("t", &[0], &["h", "k"]; "it is divided as single inputs are")]
    #[test_case("t", &[1], &["a"]; "it is divided as another axis, so it comes from there")]
    #[test_case("t", &[1, 2], &["a", "b"]; "it was made of two axes")]
    #[test_case("t", &[], &[]; "it is not divided")]
    fn lines_of_an_axis(axis: &str, digits: &[usize], want: &[&str]) {
        let cx = context(2, 8, LINES);
        let p = plan(&cx, "f(x : {t:8, a:2, b:4}, w : {h:8}, v : {k:8}):\n  return x\n");
        let text = format!("place f on G:\n{LINES}\n");
        let found: Vec<String> = lines(&cx.placement, &p, &[extent(&p, axis, digits, None)]).iter().map(|at| text[at.byte().unwrap()..].chars().take_while(|c| c.is_alphanumeric()).collect()).collect();
        assert_eq!(found, want);
    }

    #[test]
    fn only_divided_axes_are_moved() {
        let p = plan(&context(1, 2, "  chip: t"), "f(x : {t:8, a:2}):\n  return x\n");
        let name = |a: &str| Name::new(a).unwrap();
        let x = shape(vec![extent(&p, "t", &[0], None), extent(&p, "a", &[], None)]);
        let both = [Attr::Flatten { from: vec![name("t"), name("a")], to: name("k") }];
        assert_eq!(regrouped(&p, &both, std::slice::from_ref(&x)), [x.axes[0].clone()]);
        assert_eq!(regrouped(&p, &[Attr::Unflatten { from: name("a"), to: vec![] }], std::slice::from_ref(&x)), []);
        assert_eq!(regrouped(&p, &[Attr::Axis(name("t"))], &[x]), []);
    }
}
