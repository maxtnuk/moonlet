//! Which lines of the placement are the reason of a mistake.

use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, DigitId, FunctionId};
use crate::plan::{Division, Plan};
use moonlet::Attr;
use moonlet_logical::Pos;
use std::collections::HashSet;

impl Plan {
    /// The lines of the placement that divide these axes.
    pub(crate) fn lines(&self, axes: &[Extent]) -> Vec<Pos> {
        let everywhere = self.axes.ids().filter_map(|a| Some((a, self.axes[a].division.as_ref()?)));
        let single = self.functions[FunctionId::FIRST].values.iter().flat_map(|v| v.own.iter().map(|(a, d)| (*a, d)));
        let changed = self.changes.iter().filter_map(|c| c.to.as_ref().map(|(a, digits)| (*a, digits, c.line)));
        let all: Vec<(AxisId, &Vec<DigitId>, Pos)> = everywhere.chain(single).map(|(a, d): (AxisId, &Division)| (a, &d.digits, d.line)).chain(changed).collect();
        let of = |x: &Extent| -> Vec<Pos> {
            if let Some(l) = self.layers.as_ref().filter(|l| l.axis == x.axis) {
                return vec![l.line];
            }
            let by = |fits: &dyn Fn(AxisId, &[DigitId]) -> bool| -> Vec<Pos> { all.iter().filter(|(a, d, _)| fits(*a, d)).map(|(_, _, line)| *line).collect() };
            // a computed value can have an axis that inputs have too, but divided as the axis that it was made from
            if all.iter().any(|(a, d, _)| *a == x.axis && **d == x.digits) {
                return by(&|a, _| a == x.axis);
            }
            // a rename gave it another name, but it is still divided over the same devices
            let same = by(&|_, d| d == x.digits);
            // it is a part of an axis that was taken apart, or several were put together
            if same.is_empty() { by(&|_, d| d.iter().any(|d| x.digits.contains(d))) } else { same }
        };
        let mut found: Vec<Pos> = axes.iter().flat_map(of).collect();
        // a line can divide several of the axes, and an axis of several inputs
        let mut seen = HashSet::new();
        found.retain(|at| seen.insert(at.byte()));
        found
    }

    /// The divided axes that are taken apart or put together.
    pub(crate) fn regrouped(&self, attrs: &[Attr], made: &[Shape]) -> Vec<Extent> {
        // a renamed axis is still one
        let Some(r) = (if let [attr] = attrs { attr.regroup() } else { None }).filter(|r| r.from.len() + r.to.len() > 2) else { return vec![] };
        made.iter().flat_map(|s| s.divided()).filter(|x| r.from.contains(&&self.axes[x.axis].name)).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, plan, shape};
    use crate::{Context, Placement};
    use moonlet::{Name, Topology};
    use test_case::test_case;

    const LINES: &str = "  node: w.h, u.h\n  node: v.k\n  chip: (a:2 · b)\n  pod: l";

    /// `w.h`, `u.h` and `v.k` are divided over the nodes, `a` and `b` over parts of the chips. No line names `t`.
    #[test_case("a", &[2], &["chip: (a:2 · b)"]; "its own line")]
    #[test_case("h", &[1], &["node: w.h, u.h"]; "the line of single inputs once, and not that of another one")]
    #[test_case("t", &[1], &["node: w.h, u.h", "node: v.k"]; "it is divided as single inputs are")]
    #[test_case("a", &[1], &["node: w.h, u.h", "node: v.k"]; "it has a line, but is divided in another way")]
    #[test_case("t", &[2, 3], &["chip: (a:2 · b)"]; "it was made of two axes")]
    #[test_case("t", &[], &[]; "it is not divided")]
    #[test_case("l", &[0], &["pod: l"]; "the layers")]
    fn lines_of_an_axis(axis: &str, digits: &[usize], want: &[&str]) {
        let text = format!("place f on G:\n{LINES}\n");
        let topology = "level chip device\nlevel node = chip × 8  nvswitch bw=900\nlevel pod = node × 2  ib bw=50\nlevel all = pod × 2  ib bw=50\n";
        let cx = Context::new(Placement::parse(&text).unwrap(), Topology::parse("G", topology).unwrap());
        let p = plan(&cx, "g(x, s):\n  return x * s\n\nf(x : {t:8, a:2, b:4}, w : {h:8}, u : {h}, v : {k:8}, s : {l:2, t}):\n  return repeat g over l (x ; s)\n");
        let found: Vec<String> = p.lines(&[extent(&p, axis, digits, None)]).iter().map(|at| at.line(&text).unwrap().1).collect();
        assert_eq!(found, want);
    }

    #[test]
    fn only_divided_axes_are_moved() {
        let p = plan(&context(1, 2, "  chip: t"), "f(x : {t:8, a:2}):\n  return x\n");
        let name = |a: &str| Name::new(a).unwrap();
        let x = shape(vec![extent(&p, "t", &[0], None), extent(&p, "a", &[], None)]);
        let both = [Attr::Flatten { from: vec![name("t"), name("a")], to: name("k") }];
        assert_eq!(p.regrouped(&both, std::slice::from_ref(&x)), [x.axes[0].clone()]);
        assert_eq!(p.regrouped(&[Attr::Unflatten { from: name("a"), to: vec![] }], std::slice::from_ref(&x)), []);
        assert_eq!(p.regrouped(&[Attr::Axis(name("t"))], &[x]), []);
    }
}
