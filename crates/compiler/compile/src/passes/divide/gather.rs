//! What is gathered in the middle of a program: an axis that is divided, but not in a way that an instruction can read.
//!
//! The placement `chip: tok` divides `q` and `k`, and each score needs a row of `q` and all rows of `k`. Before:
//!
//! ```text
//! q[tok/chip, d]   k[src/chip, d]     s = q ·[d] k is not possible: chip would divide two axes of s
//! ```
//!
//! After:
//!
//! ```text
//! k.whole1 : {src:8, d:4} f32 ^
//! s        : {tok:8/chip, src:8} f32
//!     matmul q[tok/chip, d], k.whole1[src, d] contract=d
//! ```
//!
//! The rule: gather one operand if that is enough, and as little as makes the instruction possible, counted in the bytes that a
//! device has of it after that. So an axis that has to be whole is gathered, and of two operands that do not fit each other it
//! is the smaller one. If they have the same size, it is the right one. It is always all of an axis. Nothing is divided again.

use super::Work;
use crate::divided::{Gathering, Place, Step, Value};
use crate::error::LinkError;
use crate::plan::Plan;
use crate::plan::links::Links;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::{AxisId, DigitId, ValueId};
use moonlet::Name;
use std::cmp::Reverse;

impl Plan {
    /// The axes of each operand to gather, so that `fits` is true of what the devices have then. `None` if nothing helps.
    ///
    /// This looks at every set of divided axes. There are few: a digit divides only one axis of an operand.
    pub(super) fn least(&self, operands: &[Shape], fits: impl Fn(&[Shape]) -> bool) -> Option<Vec<Vec<AxisId>>> {
        let divided: Vec<(usize, AxisId)> = operands.iter().enumerate().flat_map(|(k, s)| s.divided().map(move |x| (k, x.axis))).collect();
        let axes = |set: u64| -> Vec<Vec<AxisId>> {
            let of = |k: usize| divided.iter().enumerate().filter(|(n, (o, _))| set >> n & 1 == 1 && *o == k).map(|(_, (_, a))| *a).collect();
            (0..operands.len()).map(of).collect()
        };
        let after = |axes: &[Vec<AxisId>]| -> Vec<Shape> { operands.iter().zip(axes).map(|(s, a)| s.whole(a)).collect() };
        // how many operands, and what a device has of them
        let cost = |set: u64| -> (usize, u64) {
            let axes = axes(set);
            after(&axes).iter().zip(&axes).filter(|(_, a)| !a.is_empty()).fold((0, 0), |(n, held), (s, _)| (n + 1, held.saturating_add(self.bytes(s))))
        };
        let mut sets: Vec<u64> = (1..1u64 << divided.len()).collect();
        // operands to the right have the higher bits
        sets.sort_by_cached_key(|s| (cost(*s), s.count_ones(), Reverse(*s)));
        sets.into_iter().map(axes).find(|a| fits(&after(a)))
    }

    /// How a device that has `had` gets all of some axes, or a larger piece: of the digits that divide an axis, the first ones stay.
    pub(super) fn gathering(&self, links: &Links, had: &Shape, to: &Shape) -> Result<Gathering, LinkError> {
        let of = || had.axes.iter().zip(&to.axes);
        let pieces: Vec<(AxisId, Vec<DigitId>)> = of().filter(|(x, y)| x.digits.len() > y.digits.len()).map(|(x, y)| (x.axis, x.digits[y.digits.len()..].to_vec())).collect();
        let mut trimmed: Vec<AxisId> = of().filter(|(x, y)| x.padded.is_some() && y.padded.is_none()).map(|(x, _)| x.axis).collect();
        // each is removed by itself, and any order gives the same values
        trimmed.sort_by(|a, b| self.axes[*a].name.as_str().cmp(self.axes[*b].name.as_str()));
        Ok(Gathering { levels: links.gathering(self, &pieces)?, trimmed })
    }
}

impl Shape {
    /// The same with all of these axes, without padding.
    pub(super) fn whole(&self, axes: &[AxisId]) -> Shape {
        let axis = |x: &Extent| if axes.contains(&x.axis) { Extent { axis: x.axis, digits: vec![], padded: None } } else { x.clone() };
        Shape { axes: self.axes.iter().map(axis).collect(), partial: self.partial.clone(), elem: self.elem.clone() }
    }
}

impl Work<'_> {
    /// The value with more of some axes. It is gathered once, however many steps read it. `asked`: the change of the plan that says so.
    pub(super) fn gathered(&mut self, v: ValueId, shape: Shape, how: Gathering, asked: Option<usize>) -> ValueId {
        let copies: Vec<ValueId> = self.wholes.iter().filter(|(x, _)| *x == v).map(|(_, y)| *y).collect();
        if let Some(y) = copies.iter().find(|y| self.body.values[**y].shape == shape) {
            return *y;
        }
        let name = self.body.values[v].name.clone();
        let suffix = Name::new(&format!("whole{}", self.wholes.iter().filter(|(x, _)| self.body.values[*x].name == name).count() + 1));
        let makes = self.body.values.add(Value { name, suffix, shape, place: Place::default() });
        self.wholes.push((v, makes));
        self.body.steps.push(Step::Gather { from: v, makes, how, asked });
        makes
    }

    /// Whether only the devices with some of the layers have a value, because it is a part of a layer or is computed from one.
    pub(super) fn comes_from_layers(&self, plan: &Plan, v: ValueId) -> bool {
        // all devices load an input that all layers read
        let Some(k) = self.body.steps.iter().position(|s| s.makes().contains(&v)) else { return false };
        let from = |v: &ValueId| self.comes_from_layers(plan, *v);
        match &self.body.steps[k] {
            Step::Repeat(r) => plan.divides_layers(r.axis) || r.first.iter().any(from) || r.others.iter().any(|a| from(&a.value())),
            Step::Pad { from: v, .. } | Step::Gather { from: v, .. } => from(v),
            Step::Compute { reads, .. } => plan.layer(&self.function.steps[self.body.origins[k]]).is_some() || reads.iter().any(from),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, flat, plan, shape};
    use test_case::test_case;

    const MODEL: &str = "f(x : {t:8, h:4}, y : {u:8, h}, z : {k:4, h}):\n  return x *[h] z\n";

    /// `node` is digit 0 and `chip` is digit 1. An operand is a list of axes and what divides them.
    fn chosen(operands: &[&[(&str, &[usize])]], fits: impl Fn(&[Shape]) -> bool) -> Option<Vec<Vec<String>>> {
        let p = plan(&context(2, 4, "  chip: t"), MODEL);
        let all: Vec<Shape> = operands.iter().map(|axes| shape(axes.iter().map(|(a, d)| extent(&p, a, d, None)).collect())).collect();
        let names = |axes: Vec<AxisId>| axes.into_iter().map(|a| p.axes[a].name.to_string()).collect();
        p.least(&all, fits).map(|all| all.into_iter().map(names).collect())
    }

    /// No digit divides axes of both.
    fn apart(all: &[Shape]) -> bool {
        let digits = |s: &Shape| s.divided().flat_map(|x| x.digits.clone()).collect::<Vec<_>>();
        !digits(&all[0]).iter().any(|d| digits(&all[1]).contains(d))
    }

    #[test_case(&[("t", &[1]), ("h", &[])], &[("u", &[1]), ("h", &[])], &[&[], &["u"]]; "of the same size: the right one")]
    #[test_case(&[("k", &[1]), ("h", &[])], &[("u", &[1]), ("h", &[])], &[&["k"], &[]]; "the smaller one is on the left")]
    #[test_case(&[("t", &[1]), ("h", &[])], &[("k", &[1]), ("h", &[])], &[&[], &["k"]]; "the smaller one is on the right")]
    #[test_case(&[("t", &[1]), ("h", &[0])], &[("u", &[1]), ("h", &[])], &[&["t"], &[]]; "what a device has counts and not the whole value")]
    #[test_case(&[("t", &[1]), ("h", &[])], &[("u", &[0, 1]), ("h", &[])], &[&[], &["u"]]; "always all of an axis")]
    #[test_case(&[("t", &[0]), ("h", &[1])], &[("u", &[0]), ("k", &[1])], &[&[], &["u", "k"]]; "two axes of one operand and not one of each")]
    fn two_operands(left: &[(&str, &[usize])], right: &[(&str, &[usize])], want: &[&[&str]]) {
        assert_eq!(chosen(&[left, right], apart).unwrap(), want);
    }

    #[test]
    fn no_more_than_needed() {
        let x: &[(&str, &[usize])] = &[("t", &[0]), ("h", &[1])];
        let whole = |k: usize| move |s: &[Shape]| s[0].axes[k].digits.is_empty();
        assert_eq!(chosen(&[x], whole(1)).unwrap(), [["h"]]);
        assert_eq!(chosen(&[x], whole(0)).unwrap(), [["t"]]);
        // gathering does not help, and there is nothing to gather
        assert_eq!(chosen(&[x], |_| false), None);
        assert_eq!(chosen(&[&[("t", &[])]], |_| true), None);
    }

    #[test]
    fn padding_is_removed() {
        let cx = context(2, 4, "  node,chip: h");
        let p = plan(&cx, "f(x : {t:8, h:7}):\n  return x\n");
        let links = Links::of(&cx.topology, &p).unwrap();
        let x = shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[0, 1], Some(8))]);
        let h = x.axes[1].axis;
        let how = p.gathering(&links, &x, &x.whole(&[h])).unwrap();
        let levels: Vec<&str> = how.levels.iter().map(|(l, _)| p.levels[*l].name.as_str()).collect();
        assert_eq!((levels, how.trimmed), (vec!["chip", "node"], vec![h]));
        assert_eq!(x.whole(&[h]), shape(vec![extent(&p, "t", &[], None), extent(&p, "h", &[], None)]));
        // another axis stays as it is
        assert_eq!(p.gathering(&links, &x, &x.whole(&[x.axes[0].axis])).unwrap(), Gathering::default());
    }

    /// And a value and its copies never have the same name, with padding or without.
    #[test]
    fn a_value_is_gathered_once() {
        let p = plan(&context(2, 4, "  node: t\n  chip: h"), MODEL);
        let model = flat(MODEL);
        let mut w = Work::new(&model.functions[0], Default::default());
        let x = shape(vec![extent(&p, "t", &[0], None), extent(&p, "h", &[1], None)]);
        let (t, h) = (x.axes[0].axis, x.axes[1].axis);
        let v = w.body.values.add(Value { name: Name::new("x").unwrap(), suffix: None, shape: x.clone(), place: Place::default() });
        let mut whole = |a| w.gathered(v, x.whole(&[a]), Gathering::default(), None);
        let one = whole(h);
        assert_eq!(whole(h), one);
        let other = whole(t);
        assert_eq!(w.body.steps.len(), 2);
        let padded = [v, one].map(|v| {
            let mut to = w.body.values[v].shape.clone();
            to.axes[0].padded = Some(16);
            w.padded(v, &to)
        });
        let suffix = |v: ValueId| w.body.values[v].suffix.as_ref().unwrap().to_string();
        assert_eq!([one, other, padded[0], padded[1]].map(suffix), ["whole1", "whole2", "pad1", "pad2"]);
    }
}
