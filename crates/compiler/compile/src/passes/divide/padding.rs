//! Cells that are added so that pieces are equal: which operand needs them, and whether they are known to be 0.

use super::Work;
use crate::passes::divided::{Extent, Padded, Place, Shape, Step, Value};
use crate::placement::plan::Plan;
use crate::table::{AxisId, ValueId};
use moonlet::ops::{Fate, Kind};
use moonlet::{Name, Op};

/// What is known of the cells that padding adds, from what the logical language says that a computation does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Meaning {
    /// 0 if one of the factors is 0.
    Product,
    /// 0 if both are 0.
    Sum,
    /// The cells of the first operand, in another place.
    Moved,
    /// An instruction can write anything there.
    Any,
}

/// If the pieces have padding, the one that has all of the axis needs the same padding first.
pub(super) fn pad(mut all: Vec<Shape>) -> Vec<Shape> {
    let padded: Vec<Extent> = all.iter().flat_map(|s| &s.axes).filter(|x| x.padded.is_some()).cloned().collect();
    for x in all.iter_mut().flat_map(|s| &mut s.axes).filter(|x| x.digits.is_empty() && x.padded.is_none()) {
        if let Some(how) = padded.iter().find(|y| y.axis == x.axis) {
            *x = Extent { padded: how.padded.map(|p| Padded { zero: true, ..p }), ..how.clone() };
        }
    }
    all
}

/// What becomes of an axis of an operand.
fn fate(plan: &Plan, op: &Op, operand: usize, axis: AxisId) -> Option<Fate> {
    if let Kind::Compute(c) = op.kind() { Some(c.fate(op, operand, &plan.axes[axis].name)) } else { None }
}

/// A padded axis that is summed away although its added cells may not be 0, and an operand in which that is so.
pub(super) fn not_zero(plan: &Plan, op: &Op, made: &[Shape], meaning: Meaning) -> Option<(AxisId, usize)> {
    let summed = |k: usize, a: AxisId| fate(plan, op, k, a) == Some(Fate::Summed);
    let padded = |k: usize| made[k].axes.iter().filter_map(move |x| Some((x.axis, k, x.padded?.zero)));
    let all: Vec<(AxisId, usize, bool)> = (0..made.len()).flat_map(padded).filter(|(a, k, _)| summed(*k, *a)).collect();
    let saved = |a: AxisId| meaning == Meaning::Product && all.iter().any(|(b, _, zero)| a == *b && *zero);
    all.iter().find(|(a, _, zero)| !zero && !saved(*a)).map(|(a, k, _)| (*a, *k))
}

/// Whether the cells that padding adds to an axis of the result are known to be 0.
pub(super) fn zero(plan: &Plan, op: &Op, made: &[Shape], meaning: Meaning, axis: AxisId) -> bool {
    let name = &plan.axes[axis].name;
    let of = |k: usize| {
        // several axes can become one, and only one of them has padding
        let stays = made[k].axes.iter().filter(|x| matches!(fate(plan, op, k, x.axis), Some(Fate::Stays(to)) if to == *name));
        let x = stays.max_by_key(|x| x.padded.is_some())?;
        Some(x.padded.is_some_and(|p| p.zero))
    };
    match meaning {
        Meaning::Product => (0..made.len()).any(|k| of(k) == Some(true)),
        Meaning::Sum => (0..made.len()).all(|k| of(k) == Some(true)),
        Meaning::Moved => of(0) == Some(true),
        Meaning::Any => false,
    }
}

/// An axis that would be padded from `now` to `to`, but to more cells than the smallest number that can be divided (L3), and that number.
/// `flatten` can make such an axis: 4 heads of 2 cells over 3 devices are 6 heads with padding, so 12 cells and not 9.
pub(super) fn too_long(plan: &Plan, now: &Shape, to: &Shape) -> Option<(Extent, usize)> {
    now.paddings(to).iter().find_map(|(a, _)| {
        let x = to.axis(*a)?;
        let pieces: usize = plan.pieces(&x.digits);
        let least = plan.axes[*a].size?.next_multiple_of(pieces);
        (x.padded?.to != least).then(|| (x.clone(), least))
    })
}

impl Work<'_> {
    /// The value with the padding of `to`: itself if it has that already, or a copy, which is made once.
    pub(super) fn padded(&mut self, v: ValueId, to: &Shape) -> ValueId {
        if self.body.values[v].shape == *to {
            return v;
        }
        let copies: Vec<ValueId> = self.copies.iter().filter(|(x, _)| *x == v).map(|(_, y)| *y).collect();
        if let Some(y) = copies.iter().find(|y| self.body.values[**y].shape == *to) {
            return *y;
        }
        let suffix = Name::new(&format!("pad{}", copies.len() + 1));
        let makes = self.body.values.add(Value { name: self.body.values[v].name.clone(), suffix, shape: to.clone(), place: Place::default() });
        self.copies.push((v, makes));
        self.body.steps.push(Step::Pad { from: v, makes });
        makes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, extent, plan, shape};
    use moonlet::ops::Instructions;
    use moonlet::Attr;
    use test_case::test_case;

    const PRODUCT: &str = "f(x : {t:8, h:7}, w : {h, o:4}):\n  y = x *[h] w\n  return y\n";

    /// `h` has 7 cells, so 4 chips need 8.
    fn over_h() -> Plan {
        plan(&context(1, 4, "  chip: h"), PRODUCT)
    }

    fn op(p: &Plan, name: &str, made: &[Shape], attrs: Vec<Attr>) -> Op {
        let x = made.iter().map(|s| p.operand(&Name::new("x").unwrap(), s)).collect();
        Op::of(Instructions::standard().find(name).unwrap(), x, attrs).unwrap()
    }

    #[test]
    fn a_whole_axis_gets_the_padding_of_the_other_operand() {
        let p = over_h();
        let (piece, whole) = (extent(&p, "h", &[0], Some((8, false))), extent(&p, "h", &[], None));
        // the cells that are added now are 0, whatever is in those of the other one
        let all = pad(vec![shape(vec![piece.clone()]), shape(vec![whole.clone()])]);
        assert_eq!((&all[0].axes[0], &all[1].axes[0]), (&piece, &extent(&p, "h", &[0], Some((8, true)))));
        // an axis that nothing pads, and one that is divided without padding, stay as they are
        let t = shape(vec![extent(&p, "t", &[0], None), whole]);
        assert_eq!(pad(vec![t.clone(), t.clone()]), [t.clone(), t]);
    }

    #[test_case(Meaning::Product, true, false, None; "one factor is 0")]
    #[test_case(Meaning::Product, false, false, Some(0); "no factor is known to be 0")]
    #[test_case(Meaning::Any, false, true, Some(0); "0 in one operand says nothing if it is no product")]
    #[test_case(Meaning::Any, true, true, None; "0 in all operands")]
    fn sums_over_padding(meaning: Meaning, x: bool, w: bool, want: Option<usize>) {
        let p = over_h();
        let made = [shape(vec![extent(&p, "h", &[0], Some((8, x)))]), shape(vec![extent(&p, "h", &[0], Some((8, w)))])];
        let matmul = op(&p, "matmul", &made, vec![Attr::Axes(vec![Name::new("h").unwrap()])]);
        assert_eq!(not_zero(&p, &matmul, &made, meaning).map(|(_, k)| k), want);
        // an axis that stays in the result is not added up
        let mul = op(&p, "mul", &made, vec![]);
        assert_eq!(not_zero(&p, &mul, &made, meaning), None);
    }

    #[test_case(Meaning::Product, true, false, true; "product with one 0")]
    #[test_case(Meaning::Product, false, false, false; "product")]
    #[test_case(Meaning::Sum, true, true, true; "sum of 0 and 0")]
    #[test_case(Meaning::Sum, true, false, false; "sum with one 0")]
    #[test_case(Meaning::Moved, true, false, true; "only the first operand is moved")]
    #[test_case(Meaning::Moved, false, true, false; "moved")]
    #[test_case(Meaning::Any, true, true, false; "any instruction")]
    fn what_is_known_of_the_result(meaning: Meaning, x: bool, w: bool, want: bool) {
        let p = over_h();
        let made = [shape(vec![extent(&p, "h", &[0], Some((8, x)))]), shape(vec![extent(&p, "h", &[0], Some((8, w)))])];
        assert_eq!(zero(&p, &op(&p, "mul", &made, vec![]), &made, meaning, made[0].axes[0].axis), want);
    }

    #[test_case(8, None; "the next multiple of 4")]
    #[test_case(12, Some(8); "more than that")]
    fn how_far_an_axis_can_be_padded(to: usize, want: Option<usize>) {
        let p = over_h();
        let (now, to) = (shape(vec![extent(&p, "h", &[], None)]), shape(vec![extent(&p, "h", &[0], Some((to, true)))]));
        assert_eq!(too_long(&p, &now, &to).map(|(_, least)| least), want);
        // what is padded already is not padded again
        assert_eq!(too_long(&p, &to, &to), None);
    }

    #[test]
    fn copies_are_made_once() {
        let p = over_h();
        let model = crate::testing::flat(PRODUCT);
        let mut w = Work::new(&model.functions[0], Default::default());
        let whole = shape(vec![extent(&p, "h", &[], None)]);
        let v = w.body.values.add(Value { name: Name::new("w").unwrap(), suffix: None, shape: whole.clone(), place: Place::default() });
        assert_eq!(w.padded(v, &whole), v);
        assert!(w.body.steps.is_empty());
        let (a, b) = (shape(vec![extent(&p, "h", &[0], Some((8, true)))]), shape(vec![extent(&p, "h", &[0], Some((12, true)))]));
        let copy = w.padded(v, &a);
        assert_eq!(w.padded(v, &a), copy);
        let other = w.padded(v, &b);
        let suffix = |v: ValueId| w.body.values[v].suffix.as_ref().unwrap().to_string();
        assert_eq!((suffix(copy), suffix(other)), ("pad1".to_string(), "pad2".to_string()));
        assert_eq!(w.body.steps, [Step::Pad { from: v, makes: copy }, Step::Pad { from: v, makes: other }]);
    }
}
