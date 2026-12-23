//! Cells that are added so that pieces are equal: which operand needs them, and how many. They are 0 in every value (SPEC 3.3).

use super::Work;
use crate::divided::{Place, Step, Value};
use crate::plan::Plan;
use crate::plan::shape::{Extent, Shape};
use crate::plan::table::ValueId;
use moonlet::Name;

/// If the pieces have padding, the one that has all of the axis needs the same padding first.
pub(super) fn pad(mut all: Vec<Shape>) -> Vec<Shape> {
    let padded: Vec<Extent> = all.iter().flat_map(|s| &s.axes).filter(|x| x.padded.is_some()).cloned().collect();
    for x in all.iter_mut().flat_map(|s| &mut s.axes).filter(|x| x.digits.is_empty() && x.padded.is_none()) {
        if let Some(how) = padded.iter().find(|y| y.axis == x.axis) {
            *x = how.clone();
        }
    }
    all
}

impl Plan {
    /// An axis that would be padded from `now` to `to`, but to more cells than the smallest number that can be divided (L3), and that number.
    /// `flatten` can make such an axis: 4 heads of 2 cells over 3 devices are 6 heads with padding, so 12 cells and not 9.
    pub(super) fn too_long(&self, now: &Shape, to: &Shape) -> Option<(Extent, usize)> {
        now.paddings(to).iter().find_map(|(a, _)| {
            let x = to.axis(*a)?;
            let pieces: usize = self.pieces(&x.digits);
            // with an upper bound, the padding is not a size but what that is a multiple of
            let least = if self.axes[*a].bounded { pieces } else { self.axes[*a].size?.next_multiple_of(pieces) };
            (x.padded? != least).then(|| (x.clone(), least))
        })
    }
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
        // a value and what was gathered of it have the same name
        let name = self.body.values[v].name.clone();
        let suffix = Name::new(&format!("pad{}", self.copies.iter().filter(|(x, _)| self.body.values[*x].name == name).count() + 1));
        let makes = self.body.values.add(Value { name, suffix, shape: to.clone(), place: Place::default() });
        self.copies.push((v, makes));
        self.body.steps.push(Step::Pad { from: v, makes });
        makes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::testing::{context, extent, plan, shape};
    use test_case::test_case;

    const PRODUCT: &str = "f(x : {t:8, h:7}, w : {h, o:4}):\n  y = x *[h] w\n  return y\n";

    /// `h` has 7 cells, so 4 chips need 8.
    fn over_h() -> Plan {
        plan(&context(1, 4, "  chip: h"), PRODUCT)
    }

    #[test]
    fn a_whole_axis_gets_the_padding_of_the_other_operand() {
        let p = over_h();
        let (piece, whole) = (extent(&p, "h", &[0], Some(8)), extent(&p, "h", &[], None));
        let all = pad(vec![shape(vec![piece.clone()]), shape(vec![whole.clone()])]);
        assert_eq!((&all[0].axes[0], &all[1].axes[0]), (&piece, &extent(&p, "h", &[0], Some(8))));
        // an axis that nothing pads, and one that is divided without padding, stay as they are
        let t = shape(vec![extent(&p, "t", &[0], None), whole]);
        assert_eq!(pad(vec![t.clone(), t.clone()]), [t.clone(), t]);
    }

    #[test_case(8, None; "the next multiple of 4")]
    #[test_case(12, Some(8); "more than that")]
    fn how_far_an_axis_can_be_padded(to: usize, want: Option<usize>) {
        let p = over_h();
        let (now, to) = (shape(vec![extent(&p, "h", &[], None)]), shape(vec![extent(&p, "h", &[0], Some(to))]));
        assert_eq!(p.too_long(&now, &to).map(|(_, least)| least), want);
        // what is padded already is not padded again
        assert_eq!(p.too_long(&to, &to), None);
    }

    /// `padded` is the number of pieces, whatever the size will be.
    #[test]
    fn an_upper_bound_is_padded_for_every_size() {
        let p = plan(&context(1, 4, "  chip: x.h"), "dim h: ..10\nf(x : {h}, w : {h}):\n  return x + w\n");
        let (now, to) = (shape(vec![extent(&p, "h", &[], None)]), shape(vec![extent(&p, "h", &[0], Some(4))]));
        assert_eq!(p.too_long(&now, &to), None);
    }

    #[test]
    fn copies_are_made_once() {
        let p = over_h();
        let model = crate::passes::testing::flat(PRODUCT);
        let mut w = Work::new(&model.functions[0], Default::default());
        let whole = shape(vec![extent(&p, "h", &[], None)]);
        let v = w.body.values.add(Value { name: Name::new("w").unwrap(), suffix: None, shape: whole.clone(), place: Place::default() });
        assert_eq!(w.padded(v, &whole), v);
        assert!(w.body.steps.is_empty());
        let (a, b) = (shape(vec![extent(&p, "h", &[0], Some(8))]), shape(vec![extent(&p, "h", &[0], Some(12))]));
        let copy = w.padded(v, &a);
        assert_eq!(w.padded(v, &a), copy);
        let other = w.padded(v, &b);
        let suffix = |v: ValueId| w.body.values[v].suffix.as_ref().unwrap().to_string();
        assert_eq!((suffix(copy), suffix(other)), ("pad1".to_string(), "pad2".to_string()));
        assert_eq!(w.body.steps, [Step::Pad { from: v, makes: copy }, Step::Pad { from: v, makes: other }]);
    }
}
