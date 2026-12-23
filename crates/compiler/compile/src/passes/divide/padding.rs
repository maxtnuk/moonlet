//! Cells that are added so that pieces are equal: which operand needs them, and whether they are known to be 0.

use super::{Divider, Work};
use crate::passes::divided::{Extent, Padded, Place, Shape, Step, Value};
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

impl<'a> Divider<'a> {
    /// How to divide without padding this axis.
    pub(super) fn without_padding(&self, axis: &Name) -> String {
        if self.plan.axes.iter().any(|a| a.name == *axis && a.bounded) {
            return format!("divide another axis, or write a number in the dim line of {axis}: with an upper bound, a divided axis is always padded");
        }
        format!("divide {axis} into pieces of equal size, or divide another axis")
    }

    /// What becomes of an axis of an operand.
    fn fate(&self, op: &Op, operand: usize, axis: AxisId) -> Option<Fate> {
        if let Kind::Compute(c) = op.kind() { Some(c.fate(op, operand, &self.plan.axes[axis].name)) } else { None }
    }

    /// A padded axis that is summed away although its added cells may not be 0, and an operand in which that is so.
    pub(super) fn not_zero(&self, op: &Op, made: &[Shape], meaning: Meaning) -> Option<(AxisId, usize)> {
        let summed = |k: usize, a: AxisId| self.fate(op, k, a) == Some(Fate::Summed);
        let padded = |k: usize| made[k].axes.iter().filter_map(move |x| Some((x.axis, k, x.padded?.zero)));
        let all: Vec<(AxisId, usize, bool)> = (0..made.len()).flat_map(padded).filter(|(a, k, _)| summed(*k, *a)).collect();
        let saved = |a: AxisId| meaning == Meaning::Product && all.iter().any(|(b, _, zero)| a == *b && *zero);
        all.iter().find(|(a, _, zero)| !zero && !saved(*a)).map(|(a, k, _)| (*a, *k))
    }

    /// Whether the cells that padding adds to an axis of the result are known to be 0.
    pub(super) fn zero(&self, op: &Op, made: &[Shape], meaning: Meaning, axis: AxisId) -> bool {
        let name = &self.plan.axes[axis].name;
        let of = |k: usize| {
            // several axes can become one, and only one of them has padding
            let stays = made[k].axes.iter().filter(|x| matches!(self.fate(op, k, x.axis), Some(Fate::Stays(to)) if to == *name));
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
    pub(super) fn too_long(&self, now: &Shape, to: &Shape) -> Option<(Extent, usize)> {
        now.paddings(to).iter().find_map(|(a, _)| {
            let x = to.axis(*a)?;
            let pieces: usize = x.digits.iter().map(|d| self.plan.digits[*d].count).product();
            let least = self.plan.axes[*a].size?.next_multiple_of(pieces);
            (x.padded?.to != least).then(|| (x.clone(), least))
        })
    }

    /// The value with the padding of `to`: itself if it has that already.
    pub(super) fn padded(&mut self, w: &mut Work<'a>, v: ValueId, to: &Shape) -> ValueId {
        if w.body.values[v].shape == *to {
            return v;
        }
        let copies: Vec<ValueId> = w.copies.iter().filter(|(x, _)| *x == v).map(|(_, y)| *y).collect();
        if let Some(y) = copies.iter().find(|y| w.body.values[**y].shape == *to) {
            return *y;
        }
        let suffix = Name::new(&format!("pad{}", copies.len() + 1));
        let makes = w.body.values.add(Value { name: w.body.values[v].name.clone(), suffix, shape: to.clone(), place: Place::default() });
        w.copies.push((v, makes));
        w.body.steps.push(Step::Pad { from: v, makes });
        makes
    }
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
