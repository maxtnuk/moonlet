//! The groups of devices that have their own layers.

use crate::passes::divided::Extent;
use crate::placement::plan::{Layers, Plan};
use crate::table::{AxisId, DigitId, LevelId};
use moonlet::Coord;
use moonlet_logical::flat;

impl Plan {
    pub(crate) fn divides_layers(&self, axis: AxisId) -> bool {
        self.layers.as_ref().is_some_and(|l| l.axis == axis)
    }

    /// The layer that a step was written out for, if the layers of this axis are divided.
    pub(crate) fn layer(&self, s: &flat::Step) -> Option<usize> {
        let axis = &self.axes[self.layers.as_ref()?.axis].name;
        s.layers.iter().find(|(a, _)| a == axis.as_str()).map(|(_, l)| *l)
    }

    /// The number of the group of devices that computes a layer.
    pub(crate) fn group(&self, layer: usize) -> Option<usize> {
        let mut end = 0;
        self.layers.as_ref()?.blocks.iter().position(|n| {
            end += n;
            layer < end
        })
    }

    /// A group as one number for each digit that tells groups apart.
    pub(crate) fn numbers(&self, mut group: usize) -> Vec<(DigitId, usize)> {
        let digits = self.layers.iter().flat_map(|l| l.digits.iter().rev());
        let mut all: Vec<_> = digits.map(|d| {
            let n = self.digits[*d].count;
            let k = group % n;
            group /= n;
            (*d, k)
        }).collect();
        all.reverse();
        all
    }

    /// The digits in which two groups differ, and the numbers of both.
    pub(crate) fn hops(&self, from: usize, to: usize) -> Vec<(DigitId, usize, usize)> {
        self.numbers(from).into_iter().zip(self.numbers(to)).filter(|(a, b)| a.1 != b.1).map(|((d, a), (_, b))| (d, a, b)).collect()
    }

    /// The outermost level in which two groups differ. What one sends to the other goes over its link.
    pub(crate) fn crosses(&self, from: usize, to: usize) -> LevelId {
        self.digits[self.hops(from, to)[0].0].level
    }

    /// `@node:1 @chip:0` as the IR has it.
    pub(crate) fn owner(&self, group: Option<usize>) -> Vec<Coord> {
        let Some(g) = group else { return vec![] };
        self.numbers(g).into_iter().map(|(d, index)| Coord { digit: self.names(&[d]).remove(0), index }).collect()
    }

    pub(crate) fn group_name(&self, group: usize) -> String {
        let all: Vec<String> = self.owner(Some(group)).iter().map(|c| c.to_string()).collect();
        if all.is_empty() { "all devices".to_string() } else { all.join(" ") }
    }
}

impl Layers {
    /// Their axis, as one of a value.
    pub(crate) fn extent(&self) -> Extent {
        Extent { axis: self.axis, digits: self.digits.clone(), padded: None }
    }
}
