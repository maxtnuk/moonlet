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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{context, flat, plan};
    use test_case::test_case;

    fn layers(lines: &str) -> Plan {
        plan(&context(2, 3, lines), "g(x, w):\n  return x * w\n\nf(x : {t:8}, w : {layer:7, t}):\n  return repeat g over layer (x ; w)\n")
    }

    #[test_case("  node: layer (1·6)", &[0, 1, 1, 1, 1, 1, 1]; "blocks of the placement")]
    #[test_case("  node,chip: layer", &[0, 1, 2, 3, 4, 4, 5]; "two levels")]
    fn the_group_of_a_layer(lines: &str, want: &[usize]) {
        let p = layers(lines);
        assert_eq!((0..7).map(|l| p.group(l).unwrap()).collect::<Vec<_>>(), want);
        assert_eq!(p.group(7), None);
        let divided: Vec<&str> = p.axes.ids().filter(|a| p.divides_layers(*a)).map(|a| p.axes[a].name.as_str()).collect();
        assert_eq!(divided, ["layer"]);
    }

    #[test]
    fn groups_over_two_levels() {
        let p = layers("  node,chip: layer");
        let numbers = |g: usize| p.numbers(g).into_iter().map(|(_, k)| k).collect::<Vec<_>>();
        assert_eq!((numbers(0), numbers(2), numbers(3)), (vec![0, 0], vec![0, 2], vec![1, 0]));
        assert_eq!(p.group_name(5), "@node:1 @chip:2".replace('@', ""));
        // from chip to chip, and from node to node where the chip differs too
        let hops = |a: usize, b: usize| p.hops(a, b).into_iter().map(|(_, x, y)| (x, y)).collect::<Vec<_>>();
        assert_eq!((hops(0, 1), hops(2, 3), hops(4, 4)), (vec![(0, 1)], vec![(0, 1), (2, 0)], vec![]));
        let crosses = |a: usize, b: usize| p.levels[p.crosses(a, b)].name.to_string();
        assert_eq!((crosses(0, 1), crosses(2, 3)), ("chip".to_string(), "node".to_string()));
    }

    #[test]
    fn layers_that_are_not_divided() {
        let p = layers("  chip: t");
        assert_eq!((p.group(0), p.owner(None), p.group_name(0)), (None, vec![], "all devices".to_string()));
        assert!(p.axes.ids().all(|a| !p.divides_layers(a)));
    }

    /// Only the axis that the placement divides says where a step is.
    #[test]
    fn steps_of_a_layer() {
        let text = "g(x, y, w):\n  return x * w, y + w\n\nf(x : {t:8}, w : {layer:7, t}):\n  a, b = repeat g over layer (x, x ; w)\n  return a + b\n";
        let model = flat(text);
        let all: Vec<_> = model.functions.last().unwrap().steps.iter().map(|s| s.layers.first().map(|(_, l)| *l)).collect();
        assert!(all.contains(&Some(6)) && all.contains(&None), "{all:?}");
        for (lines, divided) in [("  node: layer", true), ("  chip: t", false)] {
            let p = plan(&context(2, 3, lines), text);
            let found: Vec<_> = model.functions.last().unwrap().steps.iter().map(|s| p.layer(s)).collect();
            assert_eq!(found, if divided { all.clone() } else { vec![None; all.len()] });
        }
    }
}
