//! `unflatten` and `flatten`: the cells of several axes, and those of the one axis that they are together.

use super::Plan;
use crate::PlanError;
use moonlet::ops::Attr;
use moonlet::{Name, Type};
use moonlet_runtime::Compute;

impl Plan<2> {
    /// The loops go over the several axes. Where the single axis is, its cells are as far apart as if the others stood in its place,
    /// so it makes no difference where the other value has them.
    pub fn regrouped(c: &Compute) -> Result<Plan<2>, PlanError> {
        let (x, y) = (Plan::read(c, 0)?, Plan::held(c, c.out)?);
        let read = &c.inputs.first().expect("operand 0 has just been read").ty;
        match c.op.attr("")? {
            Attr::Unflatten { from, to } => {
                let several: Vec<&Name> = to.iter().map(|(n, _)| n).collect();
                Plan::new([x.replaced(from, &several, &y, c.out)?, y], &[])
            }
            Attr::Flatten { from, to } => {
                let several: Vec<&Name> = from.iter().collect();
                let y = y.replaced(to, &several, &x, read)?;
                Plan::new([x, y], &[])
            }
            a => Err(PlanError::NoRegrouping { attribute: a.to_string() }),
        }
    }
}

impl Plan<1> {
    /// `several` of `other` take the place of `single`. An error if they are not the same cells. `ty` is the type of `other`.
    fn replaced(mut self, single: &Name, several: &[&Name], other: &Plan<1>, ty: &Type) -> Result<Plan<1>, PlanError> {
        let at = self.0.iter().position(|a| a.name == *single).ok_or_else(|| PlanError::NoSuchAxis { axis: single.clone() })?;
        let (mut first, mut cells, mut count, mut parts) = (0, 1, 1, vec![]);
        for name in several {
            let a = other.having(name)?;
            let whole = ty.axes.iter().find(|a| a.name == **name).and_then(|a| a.size.cells()).ok_or_else(|| PlanError::NoSize { axis: (*name).clone() })?;
            first = first * whole + a.cells.start;
            cells *= a.cells.len();
            count *= a.count;
            parts.push(a.clone());
        }
        let a = &self.0[at];
        if a.cells != (first..first + cells) || a.count != count {
            return Err(PlanError::OtherCells { axis: single.clone(), cells: a.cells.clone(), several: several.iter().map(|n| (*n).clone()).collect() });
        }
        self.0.splice(at..=at, parts);
        Ok(self.row_major())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Name;
    use test_case::test_case;

    /// `c` of `{c:6, k:4}` as the axes `a` and `b` of `ty`, of which only some cells are here. Each axis as its count and its step: neighbours
    /// along `c` are 4 cells apart, so those along `b` are too, and those along `a` are 3 times as far apart.
    #[test_case("{a:2, b:3} f64", [0..2, 0..3], 0..6 => "a 2 12, b 3 4, k 4 1"; "all cells")]
    #[test_case("{b:3, a:2} f64", [0..3, 0..2], 0..6 => "a 2 12, b 3 4, k 4 1"; "another order in the other value")]
    #[test_case("{a:2, b:3} f64", [1..2, 0..3], 3..6 => "a 1 12, b 3 4, k 4 1"; "the second half")]
    #[test_case("{a:2, b:3} f64", [1..2, 1..2], 4..5 => "a 1 4, b 1 4, k 4 1"; "one cell")]
    #[test_case("{a:2, b:3} f64", [0..2, 1..2], 2..4 => "this device has the cells 2..4 of `c`, which are not the cells that it has of a, b"; "1 and 4 are no neighbours")]
    fn an_axis_as_several(ty: &str, other: [std::ops::Range<usize>; 2], single: std::ops::Range<usize>) -> String {
        let ty: Type = ty.parse().unwrap();
        let name = |n: &str| Name::new(n).unwrap();
        let of = |all: Vec<(Name, std::ops::Range<usize>)>| Plan(all.into_iter().map(|(name, cells)| crate::loops::Loop { name, count: cells.len(), cells, step: [0] }).collect()).row_major();
        let other = of(ty.axes.iter().map(|a| a.name.clone()).zip(other).collect());
        let made = of(vec![(name("c"), single), (name("k"), 0..4)]).replaced(&name("c"), &[&name("a"), &name("b")], &other, &ty);
        made.map_or_else(|e| e.to_string(), |p| p.0.iter().map(|l| format!("{} {} {}", l.name, l.count, l.step[0])).collect::<Vec<_>>().join(", "))
    }
}
