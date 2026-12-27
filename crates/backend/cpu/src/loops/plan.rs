//! Which cells a device computes with: loops over axes that are found by their names, not by their places. The loops of one array alone,
//! a `Plan<1>`, say which cells of it this device has.

use crate::PlanError;
use moonlet::{Name, Size, Type};
use moonlet_runtime::Compute;
use std::ops::Range;

/// A loop over one axis, for `N` arrays at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop<const N: usize> {
    pub name: Name,
    /// The cells of the whole axis that are here, padding included.
    pub cells: Range<usize>,
    /// How many of them are not padding. They come first.
    pub count: usize,
    /// How far apart neighbouring cells are in each array. 0 if it does not have the axis: then the same cell is used again.
    pub step: [usize; N],
}

/// The loops of an instruction, outermost first. The last array is the result.
///
/// The loops leave out padded cells. So these take part in no sum, and in the result they keep the 0 that the type promises, also
/// where the instruction would make something else of a 0, as `add` and `softmax` can.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan<const N: usize>(pub Vec<Loop<N>>);

impl<const N: usize> Plan<N> {
    /// First the axes of the first array, then those of `summed`, then the others. An error if the arrays do not have the same
    /// cells of an axis, or if the result has other axes than the operands without `summed`.
    pub(crate) fn new(arrays: [Plan<1>; N], summed: &[Name]) -> Result<Plan<N>, PlanError> {
        let result = arrays.last().expect("an instruction has a result");
        let mut order: Vec<&Name> = vec![];
        let all = || arrays.iter().flat_map(|a| &a.0);
        let first = arrays[0].0.iter().map(|a| &a.name).filter(|n| !summed.contains(n));
        for name in first.chain(summed).chain(all().map(|a| &a.name)) {
            if !order.contains(&name) {
                order.push(name);
            }
        }
        let one = |name: &Name| {
            let having: Vec<&Loop<1>> = all().filter(|a| a.name == *name).collect();
            let first = having.first().ok_or_else(|| PlanError::NoAxis { axis: name.clone() })?;
            if let Some(other) = having.iter().find(|a| (&a.cells, a.count) != (&first.cells, first.count)) {
                return Err(PlanError::Cells { axis: name.clone(), cells: [first.cells.clone(), other.cells.clone()].into() });
            }
            let (made, read) = (result.along(name).is_some(), arrays[..N - 1].iter().any(|a| a.along(name).is_some()));
            if made == summed.contains(name) || !read && N > 1 {
                return Err(PlanError::Result { axis: name.clone(), made });
            }
            Ok(Loop { name: name.clone(), cells: first.cells.clone(), count: first.count, step: std::array::from_fn(|k| arrays[k].along(name).map_or(0, |a| a.step[0])) })
        };
        order.into_iter().map(one).collect::<Result<_, _>>().map(Plan)
    }

    pub(crate) fn along(&self, name: &Name) -> Option<&Loop<N>> {
        self.0.iter().find(|l| l.name == *name)
    }

    /// Takes the loop over an axis out, for an instruction that needs all cells along the axis at once.
    pub(crate) fn take(&mut self, name: &Name) -> Result<Loop<N>, PlanError> {
        let at = self.0.iter().position(|l| l.name == *name).ok_or_else(|| PlanError::NoAxis { axis: name.clone() })?;
        Ok(self.0.remove(at))
    }

    /// `f` gets the places of the cells that belong together, one in each array.
    pub(crate) fn each(&self, mut f: impl FnMut([usize; N])) {
        self.rows(|at, n, step| (0..n).for_each(|m| f(std::array::from_fn(|k| at[k] + m * step[k]))));
    }

    /// Like [`Plan::each`], for a whole innermost loop at once: `f` gets the places of its first cells, their number, and the steps to the next ones.
    pub(crate) fn rows(&self, mut f: impl FnMut([usize; N], usize, [usize; N])) {
        match self.0.split_last() {
            Some((last, outer)) => nest(outer, [0; N], &mut |at| f(at, last.count, last.step)),
            None => f([0; N], 1, [0; N]),
        }
    }
}

fn nest<const N: usize>(loops: &[Loop<N>], mut at: [usize; N], f: &mut impl FnMut([usize; N])) {
    let Some((outer, inner)) = loops.split_first() else { return f(at) };
    for _ in 0..outer.count {
        nest(inner, at, f);
        at.iter_mut().zip(outer.step).for_each(|(a, s)| *a += s);
    }
}

impl Plan<1> {
    /// The cells that this device has of a value with the type `ty`.
    pub(crate) fn held(c: &Compute, ty: &Type) -> Result<Plan<1>, PlanError> {
        let mut all: Vec<Loop<1>> = vec![];
        for (a, cells) in ty.axes.iter().zip(c.block(ty)?) {
            let count = match a.size {
                Size::Padded { actual, .. } => actual.clamp(cells.start, cells.end) - cells.start,
                _ => cells.len(),
            };
            if all.iter().any(|b| b.name == a.name) {
                return Err(PlanError::AxisTwice { axis: a.name.clone(), ty: ty.clone().into() });
            }
            all.push(Loop { name: a.name.clone(), cells, count, step: [0] });
        }
        Ok(Plan(all).row_major())
    }

    pub(crate) fn read(c: &Compute, k: usize) -> Result<Plan<1>, PlanError> {
        let (Some(x), Some(held)) = (c.op.operands().get(k), c.inputs.get(k)) else { return Err(PlanError::NoOperand { number: k }) };
        let mut ty = held.ty.clone();
        if !x.axes.iter().map(|a| &a.name).eq(ty.axes.iter().map(|a| &a.name)) {
            return Err(PlanError::OtherAxes { value: x.value.clone(), ty: ty.into() });
        }
        c.reads(x)?; // an error if the cut is not possible
        ty.axes.iter_mut().zip(&x.axes).for_each(|(a, read)| a.split = read.split.clone());
        Plan::held(c, &ty)
    }

    /// The loop over an axis that the line names.
    pub(crate) fn having(&self, name: &Name) -> Result<&Loop<1>, PlanError> {
        self.along(name).ok_or_else(|| PlanError::NoSuchAxis { axis: name.clone() })
    }

    /// The same axes with the steps of an array that has them in this order, the last one fastest.
    pub(crate) fn row_major(mut self) -> Plan<1> {
        let mut cells = 1;
        for l in self.0.iter_mut().rev() {
            l.step = [cells];
            cells *= l.cells.len();
        }
        self
    }

    /// The place in the whole value of the cell that is at `at` in this piece.
    pub(crate) fn place(&self, at: usize) -> Vec<usize> {
        self.0.iter().map(|l| l.cells.start + at / l.step[0] % l.cells.len()).collect()
    }
}

impl Plan<2> {
    /// `new` is in the result what `old` is in the operand. The plan has all other axes, and the two loops are over these.
    pub(crate) fn exchanged(mut read: Plan<1>, old: &Name, mut made: Plan<1>, new: &Name) -> Result<(Plan<2>, Loop<1>, Loop<1>), PlanError> {
        let ends = (read.take(old)?, made.take(new)?);
        let mut both = vec![];
        for a in read.0 {
            let b = made.take(&a.name).map_err(|_| PlanError::Result { axis: a.name.clone(), made: false })?;
            if (&a.cells, a.count) != (&b.cells, b.count) {
                return Err(PlanError::Cells { axis: a.name, cells: [a.cells, b.cells].into() });
            }
            both.push(Loop { step: [a.step[0], b.step[0]], name: a.name, cells: a.cells, count: a.count });
        }
        if let Some(b) = made.0.pop() {
            return Err(PlanError::Result { axis: b.name, made: true });
        }
        Ok((Plan(both), ends.0, ends.1))
    }

    /// Whether every cell is at the same place in both arrays, and the loops go over all `cells` of the result. They do not if there is padding.
    pub fn keeps_places(&self, cells: usize) -> bool {
        self.0.iter().map(|l| l.count).product::<usize>() == cells && self.0.iter().all(|l| l.count < 2 || l.step[0] == l.step[1])
    }
}

/// The size of the whole axis, without padding, in the value that operand `k` reads.
pub(crate) fn size(c: &Compute, k: usize, axis: &Name) -> Result<usize, PlanError> {
    let held = c.inputs.get(k).ok_or(PlanError::NoOperand { number: k })?;
    let found = held.ty.axes.iter().find(|a| a.name == *axis).ok_or_else(|| PlanError::NoAxis { axis: axis.clone() })?;
    let none = || if found.size.bound().is_some() { PlanError::SizeAtStart { axis: axis.clone() } } else { PlanError::NoSize { axis: axis.clone() } };
    found.size.actual().ok_or_else(none)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet_split::DeviceProgram;
    use test_case::test_case;

    /// Padding is left out of the loops, and the cells of a result start as 0.
    #[test]
    fn padding() {
        let ty = "{t:3▹4/chip} f64";
        let text = format!("moonlet device program (provisional)\nsource fnv1a64:0000000000000000\nlevels chip × 2\n\nprogram\n  chip:ld1: load x ← ext → x : {ty}\n  chip:e1: silu x[t/chip] → y : {ty}  after(chip:ld1)\n");
        let p = DeviceProgram::parse("t", &text).unwrap();
        // chip 1 has cells 2 and 3, and only the first is no padding
        assert_eq!(Plan::held(&Compute::new(&p, &p.steps[1], 1).unwrap(), &ty.parse().unwrap()).unwrap().0[0].count, 1);
    }

    /// Axes as their names, the cells here, and how many of them are not padding.
    fn array(axes: &[(&str, usize, usize)]) -> Plan<1> {
        Plan(axes.iter().map(|(name, cells, count)| Loop { name: Name::new(name).unwrap(), cells: 0..*cells, count: *count, step: [0] }).collect()).row_major()
    }

    /// A piece that begins at cell 4 of `a`, the last cells of which are padding.
    #[test_case(0 => vec![4, 0, 0]; "the first")]
    #[test_case(5 => vec![4, 1, 2]; "the last ones are fastest")]
    #[test_case(23 => vec![7, 1, 2]; "the last")]
    fn the_cell_at_a_place(at: usize) -> Vec<usize> {
        let mut piece = array(&[("a", 4, 3), ("b", 2, 2), ("c", 3, 3)]);
        piece.0[0].cells = 4..8;
        assert_eq!(piece.0.iter().map(|l| l.step[0]).collect::<Vec<_>>(), [6, 3, 1]);
        piece.place(at)
    }

    /// `x[a, k] · w[k, b] → y`, as each loop with its steps in `x`, `w` and `y`. The summed axis is not the last one, because `b` is only in `w`.
    #[test_case(&["k"], &[("a", 2, 2), ("b", 4, 4)] => "a [3, 0, 4], k [1, 4, 0], b [0, 1, 1]"; "a product")]
    #[test_case(&["k"], &[("b", 4, 4), ("a", 2, 2)] => "a [3, 0, 1], k [1, 4, 0], b [0, 1, 2]"; "another order of the result changes only its steps")]
    #[test_case(&["k"], &[("a", 2, 2)] => "the axis `b` must be in the result"; "one is missing in the result")]
    #[test_case(&[], &[("a", 2, 2), ("b", 4, 4)] => "the axis `k` must be in the result"; "nothing is summed")]
    #[test_case(&["k"], &[("a", 2, 1), ("b", 4, 4)] => "the pieces do not fit together: the cells 0..2 and 0..2 of `a`"; "padding in only one of them")]
    fn loops_of_a_product(summed: &[&str], y: &[(&str, usize, usize)]) -> String {
        let summed: Vec<Name> = summed.iter().map(|n| Name::new(n).unwrap()).collect();
        let made = Plan::new([array(&[("a", 2, 2), ("k", 3, 3)]), array(&[("k", 3, 3), ("b", 4, 4)]), array(y)], &summed);
        made.map_or_else(|e| e.to_string(), |p| p.0.iter().map(|l| format!("{} {:?}", l.name, l.step)).collect::<Vec<_>>().join(", "))
    }

    /// `x[a] · w[b, k] → y[a, b]`: `k` is before `b`, although no array has them so.
    #[test]
    fn summed_axes_are_before_those_of_the_second_array() {
        let made = Plan::new([array(&[("a", 2, 2)]), array(&[("b", 4, 4), ("k", 3, 3)]), array(&[("a", 2, 2), ("b", 4, 4)])], &[Name::new("k").unwrap()]).unwrap();
        assert_eq!(made.0.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["a", "k", "b"]);
    }

    /// The new axis is shorter, so the steps differ.
    #[test]
    fn an_axis_in_the_place_of_another() {
        let [h, k] = ["h", "k"].map(|n| Name::new(n).unwrap());
        let (others, line, places) = Plan::exchanged(array(&[("a", 4, 3), ("h", 5, 5), ("b", 2, 2)]), &h, array(&[("b", 2, 2), ("k", 3, 3), ("a", 4, 3)]), &k).unwrap();
        assert_eq!(others.0.iter().map(|l| (l.name.as_str(), l.count, l.step)).collect::<Vec<_>>(), [("a", 3, [10, 1]), ("b", 2, [1, 12])]);
        assert_eq!(((line.count, line.step), (places.count, places.step)), ((5, [2]), (3, [4])));
    }

    #[test_case(&[("a", 4, 4), ("k", 2, 2)] => "the axis `b` must be in the result"; "one is missing")]
    #[test_case(&[("a", 4, 4), ("k", 2, 2), ("b", 2, 2), ("c", 1, 1)] => "the axis `c` must not be in the result"; "one too many")]
    #[test_case(&[("a", 4, 4), ("k", 2, 2), ("b", 3, 3)] => "the pieces do not fit together: the cells 0..2 and 0..3 of `b`"; "other cells")]
    #[test_case(&[("a", 4, 4), ("b", 2, 2)] => "no operand has the axis `k`"; "not the new one")]
    fn results_that_do_not_fit(y: &[(&str, usize, usize)]) -> String {
        let [h, k] = ["h", "k"].map(|n| Name::new(n).unwrap());
        Plan::exchanged(array(&[("a", 4, 4), ("h", 5, 5), ("b", 2, 2)]), &h, array(y), &k).unwrap_err().to_string()
    }

    /// Each loop as its count and its steps in the operand and in the result.
    #[test_case(&[(2, [3, 3]), (3, [1, 1])], 6 => true; "all cells in the same order")]
    #[test_case(&[(2, [1, 3]), (3, [2, 1])], 6 => false; "in another order")]
    #[test_case(&[(1, [1, 6]), (6, [1, 1])], 6 => true; "a step that is never taken")]
    #[test_case(&[(2, [1, 2])], 2 => false; "a step that is taken once")]
    #[test_case(&[(2, [3, 3]), (2, [1, 1])], 6 => false; "with padding")]
    #[test_case(&[], 1 => true; "one cell")]
    fn keeps_places(loops: &[(usize, [usize; 2])], cells: usize) -> bool {
        let one = |(count, step): &(usize, [usize; 2])| Loop { name: Name::new("a").unwrap(), cells: 0..*count, count: *count, step: *step };
        Plan(loops.iter().map(one).collect()).keeps_places(cells)
    }
}
