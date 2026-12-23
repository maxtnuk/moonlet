//! Which cells a device computes with: loops over axes that are found by their names, not by their places.

use crate::PlanError;
use moonlet::{Name, Size, Type};
use moonlet_runtime::Compute;
use std::ops::Range;

/// One axis of an array on this device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Axis {
    pub name: Name,
    /// The cells of the whole axis that are here, padding included.
    pub cells: Range<usize>,
    /// How many of them are not padding. They come first.
    pub actual: usize,
}

/// The axes of the piece that this device has of a value with the type `ty`.
pub(crate) fn axes(c: &Compute, ty: &Type) -> Result<Vec<Axis>, PlanError> {
    let mut all: Vec<Axis> = vec![];
    for (a, cells) in ty.axes.iter().zip(c.block(ty)?) {
        let actual = match a.size {
            Size::Padded { actual, .. } => actual.clamp(cells.start, cells.end) - cells.start,
            _ => cells.len(),
        };
        if all.iter().any(|b| b.name == a.name) {
            return Err(PlanError::AxisTwice { axis: a.name.clone(), ty: ty.clone().into() });
        }
        all.push(Axis { name: a.name.clone(), cells, actual });
    }
    Ok(all)
}

/// The axes of the part that operand `k` reads.
pub(crate) fn reads(c: &Compute, k: usize) -> Result<Vec<Axis>, PlanError> {
    let (Some(x), Some(held)) = (c.op.operands().get(k), c.inputs.get(k)) else { return Err(PlanError::NoOperand { number: k }) };
    let mut ty = held.ty.clone();
    if !x.axes.iter().map(|a| &a.name).eq(ty.axes.iter().map(|a| &a.name)) {
        return Err(PlanError::OtherAxes { value: x.value.clone(), ty: ty.into() });
    }
    c.reads(x)?; // whether the cut is possible
    ty.axes.iter_mut().zip(&x.axes).for_each(|(a, read)| a.split = read.split.clone());
    axes(c, &ty)
}

/// How many cells the whole axis of the value that operand `k` reads has, without padding.
pub(crate) fn size(c: &Compute, k: usize, axis: &Name) -> Result<usize, PlanError> {
    let held = c.inputs.get(k).ok_or(PlanError::NoOperand { number: k })?;
    let found = held.ty.axes.iter().find(|a| a.name == *axis).ok_or_else(|| PlanError::NoAxis { axis: axis.clone() })?;
    let none = || if found.size.bound().is_some() { PlanError::SizeAtStart { axis: axis.clone() } } else { PlanError::NoSize { axis: axis.clone() } };
    found.size.actual().ok_or_else(none)
}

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
/// They leave out padded cells. So these take part in no sum, and in the result they keep the 0 that the type promises, also
/// where the instruction would make something else of a 0, as `add` and `softmax` can.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan<const N: usize>(pub Vec<Loop<N>>);

impl<const N: usize> Plan<N> {
    /// First the axes of the first array, then those of `summed`, then the others. An error if the arrays do not have the same
    /// cells of an axis, or if the result has other axes than the operands without `summed`.
    pub(crate) fn new(arrays: [Vec<Axis>; N], summed: &[Name]) -> Result<Plan<N>, PlanError> {
        let result = arrays.last().expect("an instruction has a result");
        let mut order: Vec<&Name> = vec![];
        let first = arrays[0].iter().map(|a| &a.name).filter(|n| !summed.contains(n));
        for name in first.chain(summed).chain(arrays.iter().flatten().map(|a| &a.name)) {
            if !order.contains(&name) {
                order.push(name);
            }
        }
        let one = |name: &Name| {
            let having: Vec<&Axis> = arrays.iter().flatten().filter(|a| a.name == *name).collect();
            let first = having.first().ok_or_else(|| PlanError::NoAxis { axis: name.clone() })?;
            if let Some(other) = having.iter().find(|a| **a != *first) {
                return Err(PlanError::Cells { axis: name.clone(), cells: [first.cells.clone(), other.cells.clone()].into() });
            }
            let (made, read) = (result.iter().any(|a| a.name == *name), arrays[..N - 1].iter().flatten().any(|a| a.name == *name));
            if made == summed.contains(name) || !read && N > 1 {
                return Err(PlanError::Result { axis: name.clone(), made });
            }
            Ok(Loop { name: name.clone(), cells: first.cells.clone(), count: first.actual, step: std::array::from_fn(|k| step(&arrays[k], name)) })
        };
        order.into_iter().map(one).collect::<Result<_, _>>().map(Plan)
    }

    /// Takes the loop over an axis out, for an instruction that needs all cells along it at once.
    pub(crate) fn take(&mut self, name: &Name) -> Result<Loop<N>, PlanError> {
        let at = self.0.iter().position(|l| l.name == *name).ok_or_else(|| PlanError::NoAxis { axis: name.clone() })?;
        Ok(self.0.remove(at))
    }

    /// Calls `f` with the places of the cells that belong together, one in each array.
    pub(crate) fn each(&self, mut f: impl FnMut([usize; N])) {
        self.rows(|at, n, step| (0..n).for_each(|m| f(std::array::from_fn(|k| at[k] + m * step[k]))));
    }

    /// The same for a whole innermost loop at once: `f` gets the places of its first cells, their number, and the steps to the next ones.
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

impl Plan<2> {
    /// The loops over all axes but `old` of the operand `x`, in the place of which the result `y` has `new`, and those over these two.
    pub(crate) fn exchanged(x: Vec<Axis>, old: &Name, y: Vec<Axis>, new: &Name) -> Result<(Plan<2>, Loop<1>, Loop<1>), PlanError> {
        let (mut read, mut made) = (Plan::new([x], &[])?, Plan::new([y], &[])?);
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

    /// Whether the loops go over all `cells` of the result, and each one is at the same place in the operand. Not if there is padding.
    pub fn keeps_places(&self, cells: usize) -> bool {
        self.0.iter().map(|l| l.count).product::<usize>() == cells && self.0.iter().all(|l| l.count < 2 || l.step[0] == l.step[1])
    }
}

/// The distance of neighbouring cells along an axis of an array in row-major order.
pub(crate) fn step(array: &[Axis], name: &Name) -> usize {
    let at = array.iter().position(|a| a.name == *name);
    at.map_or(0, |k| array[k + 1..].iter().map(|a| a.cells.len()).product())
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
        assert_eq!(axes(&Compute::new(&p, &p.steps[1], 1).unwrap(), &ty.parse().unwrap()).unwrap()[0].actual, 1);
    }

    /// Axes as their names, the cells here, and how many of them are not padding.
    fn array(axes: &[(&str, usize, usize)]) -> Vec<Axis> {
        axes.iter().map(|(name, cells, actual)| Axis { name: Name::new(name).unwrap(), cells: 0..*cells, actual: *actual }).collect()
    }

    /// The new axis is shorter, so the steps differ.
    #[test]
    fn an_axis_in_the_place_of_another() {
        let [h, k] = ["h", "k"].map(|n| Name::new(n).unwrap());
        let (others, line, places) = Plan::exchanged(array(&[("a", 4, 3), ("h", 5, 5), ("b", 2, 2)]), &h, array(&[("b", 2, 2), ("k", 3, 3), ("a", 4, 3)]), &k).unwrap();
        assert_eq!(others.0.iter().map(|l| (l.name.as_str(), l.count, l.step)).collect::<Vec<_>>(), [("a", 3, [10, 1]), ("b", 2, [1, 12])]);
        assert_eq!(((line.count, line.step), (places.count, places.step)), ((5, [2]), (3, [4])));
    }

    #[test_case(&[("a", 4, 4), ("k", 2, 2)] => "the axis b must be in the result"; "one is missing")]
    #[test_case(&[("a", 4, 4), ("k", 2, 2), ("b", 2, 2), ("c", 1, 1)] => "the axis c must not be in the result"; "one too many")]
    #[test_case(&[("a", 4, 4), ("k", 2, 2), ("b", 3, 3)] => "the pieces do not fit together: the cells 0..2 and 0..3 of b"; "other cells")]
    #[test_case(&[("a", 4, 4), ("b", 2, 2)] => "no operand has the axis k"; "not the new one")]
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
