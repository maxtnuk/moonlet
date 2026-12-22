//! Which cells a device computes with: loops over axes that are found by their names, not by their places.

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
pub(crate) fn axes(c: &Compute, ty: &Type) -> Result<Vec<Axis>, String> {
    let mut all: Vec<Axis> = vec![];
    for (a, cells) in ty.axes.iter().zip(c.block(ty)?) {
        let actual = match a.size {
            Size::Padded { value: 1.., .. } => return Err(format!("padding with another value than 0 is not implemented: {a}")),
            Size::Padded { actual, .. } => actual.clamp(cells.start, cells.end) - cells.start,
            _ => cells.len(),
        };
        if all.iter().any(|b| b.name == a.name) {
            return Err(format!("the axis {} is there twice, so its name does not say which one is meant: {ty}", a.name));
        }
        all.push(Axis { name: a.name.clone(), cells, actual });
    }
    Ok(all)
}

/// The axes of the part that operand `k` reads.
pub(crate) fn reads(c: &Compute, k: usize) -> Result<Vec<Axis>, String> {
    let (Some(x), Some(held)) = (c.op.operands().get(k), c.inputs.get(k)) else { return Err(format!("there is no operand {k}")) };
    let mut ty = held.ty.clone();
    if !x.axes.iter().map(|a| &a.name).eq(ty.axes.iter().map(|a| &a.name)) {
        return Err(format!("{} is read with other axes than it has: {ty}", x.value));
    }
    c.reads(x)?; // whether the cut is possible
    ty.axes.iter_mut().zip(&x.axes).for_each(|(a, read)| a.split = read.split.clone());
    axes(c, &ty)
}

/// A loop over one axis, for `N` arrays at once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loop<const N: usize> {
    pub name: Name,
    /// Without padding.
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
    pub(crate) fn new(arrays: [Vec<Axis>; N], summed: &[Name]) -> Result<Plan<N>, String> {
        let result = arrays.last().ok_or("no arrays")?;
        let mut order: Vec<&Name> = vec![];
        let first = arrays[0].iter().map(|a| &a.name).filter(|n| !summed.contains(n));
        for name in first.chain(summed).chain(arrays.iter().flatten().map(|a| &a.name)) {
            if !order.contains(&name) {
                order.push(name);
            }
        }
        let one = |name: &Name| {
            let having: Vec<&Axis> = arrays.iter().flatten().filter(|a| a.name == *name).collect();
            let first = having.first().ok_or_else(|| format!("no operand has the axis {name}"))?;
            if let Some(other) = having.iter().find(|a| **a != *first) {
                return Err(format!("the pieces do not fit together: the cells {:?} and {:?} of {name}", first.cells, other.cells));
            }
            let (made, read) = (result.iter().any(|a| a.name == *name), arrays[..N - 1].iter().flatten().any(|a| a.name == *name));
            if made == summed.contains(name) || !read && N > 1 {
                return Err(format!("the axis {name} must {}be in the result", if made { "not " } else { "" }));
            }
            Ok(Loop { name: name.clone(), count: first.actual, step: std::array::from_fn(|k| step(&arrays[k], name)) })
        };
        order.into_iter().map(one).collect::<Result<_, _>>().map(Plan)
    }

    /// Takes the loop over an axis out, for an instruction that needs all cells along it at once.
    pub(crate) fn take(&mut self, name: &Name) -> Result<Loop<N>, String> {
        let at = self.0.iter().position(|l| l.name == *name).ok_or_else(|| format!("no operand has the axis {name}"))?;
        Ok(self.0.remove(at))
    }

    /// Calls `f` with the places of the cells that belong together, one in each array.
    pub(crate) fn each(&self, mut f: impl FnMut([usize; N])) {
        nest(&self.0, [0; N], &mut f);
    }
}

fn nest<const N: usize>(loops: &[Loop<N>], mut at: [usize; N], f: &mut impl FnMut([usize; N])) {
    let Some((outer, inner)) = loops.split_first() else { return f(at) };
    for _ in 0..outer.count {
        if inner.is_empty() { f(at) } else { nest(inner, at, f) }
        at.iter_mut().zip(outer.step).for_each(|(a, s)| *a += s);
    }
}

/// The distance of neighbouring cells along an axis of an array in row-major order.
fn step(array: &[Axis], name: &Name) -> usize {
    let at = array.iter().position(|a| a.name == *name);
    at.map_or(0, |k| array[k + 1..].iter().map(|a| a.cells.len()).product())
}
