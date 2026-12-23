//! Where the cells of a value are.

use super::Buffer;
use crate::Error;
use moonlet::{Name, Type};
use moonlet_split::Machine;
use std::ops::Range;

/// Cells of a buffer. The cell (i, j, …) is at `start + i · axes[0].step + j · axes[1].step + …`, counted in cells.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct View {
    pub buffer: Buffer,
    pub start: usize,
    pub axes: Vec<Along>,
}

/// One axis of a [`View`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Along {
    pub name: Name,
    pub size: usize,
    /// How far apart neighbouring cells are.
    pub step: usize,
}

impl View {
    /// All that a device has of a value, in a buffer that does not exist yet.
    pub(crate) fn local(machine: &Machine, ty: &Type) -> Result<View, Error> {
        Ok(View::whole(Buffer(u32::MAX), ty.axes.iter().map(|a| a.name.clone()).zip(machine.local_shape(ty)?)))
    }

    /// All cells of a buffer in row-major order.
    pub fn whole(buffer: Buffer, axes: impl IntoIterator<Item = (Name, usize)>) -> View {
        let mut axes: Vec<Along> = axes.into_iter().map(|(name, size)| Along { name, size, step: 1 }).collect();
        for k in (1..axes.len()).rev() {
            axes[k - 1].step = axes[k].step * axes[k].size;
        }
        View { buffer, start: 0, axes }
    }

    pub fn shape(&self) -> Vec<usize> {
        self.axes.iter().map(|a| a.size).collect()
    }

    /// The number of cells.
    pub fn cells(&self) -> usize {
        self.axes.iter().map(|a| a.size).product()
    }

    /// Whether the cells are neighbours in row-major order.
    pub fn is_dense(&self) -> bool {
        let mut step = 1;
        self.axes.iter().rev().all(|a| {
            let fits = a.size < 2 || a.step == step;
            step *= a.size;
            fits
        })
    }

    /// Where the cells are, in row-major order.
    pub fn places(&self) -> Vec<usize> {
        self.axes.iter().fold(vec![self.start], |all, a| all.iter().flat_map(|p| (0..a.size).map(move |i| p + i * a.step)).collect())
    }

    /// The same cells for loops over other axes, of which only the names and sizes count. One that this view does not have gets the
    /// step 0: the same cell is used again. An error if an axis has another size there, or is missing.
    pub fn over(&self, axes: &[Along]) -> Result<View, Error> {
        if let Some(a) = self.axes.iter().find(|a| !axes.iter().any(|b| b.name == a.name && b.size == a.size)) {
            return Err(Error::Loops { axis: a.name.clone(), size: a.size, loops: axes.iter().map(|b| format!("{}:{}", b.name, b.size)).collect() });
        }
        let step = |b: &Along| self.axes.iter().find(|a| a.name == b.name).map_or(0, |a| a.step);
        Ok(View { axes: axes.iter().map(|b| Along { step: step(b), ..b.clone() }).collect(), ..*self })
    }

    /// Only the cells of a block, given as one range per axis. Panics if it is not inside the view.
    pub fn part(&self, block: &[Range<usize>]) -> View {
        assert!(block.len() == self.axes.len() && block.iter().zip(&self.axes).all(|(r, a)| r.start <= r.end && r.end <= a.size), "{block:?} is not inside {:?}", self.shape());
        let start = self.start + self.axes.iter().zip(block).map(|(a, r)| a.step * r.start).sum::<usize>();
        View { buffer: self.buffer, start, axes: self.axes.iter().zip(block).map(|(a, r)| Along { size: r.len(), ..a.clone() }).collect() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    fn view(axes: &[(&str, usize)]) -> View {
        View::whole(Buffer(0), axes.iter().map(|(n, size)| (Name::new(n).unwrap(), *size)))
    }

    #[test]
    fn places_are_those_of_a_part() {
        let x = view(&[("a", 2), ("b", 3), ("c", 4)]);
        assert_eq!(x.places(), (0..24).collect::<Vec<_>>());
        let part = x.part(&[1..2, 0..2, 1..3]);
        assert_eq!((part.shape(), part.places()), (vec![1, 2, 2], vec![13, 14, 17, 18]));
    }

    #[test_case(&[0..2, 0..3], true; "all")]
    #[test_case(&[1..2, 0..3], true; "one row")]
    #[test_case(&[0..2, 0..2], false; "rows with a gap")]
    #[test_case(&[1..2, 1..2], true; "one cell")]
    fn neighbours(block: &[Range<usize>], dense: bool) {
        assert_eq!(view(&[("a", 2), ("b", 3)]).part(block).is_dense(), dense);
    }

    #[test]
    fn loops_over_other_axes() {
        let x = view(&[("a", 2), ("b", 3)]);
        let loops = view(&[("b", 3), ("z", 2), ("a", 2)]).axes;
        assert_eq!(x.over(&loops).unwrap().places(), [0, 3, 0, 3, 1, 4, 1, 4, 2, 5, 2, 5]);
        // an axis with another size, and one that is missing
        assert!(x.over(&view(&[("a", 2), ("b", 4)]).axes).is_err());
        assert!(x.over(&view(&[("a", 2)]).axes).is_err());
    }
}
