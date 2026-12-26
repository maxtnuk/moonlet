//! The cells of an array line by line, for instructions that need all cells along one axis.

/// Where the lines along one axis of an array are. The array is in row-major order, as the cells of a [`Tensor`](crate::Tensor) are.
///
/// ```
/// use moonlet_runtime::{AxisLines, Tensor};
///
/// let mut x = Tensor::new(vec![2, 3], vec![3.0, 1.0, 2.0, 0.0, 5.0, 4.0]);
/// let columns = AxisLines::new(x.shape(), 0);
/// assert_eq!(columns.starts().map(|s| columns.cells(s).collect()).collect::<Vec<Vec<_>>>(), [[0, 3], [1, 4], [2, 5]]);
///
/// // the largest cell of every row becomes 1
/// let rows = AxisLines::new(x.shape(), 1);
/// let cells = x.data_mut();
/// for start in rows.starts() {
///     let largest = rows.cells(start).map(|i| cells[i]).fold(0.0, f64::max);
///     rows.cells(start).for_each(|i| cells[i] /= largest);
/// }
/// assert_eq!(x.data(), [1.0, 1.0 / 3.0, 2.0 / 3.0, 0.0, 1.0, 0.8]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisLines {
    /// How many entries the axes before this one have together.
    pub outer: usize,
    /// How many cells a line has.
    pub length: usize,
    /// How far apart neighbouring cells of a line are: as many cells as the axes after this one have together.
    pub step: usize,
}

impl AxisLines {
    /// Panics if there is no axis with this number.
    pub fn new(shape: &[usize], axis: usize) -> AxisLines {
        AxisLines { outer: shape[..axis].iter().product(), length: shape[axis], step: shape[axis + 1..].iter().product() }
    }

    /// The first cell of every line, in ascending order. If only the length of this axis differs between two arrays, both have their
    /// lines in the same order.
    pub fn starts(self) -> impl Iterator<Item = usize> {
        (0..self.outer).flat_map(move |o| (0..self.step).map(move |s| o * self.length * self.step + s))
    }

    /// The cells of the line that begins at `start`.
    pub fn cells(self, start: usize) -> impl Iterator<Item = usize> + Clone {
        (0..self.length).map(move |i| start + i * self.step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(&[2, 3, 4], 0, [1, 2, 12]; "the first axis")]
    #[test_case(&[2, 3, 4], 1, [2, 3, 4]; "an axis in the middle")]
    #[test_case(&[2, 3, 4], 2, [6, 4, 1]; "the last axis")]
    #[test_case(&[5], 0, [1, 5, 1]; "the only axis")]
    #[test_case(&[2, 0, 4], 1, [2, 0, 4]; "an axis without entries")]
    #[test_case(&[0, 3], 1, [0, 3, 1]; "no lines")]
    fn every_cell_is_in_one_line(shape: &[usize], axis: usize, [outer, length, step]: [usize; 3]) {
        let l = AxisLines::new(shape, axis);
        assert_eq!(l, AxisLines { outer, length, step });
        assert!(length == 0 || l.starts().is_sorted_by(|a, b| a < b));
        let mut all: Vec<_> = l.starts().flat_map(|s| l.cells(s)).collect();
        all.sort_unstable();
        assert_eq!(all, (0..shape.iter().product()).collect::<Vec<_>>());
    }
}
