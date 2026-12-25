//! Values in memory.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// A dense array of `f64` in row-major order (C order).
///
/// A clone and [`reshaped`](Tensor::reshaped) share the cells and copy nothing. Nobody can notice that: whoever changes
/// shared cells gets a copy of their own first.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Arc<Vec<f64>>,
}

impl Tensor {
    /// Panics if the number of cells is not the product of `shape`.
    pub fn new(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "shape {shape:?} does not fit the data");
        Tensor { shape, data: Arc::new(data) }
    }

    pub fn full(shape: Vec<usize>, value: f64) -> Tensor {
        let n = shape.iter().product();
        Tensor { shape, data: Arc::new(vec![value; n]) }
    }

    /// Values between −1 and 1 that depend only on the seed.
    pub fn random(shape: &[usize], mut seed: u64) -> Tensor {
        Tensor::drawn(shape, &mut seed)
    }

    /// Like [`Tensor::random`], for several tensors from one seed: `state` begins as the seed, and the next tensor goes on where this one ends.
    pub fn drawn(shape: &[usize], state: &mut u64) -> Tensor {
        // splitmix64
        let mut next = || {
            *state = state.wrapping_add(0x9e3779b97f4a7c15);
            let z = (*state ^ (*state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        Tensor::new(shape.to_vec(), (0..shape.iter().product()).map(|_| next()).collect())
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// The cells, to change them. If another tensor shares them, they are copied first; so call it once, not for every cell.
    pub fn data_mut(&mut self) -> &mut [f64] {
        Arc::make_mut(&mut self.data).as_mut_slice()
    }

    /// The same cells in another shape. Panics if the number of cells is not the product of `shape`.
    pub fn reshaped(&self, shape: Vec<usize>) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), self.data.len(), "shape {shape:?} does not fit the data");
        Tensor { shape, data: self.data.clone() }
    }

    /// A copy of the cells in a block, given as one range per axis. Panics if the block is not inside the tensor.
    pub fn block(&self, block: &[Range<usize>]) -> Tensor {
        let (len, starts) = runs(&self.shape, block);
        let mut data = Vec::with_capacity(len * starts.len());
        starts.iter().for_each(|s| data.extend_from_slice(&self.data[*s..s + len]));
        Tensor::new(block.iter().map(|r| r.len()).collect(), data)
    }

    /// The cells in a block to read: the tensor itself if the block is all of it, and a copy otherwise.
    pub fn part(&self, block: &[Range<usize>]) -> Cow<'_, Tensor> {
        let all = block.len() == self.shape.len() && block.iter().zip(&self.shape).all(|(r, n)| *r == (0..*n));
        if all { Cow::Borrowed(self) } else { Cow::Owned(self.block(block)) }
    }

    /// Overwrites the block that starts at `at` with `piece`. Panics if the piece does not fit there.
    pub fn put(&mut self, at: &[usize], piece: &Tensor) {
        let block: Vec<_> = at.iter().zip(&piece.shape).map(|(a, n)| *a..a + n).collect();
        let (len, starts) = runs(&self.shape, &block);
        if len > 0 {
            let data = self.data_mut();
            starts.iter().zip(piece.data.chunks_exact(len)).for_each(|(s, run)| data[*s..s + len].copy_from_slice(run));
        }
    }

    /// The first cells along each axis, as many as `shape` says. `None` if a cell after them is not 0. Panics if `shape` is larger.
    pub fn without_padding(&self, shape: &[usize]) -> Option<Tensor> {
        let cells = self.block(&shape.iter().map(|n| 0..*n).collect::<Vec<_>>());
        let mut again = Tensor::full(self.shape.clone(), 0.0);
        again.put(&vec![0; shape.len()], &cells);
        // two zeros are equal, whatever their signs are, and no number but NaN differs from itself
        let same = again.data().iter().zip(self.data()).all(|(a, b)| a == b || a.is_nan() && b.is_nan());
        same.then_some(cells)
    }

    /// Whether both have the same shape and the same bits. Unlike `==`, this tells 0 from −0 and accepts equal NaNs.
    pub fn same_bits(&self, other: &Tensor) -> bool {
        self.shape == other.shape && self.data.iter().zip(other.data()).all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

/// The runs of neighbouring cells that make up a block of an array: the length of a run, and where each one starts, in row-major order.
pub(crate) fn runs(shape: &[usize], block: &[Range<usize>]) -> (usize, Vec<usize>) {
    assert_eq!(shape.len(), block.len(), "a block needs one range per axis");
    assert!(block.iter().zip(shape).all(|(r, n)| r.start <= r.end && r.end <= *n), "{block:?} is not inside {shape:?}");
    // a run goes on over an axis if all axes after it are taken whole
    let (mut len, mut axis) = (1, shape.len());
    while axis > 0 {
        axis -= 1;
        len *= block[axis].len();
        if block[axis].len() != shape[axis] {
            break;
        }
    }
    let mut starts = vec![0];
    for (k, (n, r)) in shape.iter().zip(block).enumerate() {
        let taken = if k < axis { r.clone() } else { r.start..r.start + 1 };
        starts = starts.iter().flat_map(|s| taken.clone().map(move |i| s * n + i)).collect();
    }
    (len, starts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padding_is_0() {
        let x = |last| Tensor::new(vec![2, 3], vec![1.0, f64::NAN, -0.0, 3.0, 4.0, last]);
        assert!(x(0.0).without_padding(&[2, 2]).unwrap().same_bits(&Tensor::new(vec![2, 2], vec![1.0, f64::NAN, 3.0, 4.0])));
        assert_eq!(x(5.0).without_padding(&[2, 2]), None);
    }

    #[test]
    fn blocks_are_cut_and_put_back() {
        let whole = Tensor::new(vec![2, 3, 4], (0..24).map(|x| x as f64).collect());
        let part = whole.block(&[0..2, 1..3, 2..4]);
        assert_eq!((part.shape(), part.data()), (&[2, 2, 2][..], &[6.0, 7.0, 10.0, 11.0, 18.0, 19.0, 22.0, 23.0][..]));
        let mut back = Tensor::full(vec![2, 3, 4], -1.0);
        back.put(&[0, 1, 2], &part);
        assert!(back.block(&[0..2, 1..3, 2..4]).same_bits(&part));
        assert_eq!(back.data().iter().filter(|x| **x == -1.0).count(), 24 - 8);
        assert!(whole.block(&[0..2, 0..3, 0..4]).same_bits(&whole));
        assert_eq!(whole.block(&[1..1, 0..3, 0..4]).data(), &[] as &[f64]);
        assert_eq!(Tensor::full(vec![], 3.0).block(&[]).data(), [3.0]);
    }

    #[test]
    fn a_part_is_copied_only_if_it_is_not_all() {
        let whole = Tensor::new(vec![2, 3], (0..6).map(|x| x as f64).collect());
        assert!(matches!(whole.part(&[0..2, 0..3]), Cow::Borrowed(x) if std::ptr::eq(x, &whole)));
        assert!(matches!(whole.part(&[1..2, 0..3]), Cow::Owned(x) if x.data() == [3.0, 4.0, 5.0]));
        assert!(matches!(Tensor::full(vec![], 3.0).part(&[]), Cow::Borrowed(_)));
    }

    #[test]
    fn shared_cells_are_copied_before_one_is_changed() {
        let x = Tensor::new(vec![2, 3], (0..6).map(|x| x as f64).collect());
        let (mut clone, mut flat) = (x.clone(), x.reshaped(vec![6]));
        assert!([&clone, &flat].iter().all(|y| std::ptr::eq(y.data(), x.data())));
        clone.data_mut()[0] = 7.0;
        flat.put(&[1], &Tensor::full(vec![2], 8.0));
        assert_eq!(x.data(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!((clone.data(), flat.data()), (&[7.0, 1.0, 2.0, 3.0, 4.0, 5.0][..], &[0.0, 8.0, 8.0, 3.0, 4.0, 5.0][..]));
        // now nobody shares them any more
        let place = clone.data().as_ptr();
        clone.data_mut()[1] = 9.0;
        assert_eq!(clone.data().as_ptr(), place);
    }

    #[test]
    fn runs_are_as_long_as_possible() {
        assert_eq!(runs(&[8, 4], &[2..4, 0..4]), (8, vec![8]));
        assert_eq!(runs(&[8, 4], &[2..4, 1..3]), (2, vec![9, 13]));
        assert_eq!(runs(&[2, 2, 2], &[0..2, 1..2, 0..2]), (2, vec![2, 6]));
    }

    #[test]
    fn equal_bits_are_stricter_than_equal_numbers() {
        let one = |x| Tensor::full(vec![1], x);
        assert!(one(0.0) == one(-0.0) && !one(0.0).same_bits(&one(-0.0)));
        assert!(one(f64::NAN).same_bits(&one(f64::NAN)));
    }
}
