//! The numbers of `nvfp4`, against values that are worked out by hand.

use moonlet::DType;
use moonlet_runtime::{Codec, CodecError, Tensor};
use nvfp4::{Nvfp4, BLOCK};
use test_case::test_case;

fn round(x: &Tensor, along: usize) -> Tensor {
    let bytes = Nvfp4.encode(x, Some(along)).unwrap();
    assert_eq!(bytes.len() as u64, Nvfp4.bytes(x.data().len() as u64));
    Nvfp4.decode(&bytes, x.shape(), Some(along)).unwrap()
}

/// A block whose first cell is the largest, after one with 2688 = 6 · 448, so that the scale of the value is 1.
fn after_2688(cells: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; 2 * BLOCK];
    x[0] = 2688.0;
    x[BLOCK..BLOCK + cells.len()].copy_from_slice(cells);
    let y = round(&Tensor::new(vec![2 * BLOCK], x), 0);
    assert_eq!(y.data()[0], 2688.0);
    y.data()[BLOCK..BLOCK + cells.len()].to_vec()
}

#[test_case(&[6.0, 0.5, -1.0, 1.5, 2.0, -3.0, 4.0], &[6.0, 0.5, -1.0, 1.5, 2.0, -3.0, 4.0]; "all numbers of a cell")]
#[test_case(&[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], &[6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]; "halfway goes to the even code")]
#[test_case(&[6.0, 0.26, 1.2, 2.6, 5.1], &[6.0, 0.5, 1.0, 3.0, 6.0]; "the nearest one")]
#[test_case(&[6.4, 1.0], &[6.75, 1.125]; "the scale is rounded to 1 and 1 eighth")]
#[test_case(&[6.375], &[6.0]; "a scale halfway goes to the even code")]
#[test_case(&[0.001], &[0.0]; "less than half of the smallest scale")]
#[test_case(&[4.0, 1.0], &[4.0, 1.0]; "a largest cell that is not a 6")]
fn numbers(x: &[f64], want: &[f64]) {
    assert_eq!(after_2688(x), want);
}

/// Every device that stores a value again has to keep it, also if the blocks are very different.
#[test_case(1.0; "alike")]
#[test_case(1e-2; "smaller from block to block")]
/// The scale of the third block is about 1.6 times the smallest one.
#[test_case(2.6e-3; "scales with few digits")]
#[test_case(1e-40; "smaller than the scales can say")]
fn a_stored_value_stays_the_same(factor: f64) {
    for seed in 0..200 {
        for (shape, along) in [(vec![3, 64], 1), (vec![64, 3], 0), (vec![2, 32, 3], 1)] {
            let mut x = Tensor::random(&shape, seed);
            let step: usize = shape[along + 1..].iter().product();
            x.data_mut().iter_mut().enumerate().for_each(|(k, v)| *v *= factor.powi((k / step % shape[along] / BLOCK) as i32));
            let y = round(&x, along);
            assert!(round(&y, along).same_bits(&y), "seed {seed}, {shape:?}");
        }
    }
}

/// Blocks along the first axis are the ones along the last axis of the turned matrix.
#[test]
fn the_axis_says_which_cells_are_neighbours() {
    let x = Tensor::random(&[32, 16], 5);
    let turned = |x: &Tensor| {
        let (n, m) = (x.shape()[0], x.shape()[1]);
        Tensor::new(vec![m, n], (0..n * m).map(|k| x.data()[k % n * m + k / n]).collect())
    };
    assert!(round(&x, 0).same_bits(&turned(&round(&turned(&x), 1))));
    assert!(!round(&x, 0).same_bits(&round(&x, 1)));
}

/// The largest error: half of the step from 4 to 6 with a scale that was rounded up by 1/16.
#[test]
fn how_far_off_a_cell_can_be() {
    for seed in 0..200 {
        let x = Tensor::random(&[4, 32], seed);
        for (a, b) in x.data().chunks(BLOCK).zip(round(&x, 1).data().chunks(BLOCK)) {
            let largest = a.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() <= largest / 6.0 * 17.0 / 16.0));
        }
    }
}

#[test_case(f64::NAN; "not a number")]
#[test_case(f64::NEG_INFINITY; "infinity")]
#[test_case(1e42; "more than the scale of the value can be")]
fn numbers_that_it_does_not_have(x: f64) {
    let mut all = Tensor::full(vec![2, BLOCK], 1.0);
    all.data_mut()[BLOCK + 3] = x;
    let e = Nvfp4.encode(&all, Some(1)).unwrap_err();
    assert_eq!(e, CodecError::Cell { cell: vec![1, 3], number: format!("{x:?}"), dtype: "nvfp4".to_string() });
}
