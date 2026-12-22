//! `pad` and `trim`.

use moonlet::{Name, Size};
use moonlet_runtime::{Compute, Tensor};
use std::ops::Range;

pub(crate) fn pad(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
    let mut y = Tensor::full(c.block(c.out)?.iter().map(|r| r.len()).collect(), c.op.number("value").map_err(|e| e.to_string())? as f64);
    let cells = inputs[0].block(&pad_cells(c, inputs[0].shape())?);
    y.put(&vec![0; cells.shape().len()], &cells);
    Ok(vec![y])
}

pub(crate) fn trim(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, String> {
    Ok(vec![inputs[0].block(&trim_cells(c, c.op.axis("axis").map_err(|e| e.to_string())?, inputs[0].shape()))])
}

/// The cells of a local piece with the shape `local` that `pad` copies to the start of its result; the rest is filled.
///
/// `pad` can also cut its result into pieces, so an axis that is whole in the input is cut to this device's block of the
/// output; a device can get nothing but padding.
pub fn pad_cells(c: &Compute, local: &[usize]) -> Result<Vec<Range<usize>>, String> {
    let axes = c.inputs[0].ty.axes.iter().zip(local).zip(c.block(c.out)?);
    Ok(axes
        .map(|((held, size), block)| {
            // an axis that is split already keeps its piece
            let block = if held.split.is_empty() { block } else { 0..*size };
            block.start.min(*size)..block.end.min(*size)
        })
        .collect())
}

/// The cells of a local piece with the shape `local` that `trim` keeps: the actual ones of the padded axis.
pub fn trim_cells(c: &Compute, axis: &Name, local: &[usize]) -> Vec<Range<usize>> {
    let keep = c.inputs[0].ty.axes.iter().zip(local).map(|(a, n)| match a.size {
        Size::Padded { actual, .. } if a.name == *axis => 0..actual,
        _ => 0..*n,
    });
    keep.collect()
}
