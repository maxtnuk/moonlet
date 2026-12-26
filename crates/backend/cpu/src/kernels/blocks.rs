//! `position`, `pad` and `trim`, which need no loops over the cells.

use moonlet_runtime::{Compute, PlaceError, Reason, Tensor};

/// The shape of the first result on this device.
pub(super) fn shape(c: &Compute) -> Result<Vec<usize>, PlaceError> {
    Ok(c.block(c.out)?.iter().map(|r| r.len()).collect())
}

/// The numbers count in the whole value, so a device begins with the first cell of its piece and not with 0.
pub(crate) fn position(c: &Compute, _: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let block = c.block(c.out)?;
    let [cells] = &block[..] else { return Err("the result of position has one axis".into()) };
    c.fill_padding(vec![Tensor::new(vec![cells.len()], cells.clone().map(|k| k as f64).collect())])
}

pub(crate) fn pad(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let mut y = Tensor::full(shape(c)?, 0.0);
    let cells = inputs[0].part(&c.pad_cells(inputs[0].shape())?);
    y.put(&vec![0; cells.shape().len()], &cells);
    Ok(vec![y])
}

pub(crate) fn trim(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    Ok(vec![inputs[0].block(&c.trim_cells(c.op.axis("axis")?, inputs[0].shape()))])
}
