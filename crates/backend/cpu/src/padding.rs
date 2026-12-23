//! `pad` and `trim`.

use moonlet_runtime::{Compute, Reason, Tensor};

pub(crate) fn pad(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let mut y = Tensor::full(c.block(c.out)?.iter().map(|r| r.len()).collect(), 0.0);
    let cells = inputs[0].part(&c.pad_cells(inputs[0].shape())?);
    y.put(&vec![0; cells.shape().len()], &cells);
    Ok(vec![y])
}

pub(crate) fn trim(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    Ok(vec![inputs[0].block(&c.trim_cells(c.op.axis("axis")?, inputs[0].shape()))])
}
