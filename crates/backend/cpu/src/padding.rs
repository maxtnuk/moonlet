//! `pad` and `trim`.

use moonlet_runtime::{pad_cells, trim_cells, Compute, Reason, Tensor};

pub(crate) fn pad(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let mut y = Tensor::full(c.block(c.out)?.iter().map(|r| r.len()).collect(), c.op.number("value")? as f64);
    let cells = inputs[0].part(&pad_cells(c, inputs[0].shape())?);
    y.put(&vec![0; cells.shape().len()], &cells);
    Ok(vec![y])
}

pub(crate) fn trim(c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    Ok(vec![inputs[0].block(&trim_cells(c, c.op.axis("axis")?, inputs[0].shape()))])
}
