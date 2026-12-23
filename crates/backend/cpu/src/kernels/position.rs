//! `position`.

use moonlet_runtime::{Compute, Reason, Tensor};

/// Counted in the whole value, so a device begins with the first cell of its piece and not with 0.
pub(crate) fn position(c: &Compute, _: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
    let block = c.block(c.out)?;
    let [cells] = &block[..] else { return Err("the result of position has one axis".into()) };
    c.fill_padding(vec![Tensor::new(vec![cells.len()], cells.clone().map(|k| k as f64).collect())])
}
