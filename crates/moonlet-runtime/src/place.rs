//! Which cells of a whole value are on a device.

use moonlet::{Digit, Size, Type};
use moonlet_split::Machine;
use std::ops::Range;

/// The size of the whole value along every axis, padding included.
pub fn whole_shape(ty: &Type) -> Result<Vec<usize>, String> {
    let size = |s: &Size| match s {
        Size::Unknown => Err(format!("an axis has no size: {ty}")),
        Size::Exact(n) | Size::Padded { to: n, .. } => Ok(*n),
    };
    ty.axes.iter().map(|a| size(&a.size)).collect()
}

/// Cells of a value, as one range per axis.
pub type Block = Vec<Range<usize>>;

/// The block of the whole value that `device` holds.
pub fn block(machine: &Machine, ty: &Type, device: usize) -> Result<Block, String> {
    let sizes = whole_shape(ty)?;
    ty.axes.iter().zip(sizes).map(|(a, n)| cells(machine, n, &a.split, device)).collect()
}

/// The part of an axis with `size` cells that `device` has if the axis is split over `split`.
pub(crate) fn cells(machine: &Machine, size: usize, split: &[Digit], device: usize) -> Result<Range<usize>, String> {
    let (pieces, k) = (machine.pieces(split)?, machine.piece(split, device)?);
    if size % pieces != 0 {
        return Err(format!("{size} cells do not divide into {pieces} pieces"));
    }
    let n = size / pieces;
    Ok(k * n..(k + 1) * n)
}
