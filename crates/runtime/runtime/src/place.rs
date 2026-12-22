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

/// The row of a table with `rows` rows that a number read from a value means, or an error with the name of the `cell` that has it.
pub fn row(id: f64, rows: usize, cell: impl FnOnce() -> String) -> Result<usize, String> {
    if id.fract() != 0.0 {
        return Err(format!("{} is {id}, which is not an integer", cell())); // also NaN and infinity
    }
    if id < 0.0 || id >= rows as f64 {
        return Err(format!("{} is {id}, which is not a row of the table, which has {rows} of them, counted from 0", cell()));
    }
    Ok(id as usize)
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
