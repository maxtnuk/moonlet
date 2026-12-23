//! Which cells of a whole value are on a device.

use crate::{PlaceError, RowError};
use moonlet::{Digit, Size, Type};
use moonlet_split::Machine;
use std::ops::Range;

/// The size of the whole value along every axis, padding included.
pub fn whole_shape(ty: &Type) -> Result<Vec<usize>, PlaceError> {
    let size = |s: &Size| match s {
        Size::Unknown => Err(PlaceError::NoSize { ty: ty.clone().into() }),
        Size::Exact(n) | Size::Padded { to: n, .. } => Ok(*n),
        Size::UpTo(_) | Size::PaddedUpTo { .. } => Err(PlaceError::SizeAtStart { ty: ty.clone().into() }),
    };
    ty.axes.iter().map(|a| size(&a.size)).collect()
}

/// The row of a table with `rows` rows that a number read from a value means, or an error with the name of the `cell` that has it.
pub fn row(id: f64, rows: usize, cell: impl FnOnce() -> String) -> Result<usize, RowError> {
    if id.fract() != 0.0 {
        return Err(RowError::NotInteger { cell: cell(), number: id });
    }
    if id < 0.0 || id >= rows as f64 {
        return Err(RowError::Outside { cell: cell(), number: id, rows });
    }
    Ok(id as usize)
}

/// Cells of a value, as one range per axis.
pub type Block = Vec<Range<usize>>;

/// The block of the whole value that `device` holds.
pub fn block(machine: &Machine, ty: &Type, device: usize) -> Result<Block, PlaceError> {
    let sizes = whole_shape(ty)?;
    ty.axes.iter().zip(sizes).map(|(a, n)| cells(machine, n, &a.split, device)).collect()
}

/// The cells of the local piece `block` of a value that are not padding, counted from the start of the piece.
pub(crate) fn actual(ty: &Type, block: &[Range<usize>]) -> Block {
    let end = |size: &Size| if let Size::Padded { actual, .. } = size { *actual } else { usize::MAX };
    ty.axes.iter().zip(block).map(|(a, r)| 0..end(&a.size).clamp(r.start, r.end) - r.start).collect()
}

/// The number that is in the padded cells of a value; 0 if there are none.
pub fn fill_value(ty: &Type) -> Result<f64, PlaceError> {
    let mut all = ty.axes.iter().filter_map(|a| a.size.fill());
    let first = all.next().unwrap_or(0);
    if all.any(|v| v != first) {
        return Err(PlaceError::Padding { ty: ty.clone().into() });
    }
    Ok(first as f64)
}

/// The part of an axis with `size` cells that `device` has if the axis is split over `split`.
pub(crate) fn cells(machine: &Machine, size: usize, split: &[Digit], device: usize) -> Result<Range<usize>, PlaceError> {
    let (pieces, k) = (machine.pieces(split)?, machine.piece(split, device)?);
    if !size.is_multiple_of(pieces) {
        return Err(PlaceError::Pieces { cells: size, pieces });
    }
    let n = size / pieces;
    Ok(k * n..(k + 1) * n)
}
