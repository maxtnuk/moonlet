//! Which cells of a whole value are on a device.

use crate::{PlaceError, RowError};
use moonlet::{Digit, Size, Type};
use moonlet_split::Machine;
use std::collections::HashSet;
use std::ops::Range;

/// The size of the whole value along every axis, padding included.
pub fn whole_shape(ty: &Type) -> Result<Vec<usize>, PlaceError> {
    let none = |s: Size| if s.bound().is_some() { PlaceError::SizeAtStart { ty: ty.clone().into() } } else { PlaceError::NoSize { ty: ty.clone().into() } };
    ty.axes.iter().map(|a| a.size.cells().ok_or_else(|| none(a.size))).collect()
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

/// The rows of a table that `update` has written, so that it writes none twice.
///
/// ```
/// let mut written = moonlet_runtime::RowsOnce::default();
/// assert_eq!(written.row(2.0, 4, &[], || "the cell [0] of ids".to_string()), Ok(2));
/// let e = written.row(2.0, 4, &[], || "the cell [1] of ids".to_string()).unwrap_err();
/// assert_eq!(e.to_string(), "the cell [1] of ids is 2, as is one before it, but each row can be written only once");
/// ```
#[derive(Debug, Default)]
pub struct RowsOnce(HashSet<(Vec<usize>, usize)>);

impl RowsOnce {
    /// Like [`row`], and an error if it was asked for that row before. `beside` is the place along the axes that the numbers and the table
    /// both have: other numbers there are for other rows.
    pub fn row(&mut self, id: f64, rows: usize, beside: &[usize], cell: impl Fn() -> String) -> Result<usize, RowError> {
        let row = row(id, rows, &cell)?;
        if self.0.insert((beside.to_vec(), row)) { Ok(row) } else { Err(RowError::Twice { cell: cell(), row }) }
    }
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

/// The part of an axis with `size` cells that `device` has if the axis is split over `split`.
pub(crate) fn cells(machine: &Machine, size: usize, split: &[Digit], device: usize) -> Result<Range<usize>, PlaceError> {
    let (pieces, k) = (machine.pieces(split)?, machine.piece(split, device)?);
    if !size.is_multiple_of(pieces) {
        return Err(PlaceError::Pieces { cells: size, pieces });
    }
    let n = size / pieces;
    Ok(k * n..(k + 1) * n)
}
