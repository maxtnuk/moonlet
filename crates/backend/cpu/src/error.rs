//! Why an instruction cannot be computed.

use moonlet::error::OpError;
use moonlet::{Name, Type, ValueName};
use moonlet_runtime::PlaceError;
use std::ops::Range;
use thiserror::Error;

/// Why there are no loops for an instruction as a device sees it.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PlanError {
    #[error(transparent)]
    Op(#[from] OpError),
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error(transparent)]
    Runtime(#[from] moonlet_runtime::Error),

    #[error("a range condition on the new axis is not implemented")]
    Range,
    #[error("rename needs <old axis>→<new axis>")]
    NoRenaming,
    #[error("`{axis}` has {cells} cells, which cannot be cut into two halves")]
    Halves { axis: Name, cells: usize },

    #[error("there is no operand {number}")]
    NoOperand { number: usize },
    #[error("`{value}` is read with other axes than it has: `{ty}`")]
    OtherAxes { value: ValueName, ty: Box<Type> },
    #[error("the axis `{axis}` is there twice, so its name does not say which one is meant: `{ty}`")]
    AxisTwice { axis: Name, ty: Box<Type> },
    #[error("no operand has the axis `{axis}`")]
    NoAxis { axis: Name },
    /// The operands and the result have different cells of an axis on this device.
    #[error("the pieces do not fit together: the cells {:?} and {:?} of `{axis}`", .cells[0], .cells[1])]
    Cells { axis: Name, cells: Box<[Range<usize>; 2]> },
    /// An axis that is summed is in the result, or one that is not summed is missing there.
    #[error("the axis `{axis}` must {}be in the result", if *.made { "not " } else { "" })]
    Result { axis: Name, made: bool },

    /// The attribute of an `unflatten`, `flatten`, `cut` or `join`.
    #[error("`{attribute}` does not say which axes belong together")]
    NoRegrouping { attribute: String },
    #[error("there is no axis `{axis}`")]
    NoSuchAxis { axis: Name },
    /// An axis is taken apart or put together, and this device would need cells of others.
    #[error("this device has the cells {cells:?} of `{axis}`, which are not the cells that it has of {}", .several.iter().map(|n| n.as_str()).collect::<Vec<_>>().join(", "))]
    OtherCells { axis: Name, cells: Range<usize>, several: Vec<Name> },
    #[error("`{axis}` has {entries} entries here, so there is no {index}, counted from 0")]
    NoEntry { axis: Name, entries: usize, index: usize },

    #[error("`{axis}` has {cells} cells, but the operands have {together} together")]
    Together { axis: Name, cells: usize, together: usize },

    #[error("the table has no axis `{axis}`")]
    NoTableAxis { axis: Name },
    #[error("the axis `{axis}` of the table is also one of the ids, so its name does not say which one is meant")]
    TableAxisInIds { axis: Name },
    #[error("the axis `{axis}` has no size")]
    NoSize { axis: Name },
    /// The axis has only an upper bound.
    #[error("the size of the axis `{axis}` is known only when the program starts")]
    SizeAtStart { axis: Name },
}
