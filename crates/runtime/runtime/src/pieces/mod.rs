//! Which cells of a whole value a device has.
//!
//! - `place`: the block of a device
//! - `inputs`: the blocks of the inputs, from a folder or from memory
//! - `assemble`: the whole value from the blocks of all devices

mod assemble;
mod inputs;
mod place;

pub use assemble::assemble;
pub use inputs::{check_inputs, input, input_name, loads, pieces, Inputs, Needed, Piece};
pub use place::{block, row, whole_shape, Block, RowsOnce};
pub(crate) use place::{actual, cells};
