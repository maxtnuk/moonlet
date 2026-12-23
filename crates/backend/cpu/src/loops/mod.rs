//! The loops of every instruction on one device, or why it is not possible, and what the interpreter computes in them. `moonlet-codegen` writes
//! its source from the same loops, so that both add in the same order.
//!
//! [`Plan`] goes through the cells of several arrays at once. The others are what an instruction needs besides: [`Lines`] and [`Best`] all cells
//! along an axis, [`Applied`] a number, [`Selected`] a place to begin, and [`Lookup`] and [`Update`] the rows of a table.

mod cells;
mod lines;
mod lookup;
mod plan;
mod regroup;
mod select;

pub use lines::{Applied, Best, Lines};
pub use lookup::{Lookup, Update};
pub use plan::{Loop, Plan};
pub use select::Selected;
