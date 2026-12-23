//! Devices with memory of their own, and the values that are in it.
//!
//! - `device`: [`Device`] and [`Store`], which such a device implements
//! - `view` and `share`: where cells are, and how much of a memory a device may use
//! - `held`: all values during a run, on the host or in a store. `execute` works with these
//! - `stored`: one instruction in a store. `moves` finds those that need nothing but copies

mod device;
mod held;
mod moves;
mod share;
mod stored;
mod view;

pub use device::{Buffer, Device, Room, Store};
pub(crate) use held::{Held, Memories};
pub use moves::{pad_cells, trim_cells};
pub(crate) use moves::operand;
pub use share::Share;
pub(crate) use stored::{once, supports, whole};
pub use view::{Along, View};
