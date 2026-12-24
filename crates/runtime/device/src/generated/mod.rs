//! What the source that `moonlet build` writes calls.
//!
//! - `program`: `main`, and what a line needs
//! - `slot`: where a value is kept

mod program;
mod slot;

pub use program::{at, id, main, main_sized, round, Device, Load, Program};
pub use slot::Slot;
