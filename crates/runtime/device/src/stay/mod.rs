//! Devices that stay, and run their programs again and again.
//!
//! - `words`: what the two sides tell each other
//! - `serve`: the side of the device
//! - `running`: [`Running`], the side of the program that started them. `talks` has what it says to them

mod running;
mod serve;
mod talks;
mod words;

pub use running::{Running, StepsError};
pub(crate) use serve::start;
pub use talks::Stopper;
