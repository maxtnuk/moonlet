//! Devices that stay, and run their programs again and again.
//!
//! - `serve`: the side of the device, and what the two sides tell each other
//! - `running`: [`Running`], the side of the program that started them

mod running;
mod serve;

pub use running::{Running, StepsError, Stopper};
pub(crate) use serve::start;
