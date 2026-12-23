//! All devices of a system on this computer, one process each.
//!
//! - `start`: [`Start`], what a device is, and the processes that were started. [`stay`](crate::stay) uses it too
//! - `all`: [`Parts::run_all`](crate::Parts::run_all), which waits until all have ended, and puts their results together
//! - `report`: the same with the lines that `moonlet run` prints

mod all;
mod report;
mod start;

pub use report::{run_all, say_imitated};
pub use start::Start;
pub(crate) use start::{process, Process, Started, GRACE};
