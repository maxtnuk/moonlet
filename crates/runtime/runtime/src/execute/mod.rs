//! A device goes through its program.
//!
//! - `checks`: what can be known before
//! - `ready`: [`Ready`], one run, line by line. `line`, `rounds` and `uses` say what a line is, what it sees in a loop, and which values it is the last to read
//! - `talk`: what one line sends and receives
//! - `overlap`: one run that computes while it communicates; `queues` says which line waits for which
//! - `steps`: [`Steps`], one run after the other
//! - `watch`: [`Watch`], which is told about every line

mod checks;
mod line;
mod ready;
mod overlap;
mod queues;
mod rounds;
mod steps;
mod talk;
mod uses;
mod watch;

pub use line::moved;
pub use ready::Ready;
pub use steps::{Carry, Steps};
pub use uses::last_uses_inside;
pub use watch::Watch;
