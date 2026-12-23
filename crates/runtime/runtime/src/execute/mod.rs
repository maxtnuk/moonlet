//! A device goes through its program.
//!
//! - `checks`: what can be known before
//! - `ready`: [`Ready`], one run, line by line. `line`, `rounds` and `uses` say what a line is, what it sees in a loop, and which values it is the last to read
//! - `steps`: [`Steps`], one run after the other
//! - `watch`: [`Watch`], which is told about every line

mod checks;
mod line;
mod ready;
mod rounds;
mod steps;
mod uses;
mod watch;

pub use checks::unsupported;
pub use line::moved;
pub use ready::{prepare, Ready};
pub(crate) use rounds::{source, Round};
pub use steps::{Carry, Steps};
pub use uses::{last_uses, last_uses_inside};
pub use watch::Watch;
