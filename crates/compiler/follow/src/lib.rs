//! Whether a run in another framework, such as PyTorch, did what a system IR says.
//!
//! Every rank writes a log: its operations, with the tensors that they read and make, and its collectives. [`follow`] follows each from the
//! inputs, which the program names. A tensor is taken for a value of the system only if it was computed in the same way from the
//! same values; [`moonlet_same::Whole`] decides that. Names, shapes and the order of the operations are never used to guess. Collectives
//! are paired as they met: by group, and by their number within it.
//!
//! An answer that something matches rests on the log: that it has all operations, and that the inputs have the cells that the program says.
//! If the program does not say which piece of an input a rank has, it is taken for the piece that the system gives this device, and
//! [`Input::said`] is `false`. Then the ranks could also have other pieces, which only their cells show.
//!
//! ```text
//! log      what a rank wrote                     system   what the system says, in the form that a run is compared with
//! inputs   how the inputs of both fit together   cells    numbers, each with how far a run can be from it
//! piece    which cells of a value a tensor has
//! compute  what one operation makes, as a value of the system
//! replay   what a run makes, cell by cell, if that is not known
//! run      all ranks together: uses all others, and gives the answer
//! ```

mod cells;
mod compute;
mod error;
mod inputs;
mod log;
mod piece;
mod replay;
mod run;
mod system;

pub use error::{Error, LogReason};
pub use inputs::{inputs, Input};

use moonlet::ops::Instructions;
use moonlet::System;
use std::fmt;

/// What [`follow`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// Every rank computed its result as the system says, with the same communication and no other. With what is good to know.
    Matches(Vec<String>),
    /// A rank does something that the system does not say. The values can be the same by chance.
    Different(Vec<Finding>),
    /// Something is not understood, which is said here, but every result has the cells of the system for a few random inputs. That is no proof.
    LooksEqual(Vec<Finding>),
    /// It cannot be told, and why.
    Unclear(Vec<Finding>),
}

/// Something in the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// Whether it is a difference, or something that is not known.
    pub sure: bool,
    /// The ranks that do it.
    pub ranks: Vec<usize>,
    /// The line of the source, such as `train.py:12`. Empty if there is none.
    pub place: String,
    pub text: String,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let ranks: Vec<String> = self.ranks.iter().map(|r| r.to_string()).collect();
        let place = if self.place.is_empty() { String::new() } else { format!(", {}", self.place) };
        write!(f, "rank {}{place}: {}", ranks.join(" "), self.text)
    }
}

/// Compares the logs of all ranks, each a name for errors and a text, with a system, which must have no violations. Rank k is device k.
/// `known` are the instructions of the system.
pub fn follow(system: &System, logs: &[(String, String)], known: &Instructions) -> Result<Answer, Error> {
    let program = system::Program::of(system, known)?;
    run::Run::new(&program, logs_of(&program, logs)?).answer()
}

/// The logs in the order of the ranks, of which there must be one for each device.
fn logs_of(program: &system::Program, logs: &[(String, String)]) -> Result<Vec<log::Log>, Error> {
    let mut logs = logs.iter().map(|(file, text)| log::parse::parse(file, text)).collect::<Result<Vec<_>, _>>()?;
    if logs.len() != program.devices {
        return Err(Error::Devices { devices: program.devices, logs: logs.len() });
    }
    logs.sort_by_key(|l| l.rank);
    if logs.iter().enumerate().any(|(k, l)| l.rank != k || l.ranks != logs.len()) {
        return Err(Error::Ranks { last: logs.len() - 1 });
    }
    Ok(logs)
}

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
