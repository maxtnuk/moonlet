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

mod arith;
mod compute;
mod count;
mod filled;
mod fit;
mod inputs;
mod ir;
mod linear;
mod log;
mod made;
mod names;
mod norm;
mod number;
mod piece;
mod point;
mod replay;
mod rotate;
mod rows;
mod through;
mod run;
mod views;

pub use inputs::{inputs, Input};

use moonlet::error::{ParseError, UnrollError};
use moonlet::ops::Instructions;
use moonlet::System;
use moonlet_split::MachineError;
use std::fmt;
use thiserror::Error;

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

/// Why a log and a system cannot be compared at all.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{file}:{line}: {reason}")]
    Log { file: String, line: usize, reason: LogReason },
    #[error("the system has {devices} devices, and there are logs of {logs} ranks")]
    Devices { devices: usize, logs: usize },
    #[error("there must be one log for each of the ranks 0 … {last}, all from one run")]
    Ranks { last: usize },
    #[error("the log of rank {rank} waits for work {work}, which it did not begin")]
    Work { rank: usize, work: usize },
    /// Of the system.
    #[error("{at}: {what}, which is not supported here yet")]
    Unsupported { at: String, what: String },
    #[error(transparent)]
    Same(#[from] moonlet_same::Unclear),
    #[error(transparent)]
    Unroll(#[from] UnrollError),
    #[error(transparent)]
    Split(Box<moonlet_split::Error>),
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Parse(Box<ParseError>),
}

impl From<moonlet_split::Error> for Error {
    fn from(e: moonlet_split::Error) -> Error {
        Error::Split(e.into())
    }
}

impl From<ParseError> for Error {
    fn from(e: ParseError) -> Error {
        Error::Parse(e.into())
    }
}

/// What is wrong with a line of a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum LogReason {
    #[error("this is not a log of this version, which begins with `moonlet log 1`")]
    Title,
    #[error("the log does not say which rank it is from")]
    NoRank,
    #[error("this line is not in a form that is known")]
    Line,
}

/// Compares the logs of all ranks, each a name for errors and a text, with a system, which must have no violations. Rank k is device k.
/// `known` are the instructions of the system.
pub fn follow(system: &System, logs: &[(String, String)], known: &Instructions) -> Result<Answer, Error> {
    let program = ir::Program::of(system, known)?;
    run::Run::new(&program, logs_of(&program, logs)?).answer()
}

/// The logs in the order of the ranks, of which there must be one for each device.
fn logs_of(program: &ir::Program, logs: &[(String, String)]) -> Result<Vec<log::Log>, Error> {
    let mut logs = logs.iter().map(|(file, text)| log::parse(file, text)).collect::<Result<Vec<_>, _>>()?;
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
