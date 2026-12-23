//! The errors of the crate.

use moonlet::error::{ParseError, UnrollError};
use moonlet_split::MachineError;
use thiserror::Error;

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
