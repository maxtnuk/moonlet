//! The errors of the crate.

use moonlet::counted;
use moonlet::error::{ParseError, UnrollError};
use moonlet_split::MachineError;
use thiserror::Error;

/// Why a log and a system cannot be compared at all.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{file}:{line}: {reason}")]
    Log { file: String, line: usize, reason: LogReason },
    /// `line` is `view gives [4, 3] from [4, 4]`, which PyTorch would not write.
    #[error("{file}:{at}: {line}: {reason}")]
    Shapes { file: String, at: usize, line: String, reason: ShapeReason },
    #[error("the plan has {}, and the recording is of {}", counted(*.devices, "device"), counted(*.logs, "rank"))]
    Devices { devices: usize, logs: usize, help: Option<String> },
    #[error("a recording needs one file for each of the ranks 0 … {last}, all from one run")]
    Ranks { last: usize, help: Option<String> },
    #[error("in the recording, rank {rank} waits for work {work}, which it did not begin")]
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
    #[error(transparent)]
    Trace(#[from] crate::trace::Error),
}

impl Error {
    /// How to repair it, if that can be said for sure. `Display` does not show it.
    pub fn help(&self) -> Option<&str> {
        match self {
            Error::Devices { help, .. } | Error::Ranks { help, .. } => help.as_deref(),
            Error::Log { reason: LogReason::Title, .. } => Some("record the program again, with `moonlet.torch.Recorder` of this version"),
            _ => None,
        }
    }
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
    #[error("this is not a recording of this version, which begins with `moonlet recording 1`")]
    Title,
    #[error("the recording does not say which rank it is from")]
    NoRank,
    #[error("this line is not in a form that is known")]
    Line,
    #[error("a group has a rank twice, or one that the run does not have")]
    Group,
}

/// Why an operation does not make tensors of these shapes.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ShapeReason {
    #[error("{} are not {read}", counted(*.made, "entry"))]
    Entries { made: usize, read: usize },
    #[error("it would be {0}")]
    Other(String),
    #[error("it would be {}", counted(*.0, "tensor"))]
    Tensors(usize),
    #[error("{0} and {1} are not the same size")]
    Sizes(usize, usize),
    #[error("{} are not {}", counted(*.0, "dimension"), .1)]
    Dimensions(usize, usize),
    /// Of the argument with this name.
    #[error("{0} cannot be this number")]
    Argument(String),
    #[error("there is no dimension {0}")]
    Dimension(i64),
    #[error("there is no entry {0} among {1}")]
    Entry(i64, usize),
}
