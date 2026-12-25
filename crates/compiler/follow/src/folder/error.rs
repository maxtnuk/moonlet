use moonlet_runtime::{CodecError, NpyError, PlaceError};
use std::io;
use std::path::PathBuf;
use thiserror::Error;

/// Why a folder with logs cannot be read, or the whole inputs that were given for it.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{path}: {error}", path = .path.display())]
    Io { path: PathBuf, error: io::Error },
    #[error("no file in {} ends in .log. A program writes one for each rank with moonlet.torch", .folder.display())]
    NoLogs { folder: PathBuf },
    #[error("there is {}, and no {}. For times, every rank needs a trace; without times, remove those that are there", .there.display(), .missing.display())]
    NoTrace { there: PathBuf, missing: PathBuf },
    /// The logs do not fit together, or one of them cannot be read.
    #[error("{folder}: {error}", folder = .folder.display())]
    Logs { folder: PathBuf, error: Box<crate::Error> },
    #[error(transparent)]
    Follow(#[from] crate::Error),
    #[error(transparent)]
    Npy(#[from] NpyError),
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error("the plan has no input {input}. It has {}", .inputs.join(", "))]
    NoInput { input: String, inputs: Vec<String> },
    /// Files of a folder with the whole inputs.
    #[error("{} has no {} for the inputs of the plan. {}\n  help: {help}", .folder.display(), listed(.missing), files(.there))]
    NoFiles { folder: PathBuf, missing: Vec<String>, there: Vec<String>, help: String },
    #[error("the whole input {input} was not given")]
    NotGiven { input: String },
    #[error("the whole input {input} has the shape {found:?}, and {expected:?} in the plan")]
    Shape { input: String, found: Vec<usize>, expected: Vec<usize> },
    #[error("the whole input {input} is larger than {expected:?}, and the cells after that are not all 0")]
    Padding { input: String, expected: Vec<usize> },
    #[error("the whole input {input}: {error}")]
    Value { input: String, error: CodecError },
}

fn listed(names: &[String]) -> String {
    names.iter().map(|n| format!("{n}.npy")).collect::<Vec<_>>().join(", ")
}

fn files(there: &[String]) -> String {
    if there.is_empty() { "No file there ends in .npy".into() } else { format!("It has {}", listed(there)) }
}

impl Error {
    pub(super) fn io(path: impl Into<PathBuf>) -> impl FnOnce(io::Error) -> Error {
        move |error| Error::Io { path: path.into(), error }
    }
}
