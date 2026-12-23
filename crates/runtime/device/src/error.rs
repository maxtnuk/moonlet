//! Why a device cannot start, or did not finish.

use moonlet::ParseError;
use moonlet_runtime::{CodecError, NpyError, Reason};
use moonlet_split::{Fingerprint, SYSTEM};
use moonlet_tcp::TcpError;
use std::io;
use std::path::PathBuf;
use thiserror::Error;

/// Wrong usage: the options of a device do not say what to do.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OptionsError {
    /// The text says how the program is used.
    #[error("{0}")]
    Usage(String),
    #[error("--timeout needs a number of seconds: {text}")]
    Timeout { text: String },
    #[error("not an address such as 127.0.0.1:4000: {text}")]
    Address { text: String },
    #[error("not a device number: {text}")]
    Device { text: String },
    #[error("an executable is one device: --device is missing")]
    NoDevice,
    /// The fingerprint in a [`Program`](crate::Program) is not one.
    #[error(transparent)]
    Source(#[from] moonlet_split::Error),
}

/// Why a run failed on a device, or could not begin.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The program failed, or what communicates for it.
    #[error(transparent)]
    Program(Reason),
    /// An instruction of generated code failed.
    #[error("{line}: {reason}")]
    Line { line: &'static str, reason: Reason },
    /// Before the program starts: something that the backend does not support, or wrong inputs.
    #[error(transparent)]
    Runtime(#[from] moonlet_runtime::Error),
    /// The inputs do not say one size for an axis with an upper bound, or one that is allowed.
    #[error(transparent)]
    Sizes(#[from] moonlet::SizesError),
    #[error(transparent)]
    Tcp(#[from] TcpError),
    #[error(transparent)]
    Npy(#[from] NpyError),
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error("{}: {error}", .path.display())]
    Io { path: PathBuf, error: io::Error },
    #[error("{} already exists", .file.display())]
    Exists { file: PathBuf },
    /// Something has the name of what should be new.
    #[error("{} already exists, not written", .path.display())]
    NotWritten { path: PathBuf },

    /// The files of a folder do not fit together. `dir` is the name that was given for errors.
    #[error("{dir}: {error}")]
    Files { dir: String, error: Box<moonlet_split::Error> },
    #[error(transparent)]
    Parse(#[from] ParseError),
    #[error("{dir}: made by an older moonlet split: it has {found} instead of {SYSTEM}. Split it again: moonlet split {} -o <new folder>", .old.display())]
    OldFolder { dir: String, found: &'static str, old: PathBuf },
    #[error("nothing is returned")]
    NothingReturned,
    #[error("there is no such device; there are {devices}")]
    NoDevice { devices: usize },
    #[error("this executable was built from another system: its fingerprint is {found}, expected is {expected}")]
    OtherSystem { found: Fingerprint, expected: String },
    #[error("this executable is the program of other devices: {}", .runs.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "))]
    OtherDevices { runs: Vec<usize> },
}
