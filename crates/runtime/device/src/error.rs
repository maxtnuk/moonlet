//! Why a device cannot start, or did not finish.

use crate::StepsError;
use moonlet::{Name, ParseError};
use moonlet_runtime::{AssembleError, CodecError, NpyError, Reason};
use moonlet_split::{Fingerprint, DEVICES, SYSTEM};
use moonlet_tcp::TcpError;
use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;
use thiserror::Error;

/// Wrong usage: the options of a device do not say what to do.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OptionsError {
    /// The text says how the program is used.
    #[error("{0}")]
    Usage(String),
    #[error("`--timeout` needs a number of seconds: {text}")]
    Timeout { text: String },
    #[error("not an address such as 127.0.0.1:4000: {text}")]
    Address { text: String },
    #[error("not a device number: {text}")]
    Device { text: String },
    /// The folder of a whole run has to be new.
    #[error("{} already exists, not written", .path.display())]
    Exists { path: PathBuf },
    #[error("an executable is one device: `--device` is missing")]
    NoDevice,
    /// The fingerprint in a [`Program`](crate::Program) is not one.
    #[error(transparent)]
    Source(#[from] moonlet_split::Error),
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// The program failed, or what communicates for it.
    #[error(transparent)]
    Program(Reason),
    /// A line of generated code failed.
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

    /// `dir` is the name that was given for errors.
    #[error("{dir}: {error}")]
    Files { dir: String, error: Box<moonlet_split::Error> },
    #[error(transparent)]
    Parse(#[from] ParseError),
    /// The folder can also be from an older `moonlet split`, which gave the file another name.
    #[error("{dir}: there is no `{DEVICES}`, which says which program each device runs. An older `moonlet split` called it something else. Split the plan again: `moonlet split {}`", .system.display())]
    NoDevices { dir: String, system: PathBuf },
    #[error("{dir}: made by an older `moonlet split`: it has `{found}` instead of `{SYSTEM}`. Split it again: `moonlet split {}`", .old.display())]
    OldFolder { dir: String, found: &'static str, old: PathBuf },
    #[error("the program of this device gave {found} values, but returns {expected}")]
    Results { found: usize, expected: usize },
    #[error("nothing is returned")]
    NothingReturned,
    #[error("there is no such device; there are {devices}")]
    NoDevice { devices: usize },
    #[error("this executable was built from another plan: its fingerprint is {found}, expected is {expected}")]
    OtherSystem { found: Fingerprint, expected: String },
    #[error("this executable is the program of other devices: {}", .runs.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "))]
    OtherDevices { runs: Vec<usize> },

    /// Devices that stay ([`Running`](crate::Running)) failed, or were given something wrong.
    #[error(transparent)]
    Steps(#[from] StepsError),

    // the errors of a run that starts all devices on this computer
    #[error("no device of this run is a `{kind}`")]
    NoSuchKind { kind: String },
    #[error("device {device}: {error}")]
    Device { device: usize, error: Box<Error> },
    #[error("cannot find this program: {error}")]
    Myself { error: io::Error },
    #[error("{} is missing; `moonlet build` writes it", .file.display())]
    NotBuilt { file: PathBuf },
    #[error("cannot start device {device} ({}): {error}", .file.display())]
    Start { device: usize, file: PathBuf, error: io::Error },
    #[error("device 0 has no output")]
    NoOutput,
    #[error("{error}")]
    Output { error: io::Error },
    #[error("device {device}: {error}")]
    Wait { device: usize, error: io::Error },
    /// Every device has said why on standard error.
    #[error("the run failed: {}", .devices.iter().map(|(d, s)| format!("device {d} ({s})")).collect::<Vec<_>>().join(", "))]
    Failed { devices: Vec<(usize, ExitStatus)> },
    #[error(transparent)]
    Assemble(#[from] AssembleError),
    #[error("{error} (devices counted within `{program}`)")]
    Within { program: Name, error: Box<AssembleError> },
    /// The program of a device started the devices again, instead of being one.
    #[error("this process was started as one device, so it cannot start all of them: its main function has to call moonlet_device::interpret or interpret_with")]
    StartedAsDevice,
}

impl Error {
    /// Whether a device only fails because another one has said that it failed.
    pub(crate) fn is_from_another(&self) -> bool {
        let stopped = |e: &TcpError| matches!(e, TcpError::Stopped { .. });
        match self {
            Error::Tcp(e) => stopped(e),
            Error::Runtime(moonlet_runtime::Error::Line { reason, .. }) => reason.downcast_ref().is_some_and(stopped),
            _ => false,
        }
    }
}
