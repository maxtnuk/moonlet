//! What stops a command: wrong usage, files, and the errors of the libraries. The text of an error contains that of the error
//! behind it, so only the text is printed.

use crate::USAGE;
use moonlet::error::{ParseError, TopologyError};
use moonlet::{Name, Sizes, Type};
use moonlet_codegen::BuildError;
use moonlet_device::OptionsError;
use moonlet_runtime::{AssembleError, CodecError, NpyError, PlaceError};
use moonlet_split::MachineError;
use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{USAGE}")]
    Usage,
    #[error("--device-program needs <kind>=<file>: {given}")]
    DeviceProgram { given: String },
    #[error("--device-program names the same kind twice: {given}")]
    KindTwice { given: String },
    #[error("--random needs numbers, such as 1 or 1,2,3: {given}")]
    Random { given: String },
    #[error("--random has a seed twice: {given}")]
    SeedTwice { given: String },
    #[error("moonlet time takes one seed")]
    OneSeed,
    #[error("--tolerance needs a number from 0 to less than 1: {given}")]
    Tolerance { given: String },
    #[error("--repeat needs a number of runs: {given}")]
    Repeat { given: String },
    #[error("{option} needs {other}")]
    Together { option: &'static str, other: &'static str },
    #[error("there is no pass {name}. There is {}", .known.join(", "))]
    Pass { name: String, known: Vec<String> },
    #[error("{file} does not say what it belongs to. It needs two lines at the top: use <name>.logical.moonlet and use <name>.topo.moonlet")]
    NoUse { file: String },
    #[error("{} already exists, not written", .path.display())]
    Exists { path: PathBuf },

    #[error("{path}: {error}", path = .path.display())]
    Io { path: PathBuf, error: io::Error },
    #[error("{file}: {error}")]
    File { file: String, error: Box<Error> },
    #[error("device {device}: {error}")]
    Device { device: usize, error: Box<Error> },
    /// Mistakes in a logical file or a placement, each with the line that has it.
    #[error("{shown}")]
    Mistakes { shown: String },

    // running a system
    #[error("no device of this run is a {kind}")]
    NoSuchKind { kind: Name },
    #[error("cannot find this program: {error}")]
    Myself { error: io::Error },
    #[error("executables cannot have sizes that are known only when they start yet, here {sizes}. Leave out --built")]
    BuiltSizes { sizes: Sizes },
    #[error("{} is missing; moonlet build writes it", .file.display())]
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
    #[error("no device returns a value")]
    NothingReturned,
    #[error("there is no such device; there are {devices}")]
    NoDevice { devices: usize },
    #[error("{error} (devices counted within {program})")]
    Within { program: Name, error: Box<AssembleError> },

    // comparing and measuring
    #[error("{name}: the input {input} is loaded as {one} and as {other}")]
    TwoTypes { name: String, input: String, one: String, other: String },
    #[error("the name of the folder is not Unicode")]
    FolderName,
    #[error("not Unicode")]
    NotUnicode,
    /// The systems do not have the same inputs and the same kind of result.
    #[error("{}", .wrong.join("; "))]
    NotComparable { wrong: Vec<String> },
    #[error("{which} did not run: {error}")]
    DidNotRun { which: &'static str, error: Box<Error> },
    #[error("an axis has no size: {ty}")]
    NoSize { ty: Box<Type> },
    /// It has only an upper bound.
    #[error("the size of an axis is known only when the program starts: {ty}")]
    SizeAtStart { ty: Box<Type> },
    #[error("the clocks of the devices disagree: device {device} came {late} ns after the end")]
    Clocks { device: usize, late: u64 },
    #[error("{line}: {error}")]
    Line { line: String, error: Box<Error> },
    #[error("device {device} does not have {line}")]
    NoLine { device: usize, line: String },
    #[error("{} is not complete", .file.display())]
    NotComplete { file: PathBuf },

    // the libraries
    #[error(transparent)]
    Parse(Box<ParseError>),
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    Split(Box<moonlet_split::Error>),
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Compile(Box<moonlet_compile::Failure>),
    #[error(transparent)]
    Source(Box<moonlet_codegen::Error>),
    #[error(transparent)]
    Build(#[from] BuildError),
    #[error(transparent)]
    Runtime(#[from] moonlet_runtime::Error),
    #[error(transparent)]
    Npy(#[from] NpyError),
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error(transparent)]
    Assemble(#[from] AssembleError),
    #[error(transparent)]
    Options(#[from] OptionsError),
    #[error(transparent)]
    Run(#[from] moonlet_device::Error),
}

/// Errors that are too large to be part of every result.
macro_rules! boxed {
    ($($variant:ident: $error:ty),*) => {
        $(impl From<$error> for Error {
            fn from(e: $error) -> Error {
                Error::$variant(e.into())
            }
        })*
    };
}

boxed!(Parse: ParseError, Split: moonlet_split::Error, Compile: moonlet_compile::Failure, Source: moonlet_codegen::Error);

impl Error {
    /// An error in what a file says.
    pub fn file<E: Into<Error>>(file: &str) -> impl Fn(E) -> Error {
        move |e| Error::File { file: file.to_string(), error: Box::new(e.into()) }
    }

    pub fn device<E: Into<Error>>(device: usize) -> impl Fn(E) -> Error {
        move |e| Error::Device { device, error: Box::new(e.into()) }
    }

    pub fn io(path: impl Into<PathBuf>) -> impl FnOnce(io::Error) -> Error {
        move |error| Error::Io { path: path.into(), error }
    }
}
