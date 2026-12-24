//! What stops a command: wrong usage, files, and the errors of the libraries. The text of an error contains that of the error
//! behind it, so only the text is printed.

use moonlet::error::{FilledError, GroupError, ParseError, TopologyError, UnrollError};
use moonlet::verify::SystemFinding;
use moonlet::{InstrRef, Type};
use moonlet_codegen::BuildError;
use moonlet_device::OptionsError;
use moonlet_runtime::{AssembleError, CodecError, NpyError, PlaceError};
use moonlet_split::MachineError;
use std::io;
use std::path::PathBuf;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    /// How to call the command is printed after it.
    #[error("{why}")]
    Usage { why: String },
    #[error("{file}: the end of the name must say what this is: .logical.moonlet for a model, .topo.moonlet for a topology, .place.moonlet for a placement, or .system.moonlet for a plan{}", .right.as_ref().map_or(String::new(), |r| format!(". Call it {r}")))]
    Kind { file: String, right: Option<String> },
    #[error("{file} is {kind}, and not {wanted}")]
    OtherKind { file: String, kind: &'static str, wanted: &'static str },
    #[error("--device-program needs <kind>=<file>: {given}")]
    DeviceProgram { given: String },
    #[error("--device-program names the same kind twice: {given}")]
    KindTwice { given: String },
    #[error("--random needs numbers, such as 1 or 1,2,3: {given}")]
    Random { given: String },
    #[error("--random has a seed twice: {given}")]
    SeedTwice { given: String },
    #[error("--times takes one seed")]
    OneSeed,
    #[error("--tolerance needs a number from 0 to less than 1: {given}")]
    Tolerance { given: String },
    #[error("the plan has {count} violations, so nobody can say what a line is for; the first is {first}")]
    WhyBroken { count: usize, first: Box<SystemFinding> },
    #[error("there is no line {id}; the lines that communicate are {}", if .known.is_empty() { "none" } else { .known })]
    WhyNoLine { id: String, known: String },
    #[error("several lines have the name {id}; give the program or the loop too: {all}")]
    WhySeveral { id: String, all: String },
    #[error("{line} is in a loop over layers, so give the number of a round: {rounds}")]
    WhyRound { line: Box<InstrRef>, rounds: String },
    #[error("one device has the value of this line, and SPEC has no rule yet for what the others have before and after: {line}")]
    WhyRoot { line: String },
    #[error("this line is not communication, every device does it by itself: {line}")]
    WhyAlone { line: String },
    #[error("a placement is for one program without a name, and this file has others")]
    WhyPrograms,
    #[error("{file} is for other devices than the placement: {here}, and not {there} as in {topology}")]
    WhyDevices { file: String, here: String, topology: String, there: String },
    #[error("{file} was not made from {placement}: it computes something else than the model\n{why}")]
    WhyOther { file: String, placement: String, why: String },
    #[error("--device needs the number of a device: {given}")]
    DeviceNumber { given: String },
    #[error("--width needs a number of columns: {given}")]
    Width { given: String },
    #[error("--repeat needs a number of runs: {given}")]
    Repeat { given: String },
    #[error("--threads needs a number from 1: {given}")]
    Threads { given: String },
    #[error("{option} needs {other}")]
    Together { option: &'static str, other: &'static str },
    #[error("there is no pass {name}. There is {}", .known.join(", "))]
    Pass { name: String, known: Vec<String> },
    /// Which model, topology and placement are meant. It says what to do too.
    #[error("{shown}")]
    Unclear { shown: String },
    #[error(transparent)]
    Output(#[from] crate::bundle::OutputError),

    #[error("{path}: {error}", path = .path.display())]
    Io { path: PathBuf, error: io::Error },
    #[error("{file}: {error}")]
    File { file: String, error: Box<Error> },
    #[error("device {device}: {error}")]
    Device { device: usize, error: Box<Error> },
    /// Mistakes in a logical file or a placement, each with the line that has it.
    #[error("{shown}")]
    Mistakes { count: usize, shown: String },

    #[error("no file in {} ends in .log. A program writes one for each rank with moonlet.torch", .folder.display())]
    NoLogs { folder: PathBuf },

    /// Found by comparing the result with the model.
    #[error("the result does not compute what the model says, which is a mistake of the compiler and not of the input. It is not written; --no-same writes it\n{shown}")]
    Miscompiled { shown: String },

    // running a system
    #[error("there is no such device; there are {devices}")]
    NoDevice { devices: usize },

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
    Unroll(#[from] UnrollError),
    #[error(transparent)]
    Filled(#[from] FilledError),
    #[error(transparent)]
    Group(#[from] GroupError),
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
    #[error(transparent)]
    View(#[from] moonlet_view::Error),
    #[error(transparent)]
    Constants(#[from] moonlet_cost::models::ConstantsError),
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
