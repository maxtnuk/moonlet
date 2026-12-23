//! Why there is no source, or no executable. An error whose text already contains that of another one does not give it as its
//! [`source`](std::error::Error::source), so a chain of errors never says anything twice.

use moonlet::error::{OpError, ParseError};
use moonlet::{InstrRef, SizesError, ValueName};
use moonlet_cpu::PlanError;
use moonlet_runtime::{Block, EntryError, PlaceError, Reason, Unsupported};
use moonlet_split::{MachineError, PROGRAM};
use std::io;
use std::path::PathBuf;
use std::process::ExitStatus;
use thiserror::Error;

/// Why there is no source for the programs of a folder.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// All instructions that cannot be built, of all programs.
    #[error("{} instructions cannot be built:{}", .lines.len(), .lines.iter().map(|l| format!("\n  {l}")).collect::<String>())]
    Unsupported { lines: Vec<Refused> },
    /// The files do not fit together.
    #[error(transparent)]
    Files(#[from] moonlet_split::Error),
    #[error(transparent)]
    Parse(#[from] ParseError),
    #[error("nothing is returned")]
    NothingReturned,
    #[error("{program}{PROGRAM}: {reason}")]
    Program { program: String, reason: Box<Error> },
    /// The reason is what an [`Emitter`](crate::Emitter) gave, or an error of this crate.
    #[error("{line}: {reason}")]
    Line { line: InstrRef, reason: Reason },

    #[error(transparent)]
    Entry(#[from] EntryError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Runtime(#[from] moonlet_runtime::Error),
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Op(#[from] OpError),
    #[error("the runtime has no such communication; whoever builds can add it (moonlet_codegen::Emitters::add_exchange)")]
    NoExchange,

    #[error("the result would have the shape {made:?} instead of {expected:?}")]
    Shape { made: Vec<usize>, expected: Vec<usize> },
    #[error("several devices would send the same value")]
    SeveralSenders,
    #[error("{block:?} is not inside {value}, which has the shape {shape:?}")]
    Outside { block: Block, value: ValueName, shape: Vec<usize> },
    #[error(transparent)]
    Sizes(#[from] SizesError),
    #[error("there is no formula for a number that depends on the sizes of the inputs. For some sizes it is {numbers:?}")]
    NoFormula { numbers: Vec<usize> },
    #[error("the code that was added for this instruction needs numbers, but an axis has only an upper bound. Compile the program for one size")]
    GivenSizes,
    #[error("there is no source for a loop over pieces yet. `moonlet run` without `--built` executes it")]
    Loop,
    #[error("no group")]
    NoGroup,
    #[error("devices with the same program read different shapes of {value}")]
    DifferentReads { value: ValueName },
}

impl Error {
    /// The error of a line.
    pub(crate) fn at(self, line: InstrRef) -> Error {
        Error::Line { line, reason: self.into() }
    }
}

/// An instruction that cannot be built, and the program that has it.
#[derive(Debug, Error)]
#[error("{program}{PROGRAM}: {line}")]
pub struct Refused {
    pub program: String,
    pub line: Unsupported,
}

/// Why source did not become executables.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BuildError {
    #[error("the source of Moonlet is not at {}. Building needs it, because Moonlet is not on crates.io; give its folder with --moonlet <folder>", .folder.display())]
    NoMoonlet { folder: PathBuf },
    #[error("cannot run {cargo}, which is needed to build. It comes with Rust")]
    NoCargo { cargo: String },
    #[error("cannot run {cargo}: {error}")]
    Cargo { cargo: String, error: io::Error },
    /// The compiler has said why on the standard error of this process.
    #[error("cargo could not build the programs ({status})")]
    Failed { status: ExitStatus },
    #[error("cannot copy {}: {error}", .file.display())]
    Copy { file: PathBuf, error: io::Error },
    #[error("{reason}. The source is in {}", .package.display())]
    Compile { reason: Box<BuildError>, package: PathBuf },
    #[error("the path is not UTF-8: {}", .path.display())]
    NotUtf8 { path: PathBuf },
    #[error("the name of a program to build must have only ASCII letters, digits and _: {name}")]
    Name { name: String },
    #[error("{}: {error}", .path.display())]
    Io { path: PathBuf, error: io::Error },
}
