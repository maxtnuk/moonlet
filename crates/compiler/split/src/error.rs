//! The errors of this crate. An error whose text already contains that of another one does not give it as its
//! [`source`](std::error::Error::source), so a chain of errors never says anything twice.

use crate::{Fingerprint, DEVICES, PROGRAM, SYSTEM};
use moonlet::error::{GroupError, ParseError, TopologyError, UnrollError};
use moonlet::verify::SystemFinding;
use moonlet::{Digit, InstrRef, Name, Split, ValueName};
use thiserror::Error;

/// Why a system cannot be split, why the files of a run folder do not fit together, or why a device program has no answer.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum Error {
    /// A file cannot be read.
    #[error(transparent)]
    Parse(#[from] ParseError),
    /// The system breaks rules of the specification.
    #[error("{SYSTEM} has {count} violations; the first is {first}")]
    Violations { count: usize, first: Box<SystemFinding> },
    /// The specification does not say what a part of the system means.
    #[error("{SYSTEM} cannot be split yet, because SPEC does not define all of it: {note}")]
    Undefined { note: Box<SystemFinding> },
    /// Allowed, but it cannot be done yet. `line` is what the instruction says.
    #[error("{what}: {line}")]
    Unsupported { what: String, line: String },
    #[error(transparent)]
    Machine(#[from] MachineError),
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    Group(#[from] GroupError),
    #[error(transparent)]
    Unroll(#[from] UnrollError),
    /// Only somebody else than [`split`](crate::split) writes such a file.
    #[error("{SYSTEM} has loops over layers, but the device programs of a run folder have a line for every round of them; split the plan again")]
    Loops,
    #[error("not a fingerprint: '{text}'")]
    Fingerprint { text: String },
    #[error("{file} is missing")]
    Missing { file: &'static str },
    /// The list of the devices names a program that is not there.
    #[error("{DEVICES} needs {program}{PROGRAM}, which is missing")]
    NeedsProgram { program: Name },
    /// Files of different systems.
    #[error("{file} belongs to another plan: it has the fingerprint {found}, {SYSTEM} has {source_of_system}")]
    Mixed { file: String, found: Fingerprint, source_of_system: Fingerprint },
    /// A device program that does not fit the system or the list of the devices. The reason names the file.
    #[error("{reason}")]
    Program { file: String, reason: String },
    /// The list does not have every device once and in order. `found` is what it has at `device`.
    #[error("{DEVICES} must have the devices 0 … {last} once each, in order, with their {with}; at device {device} it has {found}")]
    Plan { last: usize, with: &'static str, device: usize, found: String },
    /// The values of one device are not those that it should have.
    #[error("device {device} ({program}{PROGRAM}): {reason}")]
    Device { device: usize, program: Name, reason: String },
    /// `other` is in the group of a line of `device`, but does not have the line, or has it with another group.
    #[error("{line} on device {device} needs device {other}, which does not take part in it")]
    NoPartner { line: InstrRef, device: usize, other: usize },
    #[error("no device returns a value")]
    NoReturn,
    #[error("the programs together do not give {SYSTEM}")]
    NotTheSystem,
    #[error("there is no program {name}")]
    NoProgram { name: Name },
    #[error("device {device} does not run {name}")]
    NotRunning { device: usize, name: Name },
    #[error("device {device} is at neither end of {line}")]
    NotAnEnd { device: usize, line: String },
    #[error("no instruction of this program makes {value}")]
    NotMade { value: ValueName },
    #[error("a move needs named programs")]
    Unnamed,
}

/// Why levels do not make a [`Machine`](crate::Machine), or why it does not have what is asked for.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MachineError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("level {level} is empty")]
    Empty { level: Name },
    #[error("too many devices")]
    TooManyDevices,
    #[error("level {level} appears twice")]
    LevelTwice { level: Name },
    #[error("does not fit the levels: {split}")]
    Split { split: Split },
    /// Not supported yet. `line` is that of a group that is different.
    #[error("groups of different sizes are not supported yet: level {line}")]
    Sizes { line: String },
    #[error("{digit} is not a level of this machine")]
    NoDigit { digit: Digit },
    #[error("{digit}:{index} does not exist; there are {count}")]
    NoIndex { digit: Digit, index: usize, count: usize },
    #[error("too many pieces")]
    TooManyPieces,
    #[error("axis {axis} has no size")]
    NoSize { axis: Name },
    /// It has only an upper bound. `axis` as it is written in the type.
    #[error("the size of {axis} is known only when the program starts")]
    SizeAtStart { axis: String },
    /// `axis` as it is written in the type.
    #[error("{axis} does not divide into {pieces} pieces")]
    Pieces { axis: String, pieces: usize },
    /// The pieces of an axis cannot be counted. `axis` as it is written in the type.
    #[error("{axis}: {reason}")]
    Axis { axis: String, reason: Box<MachineError> },
    #[error("a stage lists the same {level} twice, so its group is not clear")]
    StageTwice { level: Name },
}
