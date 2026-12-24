//! Why there are no facts.

use moonlet::error::{TopologyError, UnrollError};
use moonlet::verify::SystemFinding;
use moonlet::{Digit, Name, ValueName};
use thiserror::Error;

/// Why there are no facts about a system.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum Error {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("the verifier reports a violation: {0}")]
    Violation(Box<SystemFinding>),
    /// Not supported.
    #[error("topologies whose groups differ in size are not supported")]
    UnevenTopology,
    /// It is about one instruction. The text has the reason, so that is not given as the source.
    #[error("{at}: {reason}")]
    Instruction { at: String, reason: Box<Error> },
    /// Not supported.
    #[error("files with named programs are not supported")]
    NamedPrograms,
    /// Not supported.
    #[error("{value} is in {memory}, and only values in the default memory are supported")]
    Memory { value: Box<ValueName>, memory: Name },
    #[error(transparent)]
    Unroll(#[from] UnrollError),
    #[error("with all rounds of its loops, the plan has more than {most} lines")]
    TooLong { most: usize },
    #[error("a loop does nothing by itself")]
    Loop,
    #[error("no device executes this instruction")]
    NoDevice,
    #[error("groups differ in size")]
    UnevenGroups,
    #[error("an axis has no size")]
    NoSize,
    /// Only with an upper bound, when it is padded.
    #[error("an axis is too large")]
    TooLarge,
    #[error("size {size} does not divide into {parts}")]
    Pieces { size: usize, parts: usize },
    #[error("{value} has no axis {axis}")]
    NoAxis { value: ValueName, axis: Name },
    #[error("digit {digit} is not in the topology")]
    NoDigit { digit: Digit },
    #[error("root {root} is outside the group")]
    NoRoot { root: usize },
}
