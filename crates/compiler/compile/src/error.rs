//! Why there is no result, besides the mistakes of the user, which are data: [`Mistake`]. An error whose text already contains
//! that of another one does not give it as its [`source`](std::error::Error::source), so a chain of errors never says anything twice.

use crate::pass::Kind;
use crate::Mistake;
use moonlet::error::{DefinitionError, OpError, ParseError, TopologyError};
use moonlet::topology::Bandwidth;
use moonlet::verify::SystemFinding;
use moonlet::Name;
use thiserror::Error;

/// Why there is no result. For people, problems are written without their lines; [`Mistake::show`] writes them with the texts.
#[derive(Debug, Clone, Error)]
pub enum Failure {
    /// Mistakes in the input, or something that is not supported.
    #[error("{}", messages(.problems))]
    Problems { pass: String, problems: Vec<Mistake> },
    /// A pass made an IR that breaks the rules. This is a mistake in the pass, not in the input.
    #[error("{pass} is wrong, which is a mistake of the compiler and not of the input: {what}")]
    Wrong { pass: String, what: IrError },
    /// The passes cannot run like this.
    #[error(transparent)]
    Order(#[from] PipelineError),
}

fn messages(all: &[Mistake]) -> String {
    all.iter().map(|m| format!("{}\n", m.problem.message)).collect()
}

/// Why passes do not fit together.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PipelineError {
    #[error("there is no pass {name}. There is {}", .known.join(", "))]
    NoPass { name: String, known: Vec<String> },
    /// The pass cannot read what the one before it makes.
    #[error("the pass {pass} reads the {reads}, but {before} before it makes the {makes}")]
    Reads { pass: String, reads: Kind, before: String, makes: Kind },
    /// The pass after it cannot read what this one makes.
    #[error("the pass {pass} makes the {makes}, but {after} after it reads the {reads}")]
    Makes { pass: String, makes: Kind, after: String, reads: Kind },
    #[error("there is a pass {name} already")]
    Twice { name: String },
    /// The IR at the start is not what the first pass reads.
    #[error("the pass {pass} reads the {reads}, but it is given the {given}")]
    Given { pass: String, reads: Kind, given: Kind },
}

/// How an IR breaks the rules.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum IrError {
    /// The parts of a logical or divided IR do not fit together. The text says which.
    #[error("{0}")]
    Unfit(String),
    /// The first broken rule of a system, and how many more there are.
    #[error("{first}{}", if *.more > 0 { format!(", and {} more", .more) } else { String::new() })]
    Violation { first: Box<SystemFinding>, more: usize },
    #[error(transparent)]
    Topology(#[from] TopologyError),
    /// The text of the system cannot be read.
    #[error(transparent)]
    Parse(Box<ParseError>),
    #[error("its text means something else")]
    Text,
}

/// Why there is no communication over a level. It becomes the message of a [`Mistake`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum LinkError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("the fastest links do not join them in the same way everywhere, but the IR has the same stages for all groups")]
    Differ,
    #[error("links with bw={bw} join parts of different sizes ({}), and it is not defined how such parts add up their sums", .sizes.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "))]
    Sizes { bw: Bandwidth, sizes: Vec<usize> },
    #[error("several kinds of links have bw={bw} between them, but a stage has one kind")]
    Kinds { bw: Bandwidth },
    #[error("not supported yet: communication over the {devices} devices of {level}: {why}")]
    Unusable { level: Name, devices: usize, why: String },
}

/// Why a line of the system cannot be made. It becomes the message of a [`Mistake`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum LowerError {
    #[error(transparent)]
    Link(#[from] LinkError),
    #[error(transparent)]
    Op(#[from] OpError),
    #[error(transparent)]
    Definition(#[from] DefinitionError),
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("there is no instruction {name}")]
    NoInstruction { name: String },
    #[error("no link of the topology can execute {line}")]
    NoLink { line: String },
}
