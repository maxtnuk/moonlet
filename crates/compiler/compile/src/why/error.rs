use moonlet::error::{GroupError, TopologyError, UnrollError};
use moonlet::verify::SystemFinding;
use moonlet::{counted, InstrRef};
use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("the plan has {}, so nobody can say what a line is for; the first is {first}", counted(*.count, "violation"))]
    Broken { count: usize, first: Box<SystemFinding> },
    #[error("there is no line `{id}`; the lines that communicate are {}", if .known.is_empty() { "none" } else { .known })]
    NoLine { id: String, known: String },
    #[error("several lines have the name `{id}`; give the program or the loop too: {all}")]
    Several { id: String, all: String },
    #[error("`{line}` is in a loop over layers, so give the number of a round: {rounds}")]
    Round { line: Box<InstrRef>, rounds: String },
    #[error("one device has the value of this line, and SPEC has no rule yet for what the others have before and after: `{line}`")]
    Root { line: String },
    #[error("this line is not communication, every device does it by itself: `{line}`")]
    Alone { line: String },
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    Group(#[from] GroupError),
    #[error(transparent)]
    Unroll(#[from] UnrollError),
}
