//! What stops a pass: a [`Mistake`] of the user, which is data and says in which of the two texts it is, or a [`Failure`]. An error whose text already contains
//! that of another one does not give it as its [`source`](std::error::Error::source), so a chain of errors never says anything twice.

use crate::pass::Kind;
use moonlet::error::{DefinitionError, OpError, ParseError, TopologyError};
use moonlet::topology::Bandwidth;
use moonlet::verify::SystemFinding;
use moonlet::Name;
use moonlet_logical::flat::Site;
use moonlet_logical::{Pos, Problem};
use std::fmt::Write;
use thiserror::Error;

/// The texts that a [`Mistake`] can be in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Within {
    Placement,
    /// The logical file.
    Model,
}

/// A [`Problem`] of a pass.
///
/// If a computation is the reason, it is in the model, also if the placement could be changed instead: there is always one
/// such computation, but what it gets can be divided by several lines of the placement, or by none. Those lines are in
/// `divided`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mistake {
    pub problem: Problem,
    /// The text that the positions in `problem` are in.
    pub within: Within,
    /// Lines of the placement that divide what the computation reads.
    pub divided: Vec<Pos>,
}

/// In the placement.
impl From<Problem> for Mistake {
    fn from(problem: Problem) -> Mistake {
        Mistake { problem, within: Within::Placement, divided: vec![] }
    }
}

impl Mistake {
    /// In the model, where a step or the `return` of a function is written. For a model that was built without a text this is
    /// nowhere, so `message` has to say which step it is.
    pub fn at(site: &Site, message: impl Into<String>) -> Mistake {
        let problem = Problem { calls: site.calls.to_vec(), ..Problem::error(site.pos, message) };
        Mistake { within: if site.pos.byte().is_some() { Within::Model } else { Within::Placement }, ..problem.into() }
    }
    /// Adds a line that says how to repair it.
    pub fn help(self, help: impl Into<String>) -> Mistake {
        Mistake { problem: self.problem.help(help), ..self }
    }
    /// One position for each line in `divided`, in the order of the text, which is that of the placement.
    pub fn divided_in(&self, placement: &str) -> Vec<Pos> {
        let mut all: Vec<(usize, Pos)> = self.divided.iter().filter_map(|p| Some((p.place(placement)?.line, *p))).collect();
        all.sort_by_key(|(line, p)| (*line, p.byte()));
        // a line can name several of the axes
        all.dedup_by_key(|(line, _)| *line);
        all.into_iter().map(|(_, p)| p).collect()
    }
    /// Like [`Problem::show`], and then the lines in `divided`. Both arguments are the name to show and the text.
    pub fn show(&self, placement: (&str, &str), model: (&str, &str)) -> String {
        let (file, text) = if self.within == Within::Model { model } else { placement };
        let mut s = self.problem.show(file, text);
        for (n, line) in self.divided_in(placement.1).iter().filter_map(|p| p.line(placement.1)) {
            let _ = writeln!(s, "  divided in {}:{n}: {line}", placement.0);
        }
        s
    }
}

/// The mistake is noted already. Whatever depends on it is not looked at.
pub(crate) struct Reported;

/// What is found, unless there is a mistake that is noted already.
pub(crate) type Res<T> = Result<T, Reported>;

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
