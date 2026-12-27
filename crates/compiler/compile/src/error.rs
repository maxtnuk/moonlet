//! A [`Mistake`] is one of the user, and a [`Failure`] stops a pass. An error whose text already contains that of another one does not give
//! it as its [`source`](std::error::Error::source), so a chain of errors never says anything twice.
//!
//! A [`Flat`](crate::Flat) that was not made from a text has no lines. Then the message alone says which step it is.

use crate::pass::Kind;
use moonlet::error::{DefinitionError, OpError, ParseError, TopologyError};
use moonlet::topology::Bandwidth;
use moonlet::verify::SystemFinding;
use moonlet::Name;
use moonlet_logical::flat::{Site, Step};
use moonlet_logical::{Help, Pos, Problem};
use std::fmt::Write;
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Within {
    Placement,
    Model,
}

/// A mistake that shows in a computation is given at that line of the model, also if the placement could be changed instead: there is
/// always one such computation, but what it reads can be divided by several lines of the placement, or by none. Those lines are in
/// `divided`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mistake {
    pub problem: Problem,
    pub within: Within,
    /// The lines of the placement that divide what the computation reads.
    pub divided: Vec<Pos>,
}

/// The model shows the step at the place of a problem. One that was built without a text has no places, so there the message has to say
/// which function and which step it is.
pub(crate) fn located(site: &Site, function: &str, step: Option<&Step>, message: String) -> String {
    match step {
        Some(s) if site.pos.byte().is_some() => message + &in_layers(&s.layers),
        None if site.pos.byte().is_some() => message,
        Some(s) => format!("`{function}`: {message}, in `{s}`"),
        None => format!("`{function}`: {message}"),
    }
}

/// Layers that are written out one by one all come from the same line of the model: `, in layer 1 of `n``
pub(crate) fn in_layers(all: &[(String, usize)]) -> String {
    all.iter().map(|(axis, n)| format!(", in layer {n} of `{axis}`")).collect()
}

/// A problem without more is one in the placement.
impl From<Problem> for Mistake {
    fn from(problem: Problem) -> Mistake {
        Mistake { problem, within: Within::Placement, divided: vec![] }
    }
}

impl Mistake {
    /// The step or `return` at `site`. A model that was built without a text has no positions, so `message` has to say which step it is.
    pub fn at(site: &Site, message: impl Into<String>) -> Mistake {
        let problem = Problem { calls: site.calls.to_vec(), ..Problem::error(site.pos, message) };
        Mistake { within: if site.pos.byte().is_some() { Within::Model } else { Within::Placement }, ..problem.into() }
    }
    pub fn help(self, help: impl Into<Help>) -> Mistake {
        Mistake { problem: self.problem.help(help), ..self }
    }
    /// The positions in `divided`, one for each line of the placement, in the order of its text.
    pub fn divided_in(&self, placement: &str) -> Vec<Pos> {
        let mut all: Vec<(usize, Pos)> = self.divided.iter().filter_map(|p| Some((p.place(placement)?.line, *p))).collect();
        all.sort_by_key(|(line, p)| (*line, p.byte()));
        // a line can name several of the axes
        all.dedup_by_key(|(line, _)| *line);
        all.into_iter().map(|(_, p)| p).collect()
    }
    /// Each argument is the name of the file to show, and its text.
    pub fn show(&self, placement: (&str, &str), model: (&str, &str)) -> String {
        let (file, text) = if self.within == Within::Model { model } else { placement };
        let mut s = self.problem.show(file, text);
        for (n, line) in self.divided_in(placement.1).iter().filter_map(|p| p.line(placement.1)) {
            let _ = writeln!(s, "  divided in {}:{n}: {line}", placement.0);
        }
        s
    }
}

/// The mistake is in the list already. What depends on it is skipped, so that one mistake is not told twice.
pub(crate) struct Reported;

pub(crate) type Res<T> = Result<T, Reported>;

/// Problems are written without their lines; [`Mistake::show`] writes them with the texts.
#[derive(Debug, Clone, Error)]
pub enum Failure {
    /// Mistakes in the input, or something that is not supported.
    #[error("{}", messages(.problems))]
    Problems { pass: String, problems: Vec<Mistake> },
    /// The pass is wrong, not the input.
    #[error("`{pass}` is wrong, which is a mistake of the compiler and not of the input: {what}")]
    Wrong { pass: String, what: IrError },
    #[error(transparent)]
    Order(#[from] PipelineError),
}

fn messages(all: &[Mistake]) -> String {
    all.iter().map(|m| format!("{}\n", m.problem.message)).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum PipelineError {
    #[error("there is no pass `{name}`. There is {}", moonlet::codes(.known))]
    NoPass { name: String, known: Vec<String> },
    #[error("the pass `{pass}` reads the {reads}, but `{before}` before it makes the {makes}")]
    Reads { pass: String, reads: Kind, before: String, makes: Kind },
    #[error("the pass `{pass}` makes the {makes}, but `{after}` after it reads the {reads}")]
    Makes { pass: String, makes: Kind, after: String, reads: Kind },
    #[error("there is a pass `{name}` already")]
    Twice { name: String },
    #[error("the pass `{pass}` reads the {reads}, but it is given the {given}")]
    Given { pass: String, reads: Kind, given: Kind },
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum IrError {
    /// A logical or divided IR breaks a rule of its own.
    #[error("{0}")]
    Unfit(String),
    /// `more`: how many broken rules there are besides.
    #[error("{first}{}", if *.more > 0 { format!(", and {} more", .more) } else { String::new() })]
    Violation { first: Box<SystemFinding>, more: usize },
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error(transparent)]
    Parse(Box<ParseError>),
    #[error("its text means something else")]
    Text,
}

/// It becomes the message of a [`Mistake`], or of a warning that a sum does not use the faster links: these are `they` in the messages.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum LinkError {
    #[error(transparent)]
    Topology(#[from] TopologyError),
    #[error("they do not join them in the same way everywhere, but the IR has the same stages for all groups")]
    Differ,
    #[error("they join parts of different sizes ({}), and it is not defined how such parts add up their sums", .sizes.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", "))]
    Sizes { sizes: Vec<usize> },
    #[error("several kinds of links have `bw={bw}` between them, but a stage has one kind")]
    Kinds { bw: Bandwidth },
    #[error("the links from `bw={bw}` on join them only with several kinds, or through other devices, but a stage has one kind of link between its own devices")]
    Through { bw: Bandwidth },
    #[error("not supported yet: communication over the {devices} devices of `{level}`: {why}")]
    Unusable { level: Name, devices: usize, why: String },
}

/// It becomes the message of a [`Mistake`].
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
    #[error("there is no instruction `{name}`")]
    NoInstruction { name: String },
    #[error("no link of the topology can execute `{line}`")]
    NoLink { line: String },
}
