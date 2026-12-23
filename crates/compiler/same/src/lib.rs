//! Whether a system IR computes what its model says, without running it.
//!
//! In a system without violations, the type of a value says which whole value the pieces on the devices make. So every value stands
//! for one expression over the inputs, in which nothing is divided: `all_reduce`, `all_gather`, `send`, `copy`, `pad` and `trim` give the
//! expression that they read, and a computation gives itself. [`same`] writes both programs as such expressions, equal ones once, and compares
//! those that are returned.
//!
//! This crate shares no code with the compiler, whose mistakes it is there to find. It relies on the rules of `SPEC.md`, on
//! `moonlet::unroll` for loops, and on what an instruction says of its parts ([`InParts`](moonlet::ops::InParts)).

mod expr;
mod lines;
mod model;
mod system;
mod trust;
mod whole;

pub use expr::{Expr, Id};
pub use whole::Whole;

use expr::Exprs;
use moonlet::error::UnrollError;
use moonlet::ops::Instructions;
use moonlet::{InstrRef, System, Type, ValueName};
use moonlet_logical::{Flat, Problem};
use thiserror::Error;

/// What [`same`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    Same(Same),
    Different(Difference),
}

/// What to know about a system that is the same.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Same {
    /// It is the same if these instructions compute what stands there. Empty if none was taken on trust.
    pub trusted: Vec<Trusted>,
    /// Results of which a device has only a piece, with their types. All pieces together are the value of the model.
    pub divided: Vec<(ValueName, Type)>,
}

/// An instruction that was taken on trust, and what it must compute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trusted {
    pub op: String,
    /// The first line that must compute this.
    pub first: InstrRef,
    /// How many lines must.
    pub lines: usize,
    /// A function in the language of the model, with the names that the definition gives the operands.
    pub function: String,
}

/// The first line that computes something that the model does not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Difference {
    /// `None` if every line is in the model, but not what is returned.
    pub at: Option<InstrRef>,
    /// With the place in the model that was meant, as far as that can be told.
    pub problem: Problem,
}

/// Why nothing can be said. This is not a difference.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum Unclear {
    #[error("the model has no function {name}")]
    NoFunction { name: String },
    /// The condition of a rename for which there are no instructions.
    #[error("{what}")]
    Condition { what: String },
    #[error("{at}: {what} is not known to this comparison")]
    Unknown { at: String, what: String },
    /// Its definition says what becomes of the axes, and nothing about the values.
    #[error("{at}: nothing says what {op} computes. The model does not have it")]
    Op { at: String, op: String },
    #[error("{op} cannot be taken on trust, because it is compared")]
    Compared { op: String },
    #[error("no line has the instruction {op}, which is to be taken on trust")]
    NoLine { op: String },
    #[error("{at}: {op} makes {value}, but the model has no value with this name that it could be taken for")]
    NoValue { at: String, op: String, value: String },
    /// The same instruction with the same axes and attributes, so one kernel.
    #[error("{op} cannot be taken on trust, because it must compute two things. At {first}:{}\nAt {second}:{}", indented(.one), indented(.other))]
    TwoMeanings { op: String, first: String, one: String, second: String, other: String },
    /// `moonlet check` finds this too.
    #[error("{at} reads {value}, which is not there")]
    Unread { at: String, value: String },
    #[error(transparent)]
    Unroll(#[from] UnrollError),
}

impl Unclear {
    /// Whether the system is at fault and not the comparison: it reads what is not there, or its loops cannot be written out, so that no
    /// tool can run it.
    pub fn is_broken(&self) -> bool {
        match self {
            Unclear::Unread { .. } => true,
            Unclear::Unroll(e) => matches!(e, UnrollError::Line { .. } | UnrollError::Value { .. } | UnrollError::Body { .. }),
            _ => false,
        }
    }
}

fn indented(text: &str) -> String {
    text.lines().map(|l| format!("\n  {l}")).collect()
}

/// Compares the function `function` of a model with a system, which must have no violations. `known` are the instructions with parts.
///
/// Nothing says what an instruction computes that does the work of several, such as `attention`. If it is named in `trust`, its result is
/// taken for the value of the model that has the same name, and the answer says what the model computes there.
pub fn same(model: &Flat, function: &str, system: &System, known: &Instructions, trust: &[&str]) -> Result<Answer, Unclear> {
    let mut exprs = Exprs::default();
    // the compiler writes conditions with the same function
    let model = model.without_conditions().map_err(|all| Unclear::Condition { what: all.first().map_or(String::new(), |p| p.message.clone()) })?;
    let model = model::read(&mut exprs, &model, function)?;
    system::compare(&mut exprs, &model, &system.clone().unroll()?, known, trust)
}

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::Name;
    use test_case::test_case;

    #[test_case(Unclear::Unroll(UnrollError::TooLong { most: 1 }) => false; "too long to write out")]
    #[test_case(Unclear::Unroll(UnrollError::Value { value: Box::new(ValueName { base: Name::new("x").unwrap(), layer: None, suffix: vec![] }) }) => true; "two values with one name")]
    #[test_case(Unclear::Unread { at: "chip:e1".into(), value: "x".into() } => true; "a value that is not there")]
    #[test_case(Unclear::Op { at: "chip:e1".into(), op: "both".into() } => false; "an instruction that is not known")]
    fn a_system_that_is_broken(why: Unclear) -> bool {
        why.is_broken()
    }
}
