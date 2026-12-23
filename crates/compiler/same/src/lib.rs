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
mod model;
mod system;

use expr::Exprs;
use moonlet::ops::Instructions;
use moonlet::{InstrRef, System};
use moonlet_logical::{Flat, Problem};
use thiserror::Error;

/// What [`same`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    Same,
    Different(Difference),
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
    #[error("{at}: {what} is not known to this comparison")]
    Unknown { at: String, what: String },
    /// `moonlet check` finds this too.
    #[error("{at} reads {value}, which is not there")]
    Unread { at: String, value: String },
    #[error(transparent)]
    Unroll(#[from] moonlet::error::UnrollError),
}

/// Compares the function `function` of a model with a system, which must have no violations. `known` are the instructions with parts.
pub fn same(model: &Flat, function: &str, system: &System, known: &Instructions) -> Result<Answer, Unclear> {
    let mut exprs = Exprs::default();
    let model = model::read(&mut exprs, model, function)?;
    system::compare(&mut exprs, &model, &system.clone().unroll()?, known)
}

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
