//! Whether a system IR computes what its model says, without running it.
//!
//! In a system without violations, the type of a value says which whole value the pieces on the devices make. So every value stands
//! for one expression over the inputs, in which nothing is divided: `all_reduce`, `all_gather`, `send`, `copy`, `pad` and `trim` give the
//! expression that they read, and a computation gives itself. [`same`] writes both programs as such expressions, equal ones once, and compares
//! those that are returned.
//!
//! This crate shares no code with the compiler, whose mistakes it is there to find. It relies on the rules of `SPEC.md`, on
//! `moonlet::unroll` for loops, and on what an instruction says of its parts ([`InParts`](moonlet::ops::InParts)).

mod compare;
mod error;
mod expr;
mod rounds;

pub use error::Unclear;
pub use expr::{Expr, Id, Whole};

use compare::Comparison;
use expr::{Exprs, Model};
use moonlet::ops::Instructions;
use moonlet::{InstrRef, System, Type, ValueName};
use moonlet_logical::{Flat, Problem};
use rounds::Written;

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

/// Compares the function `function` of a model with a system, which must have no violations. `known` are the instructions with parts.
///
/// Nothing says what an instruction computes that does the work of several, such as `attention`. If it is named in `trust`, its result is
/// taken for the value of the model that has the same name, and the answer says what the model computes there.
pub fn same(model: &Flat, function: &str, system: &System, known: &Instructions, trust: &[&str]) -> Result<Answer, Unclear> {
    let mut exprs = Exprs::default();
    // the compiler writes conditions with the same function
    let model = model.without_conditions().map_err(|all| Unclear::Condition { what: all.first().map_or(String::new(), |p| p.message.clone()) })?;
    let model = Model::read(&mut exprs, &model, function)?;
    Comparison::new(&mut exprs, &model, &Written::of(system)?, known, trust)?.answer()
}

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
