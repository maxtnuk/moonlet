//! Whether a system IR computes what its model says, without running it.
//!
//! In a system without violations, the type of a value says which whole value its pieces make. So every value stands for one expression over
//! the inputs, and a line that only moves pieces, such as `all_reduce`, `send` or `pad`, gives the one that it reads. Both programs are written
//! like this.
//!
//! This crate shares no code with the compiler, whose mistakes it is there to find. It relies on the rules of `docs/spec.md`, on
//! `moonlet::unroll` for loops, and on what an instruction says of its parts ([`InParts`](moonlet::ops::InParts)).
//!
//! ```
//! use moonlet_same::{same, Answer};
//!
//! let model = "f(x : {tok:8, hidden:4}, w : {hidden, ffn:16}):\n  return x *[hidden] w\n";
//! let (flat, _) = moonlet_logical::flatten(&model.parse().unwrap(), Default::default()).unwrap();
//! let system = "\
//! topology
//!   level chip device
//!   level node = chip × 2  nvswitch bw=900
//!
//! program
//!   chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f32
//!   chip:ld2: load w ← ext → w : {hidden:4/chip, ffn:16} f32
//!   chip:m1: matmul x[tok, hidden/chip], w[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f32 +chip  after(chip:ld1, chip:ld2)
//!   nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f32 ^  after(chip:m1)
//!   return y
//! ";
//! let system = moonlet::System::parse("f", system).unwrap();
//! assert_eq!(same(&flat, "f", &system, &moonlet::ops::known(), &[]).unwrap(), Answer::Same(moonlet_same::Same::default()));
//! ```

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    Same(Same),
    Different(Difference),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Same {
    /// The plan is only the same if each of these instructions computes its `function`. Empty if none was taken on trust.
    pub trusted: Vec<Trusted>,
    /// Results of which a device has only a piece, with their types. All pieces together are the value of the model.
    pub divided: Vec<(ValueName, Type)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trusted {
    pub op: String,
    pub first: InstrRef,
    /// How many lines must compute this.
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

/// The system must have no violations. `known` are the instructions with parts.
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
