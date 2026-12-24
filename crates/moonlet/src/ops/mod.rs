//! Instructions. The parser, the printer, the verifier and the crates that split, run and count know an instruction only through
//! the traits of this module, so a new one needs no change in any of them.
//!
//! - An [`Op`] is one line, as **data**: the instruction, the values read, and the attributes. Reading, printing and comparing are the same for all.
//! - An [`Instruction`] is **behaviour**: how its lines are written, and what the result must be. What only some answer is in a
//!   trait of its own: [`Collective`], for what a group does together. [`Kind`] says which it is.
//! - An [`OpDef`] is an instruction in one line of text. That is enough for most that compute.
//!
//! # Definitions
//! A definition says the operands, the attributes, the axes of the results, and a **rule** for every axis, i.e. what
//! happens if the axis is split over devices:
//!
//! - *keep*: every piece can be computed alone, and the result is split the same way.
//! - *sum*: the axis is summed away, so the pieces of the devices are partial sums (`+chip`).
//! - *whole*: the axis must be neither split nor padded. **An axis without a rule is whole:** slower, never wrong.
//!
//! It is the same in Rust and in a system file (`SPEC.md` 1.5, provisional):
//!
//! ```
//! use moonlet::{ops, Op, OpDef};
//!
//! let sort: OpDef = "sort x{*, over} → {*, over} whole over".parse().unwrap();
//! ops::register(sort).unwrap();
//! let line: Op = "sort x[tok, hidden] over=hidden".parse().unwrap();
//! assert_eq!(line.axis("over").unwrap().as_str(), "hidden");
//! ```
//!
//! `*` stands for all other axes, which are kept. Every name in braces is an attribute of the instruction that says which axis
//! is meant.
//!
//! # Where instructions come from
//! - [`standard`](find) ones are always there.
//! - A file brings definitions with `op` lines. Then every tool can check it, also one that has never heard of the instruction.
//! - A Rust program can put more into a table ([`Instructions`]) and read with that, or [`register`] them in the default one. Only there can an instruction have code: a definition with
//!   [`OpDef::with_code`], or another implementation of [`Instruction`]. The repository has a collective made like that in `examples/reduce-scatter`.

use std::collections::BTreeSet;
use std::sync::Mutex;

mod collective;
mod cut;
mod def;
mod for_tools;
mod instruction;
mod known;
mod op;
mod regroup;
mod rules;
mod standard;
mod structure;

pub use def::{AxisRule, Code, OpDef};
pub use for_tools::{ForTools, InParts, Muls};
pub use instruction::{AttrKind, Collective, Def, Instruction, Kind, Party, Syntax};
pub use known::{find, known, register, Instructions};
pub use op::{Attr, Op};
pub use regroup::{runs, NoRun, Regroup};
pub(crate) use def::{Axes, Clause, Elems, Pattern, Slot, Var};
pub(crate) use instruction::{AttrDef, FROM_OUTSIDE};
pub(crate) use known::change_default;

/// What stands for all axes without a name in a definition.
pub(crate) const REST: &str = "*";

/// Texts live as long as the process, once each: there are only as many as there are different names in definitions.
pub(crate) fn keep(text: &str) -> &'static str {
    static TEXTS: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut all = TEXTS.lock().expect("nothing panics while it is locked");
    if let Some(t) = all.get(text) {
        return t;
    }
    let t: &'static str = Box::leak(text.into());
    all.insert(t);
    t
}
