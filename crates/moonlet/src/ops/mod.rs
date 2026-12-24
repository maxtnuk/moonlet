//! Instructions. All other code knows them only through the traits of this module, so a new one needs no change in the parser, the printer,
//! the verifier or the tools.
//!
//! An [`Op`] is one line, as data. An [`Instruction`] is behaviour, and most that compute need only an [`OpDef`], which is one line of text. It
//! has a rule for every axis: keep, sum or whole (`SPEC.md` 1.5, provisional). **An axis without a rule is whole:** slower, never wrong.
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
//! A file brings definitions with `op` lines, and then every tool can check it. An instruction with code can only come from a Rust program, which
//! adds it to a table ([`Instructions`]) or to the default one ([`register`]): `examples/reduce-scatter` is a collective made like that.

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
pub use instruction::{AttrKind, Collective, Def, Instruction, Kind, Participants, Syntax};
pub use known::{find, known, register, Instructions};
pub use op::{Attr, Op};
pub use regroup::{runs, NoRun, Regroup};
pub(crate) use def::{Axes, Clause, Elems, Pattern, Slot, Var};
pub(crate) use instruction::{AttrDef, FROM_OUTSIDE};
pub(crate) use known::change_default;

/// All axes without a name.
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
