//! Turns device programs into Rust source, and builds one executable per program.
//!
//! [`sources`] gives one source file per program. It is meant to be read: every instruction is preceded by its line of the
//! IR, computation is written out as loops with constant bounds, and nothing interprets the program any more. The device
//! number is only known when the executable starts, so whatever depends on it (the cells of a piece, the members of a group)
//! is a `match` over the devices that run the program.
//!
//! Communication goes through [`moonlet_runtime::Transport`], and meeting, recording, inputs and results through
//! `moonlet-device`, as for interpreted devices. So both kinds can take part in one run.
//!
//! # What can be built
//! All instructions that `moonlet-cpu` computes, `load`, `all_reduce`, `all_gather`, `send` and `move`. The loops are those of
//! `moonlet-cpu` ([`moonlet_cpu::loops`]), so the results have the same bits. [`sources`] refuses other programs with a list of what
//! is missing.
//!
//! More instructions can be added to [`Emitters`], for [`sources_with`]. The command `moonlet build` has only the standard ones.
//!
//! # Limits
//! - Only for the CPU, on one thread. Instructions follow each other; nothing overlaps.
//! - The loops are plain. What makes them faster than the interpreter is only what `rustc` finds.
//! - A `match` has one entry per different piece or group, so the source grows with the number of devices.

mod build;
mod emit;
mod emitters;
mod error;
mod loops;

pub use build::{build, compile, write, Library};
pub use emit::{sources, sources_from, sources_with};
pub use emitters::{Emitter, Emitters, Site};
pub use error::{BuildError, Error, Refused};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use std::collections::BTreeMap;

/// The Rust source of every program, by the name of the program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// The system that the programs were made from.
    pub system: moonlet_split::Fingerprint,
    pub programs: BTreeMap<String, String>,
}
