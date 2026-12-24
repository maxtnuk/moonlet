//! Splits one system IR into device programs, and checks that the parts join back to the original.
//!
//! ```
//! let system = "\
//! topology
//!   level chip device
//!   level node = chip × 2  nvswitch bw=900
//!
//! program
//!   chip:ld1: load x ← ext → x : {tok:8} f64 ^
//!   return x
//! ";
//! let files = moonlet_split::split(system).unwrap();
//! assert_eq!(files.keys().collect::<Vec<_>>(), ["devices.txt", "p0.prog", "system.moonlet"]);
//! assert_eq!(moonlet_split::join(&files).unwrap(), system);
//! ```
//!
//! [`split`] and [`join`] work on file names and texts; reading and writing the folder is up to the caller.
//! The files are described in `docs/commands/split.md`. **Their format is provisional.**
//!
//! # Which device does what
//! - A device executes a compute instruction, and takes part in a collective, if it holds the output: all devices do,
//!   unless the type names owners (`@node:0`).
//! - A `send` is a `send` on the devices at `from` and a `recv` on those at `to`, with the same instruction name.
//! - Lines stay symbolic (`hidden:4/chip`, `group=chip`), so devices that do the same work have the same program.
//!   [`Machine`] and [`DeviceProgram::group`] turn the symbols into numbers for one device.
//!
//! - With named programs (`SPEC.md` 1.4), a `move` is in the programs of the devices that receive and of the one that sends.
//!   Every device program then lists the devices of all named programs ([`Crew`]).
//!
//! # Why blocking communication cannot deadlock
//! Every device program is the canonical order of the whole system, all named programs together, with the lines of other devices left out, so all
//! devices follow one sequence. Suppose that some devices wait for ever, and take the waiting instruction that comes
//! first in that sequence. The other devices that take part in it have not finished it, because it finishes for all
//! together. They do not wait at an earlier instruction, because this one is the first. So they reach it, it runs,
//! and nobody waits there: a contradiction. The lines inside of a loop are in that sequence once for every round, since all devices that have a loop
//! do all of its rounds.
//!
//! `after` is kept, so a runtime can overlap work instead of following the lines one by one, if it keeps the order of communication in some
//! other way. `moonlet_runtime` has a queue for each binary. Each is a part of the one sequence, so the first waiting instruction still has nothing to wait for.

mod devices;
mod error;
mod folder;
mod program;

pub use devices::{Crew, Machine};
pub use error::{Error, MachineError};
pub use folder::{join, join_with, split, split_with, Files, Fingerprint, DEVICES, PROGRAM, SYSTEM};
pub use program::{DeviceProgram, DeviceLine, Reads, DeviceList, Step, Values};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
