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
//! assert_eq!(files.keys().collect::<Vec<_>>(), ["p0.prog", "run.plan", "system.moonlet"]);
//! assert_eq!(moonlet_split::join(&files).unwrap(), system);
//! ```
//!
//! [`split`] and [`join`] work on file names and texts; reading and writing the folder is up to the caller.
//! The files are described in `docs/tools-reference.md`. **Their format is provisional.**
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
//! `after` is kept, so a later runtime may overlap work instead of following the lines one by one. It must then keep
//! the order of communication in some other way.

mod error;
mod join;
mod layout;
mod machine;
mod program;
mod sizes;
mod split;

pub use error::{Error, MachineError};
pub use join::{join, join_with};
pub use layout::Crew;
pub use machine::Machine;
pub use program::{carried, DeviceProgram, PlanLine, RunPlan, Step, Values};
pub use split::{split, split_with};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use std::collections::BTreeMap;
use std::fmt;

/// File name → text.
pub type Files = BTreeMap<String, String>;

/// Name of the copy of the original.
pub const SYSTEM: &str = "system.moonlet";
/// Name of the file that says which device runs which program.
pub const PLAN: &str = "run.plan";
/// Ending of the names of device programs.
pub const PROGRAM: &str = ".prog";

/// Fingerprint of the text of a system IR (64-bit FNV-1a), to notice files of different systems mixed by accident.
/// **It gives no security:** other texts with the same fingerprint are easy to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fingerprint(u64);

impl Fingerprint {
    /// The fingerprint of a text.
    pub fn of(text: &str) -> Fingerprint {
        Fingerprint(text.bytes().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3)))
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "fnv1a64:{:016x}", self.0)
    }
}

impl std::str::FromStr for Fingerprint {
    type Err = Error;
    fn from_str(s: &str) -> Result<Fingerprint, Error> {
        let hex = s.strip_prefix("fnv1a64:").and_then(|x| u64::from_str_radix(x, 16).ok());
        hex.map(Fingerprint).ok_or_else(|| Error::Fingerprint { text: s.to_string() })
    }
}
