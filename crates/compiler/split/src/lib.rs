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
//! The files are given as names and texts; `docs/commands/split.md` describes them. **Their format is provisional.**
//!
//! # Why blocking communication cannot deadlock
//! All devices follow one sequence: the canonical order of the whole system, without the lines of other devices, and every round of a loop. Of the
//! instructions that some devices wait at for ever, take the first. The others that take part neither finished it, as it finishes for all together,
//! nor wait at an earlier one. So they reach it, and it runs: a contradiction.
//!
//! With `after`, `moonlet_runtime` has a queue for each binary. Each is a part of that sequence, so the same holds.

mod devices;
mod error;
mod folder;
mod program;

pub use devices::{Crew, Machine};
pub use error::{Error, MachineError};
pub use folder::{join, join_with, split, split_with, Files, Fingerprint, DEVICES, PROGRAM, SYSTEM};
pub use program::{DeviceProgram, DeviceLine, Reads, DeviceList, Step, Values};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
