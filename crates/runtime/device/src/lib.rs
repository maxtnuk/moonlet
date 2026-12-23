//! The process of one Moonlet device: everything around the program that it runs.
//!
//! - [`run`] checks the results folder, meets the other devices (or opens a recording), lets a program communicate, records
//!   what it receives, and writes its piece of the result.
//! - [`Parts`] is a folder of `moonlet split`. [`Parts::run`] is one device that interprets its program; `moonlet run --device`
//!   calls it with the backend of `moonlet-cpu`.
//! - [`Parts::run_all`] runs all devices on this computer, as `moonlet run` does.
//! - [`Parts::start`] starts all devices and lets them wait. [`Running::run`] then runs the program as often as it is called, and values such as a cache
//!   and the weights stay on the devices.
//! - [`interpret`] is the whole `main` function of a program that does the same with another backend, for
//!   `moonlet run --device-program`.
//! - [`main`] is the whole `main` function of an executable made by `moonlet build`. It takes the options of
//!   `moonlet run --device`, so such an executable and an interpreted device can take part in one run.
//! - [`options`] reads these options for all of them.
//!
//! The names re-exported here are those that generated source uses. It depends on no other crate.

// first, because the other modules print with its macros
#[macro_use]
#[doc(hidden)]
pub mod output;

mod error;
mod generated;
mod launch;
mod one;
mod parts;
mod stay;

pub use error::{Error, OptionsError};
pub use generated::{at, id, main, main_sized, round, Device, Program, Slot};
pub use launch::Start;
pub use moonlet::{Addend, ReduceOp, ReduceOrder};
pub use moonlet_runtime::{largest, maximum, minimum, row, Call, Format, Reason, RowsOnce, Carry, Tensor, Transport};
pub use one::{interpret, interpret_args, interpret_with, options, piece, run, Folders, Options, Others, Part, Returned, CALLER, DEVICE, SOURCE};
pub use parts::{read_folder, write_folder, Bounds, Parts, Planned};
pub use stay::{Running, StepsError, Stopper};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
