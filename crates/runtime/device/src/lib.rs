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

mod all;
mod error;
mod interpret;
mod options;
mod program;
mod run;
mod running;
mod serve;
mod sizes;
mod slot;

pub use all::Start;
pub use error::{Error, OptionsError};
pub use interpret::{interpret, interpret_args, interpret_with, read_folder, write_folder, Parts, Planned};
pub use moonlet::{Addend, ReduceOp, ReduceOrder};
pub use moonlet_runtime::{largest, maximum, minimum, row, Call, Format, Reason, RowsOnce, Carry, Tensor, Transport};
pub use options::{options, Options, CALLER, DEVICE, SOURCE};
pub use program::{at, id, main, main_sized, round, Device, Program};
pub use run::{piece, run, Folders, Others, Part, Returned};
pub use running::{Running, StepsError, Stopper};
pub use sizes::Bounds;
pub use slot::Slot;

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
