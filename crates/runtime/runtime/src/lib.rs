//! Runs one device program of Moonlet.
//!
//! Every device is a process with a program of its own ([`moonlet_split::DeviceProgram`]). Nobody conducts them: they
//! follow the common order of their programs and wait for each other only when they communicate.
//!
//! - [`Backend`] is a kind of device: it executes instructions on local values. [`Kernels`] is one made of one [`Kernel`] for every
//!   compute instruction and one [`Exchange`] for every collective one.
//! - [`check_rules`] compares a function with the axis rules of its definition, by computing small values split and undivided.
//! - [`Codec`] is how the cells of an element type are stored. [`Kernels::add_codec`] adds one.
//! - [`Transport`] is a way to communicate, at the level of whole values: `send` and `recv`, and what is made of them, such as
//!   `gather` and `all_reduce`, for which a library can have something faster.
//! - [`prepare`] checks everything that can be checked before a device starts, and [`Ready::run`] executes the program
//!   line by line: it loads the device's own pieces, drops every value after its last use and returns the result.
//! - [`Steps`] runs a program again and again, and keeps values such as a cache in the memory of the device in between.
//! - [`Record`] keeps what a device receives, and [`Replay`] plays it back, so that the device can run alone.
//! - [`Watch`] is told about every line that is executed, to keep values or to measure times.
//! - [`assemble`] puts the whole returned value together from the pieces of the devices, and [`npy`] is how values are stored.
//!
//! To add a kind of device or a transport, write a crate that implements the trait. The implementations here are
//! `moonlet-cpu` and `moonlet-tcp`.
//!
//! # Open points
//! - **Numbers are computed as `f64`**, and each result is rounded once to its element type ([`Codec`]). A device that computes in
//!   another type gives other last digits.
//! - **Values are in the memory of the host** ([`Tensor`]). A device with memory of its own would have to copy every
//!   value in and out, until the traits can speak about values that stay on the device.
//! - The executor does one instruction after the other. It does not use the freedom that `after` leaves.

mod axis_lines;
mod backend;
mod codec;
mod error;
mod exchange;
mod execute;
mod extremes;
mod held;
mod inputs;
mod kernels;
mod moves;
pub mod npy;
mod place;
mod record;
mod rules;
mod result;
mod rounds;
mod steps;
mod store;
mod tensor;
mod transport;
mod watch;

pub use axis_lines::AxisLines;
pub use backend::{Backend, Compute, Shapes};
pub use codec::{standard_codec, Codec, CodecError, Format, NumPy};
pub use error::{AssembleError, CarryError, EntryError, Error, NpyError, NpyReason, PlaceError, Reason, RowError, RuleError, Unsupported};
pub use exchange::{standard_exchange, Exchange, Meeting};
pub use execute::{check_inputs, input, input_name, last_uses, last_uses_inside, loads, moved, prepare, unsupported, Ready};
pub use extremes::{largest, maximum, minimum};
pub use inputs::{pieces, Inputs, Needed, Piece};
pub use kernels::{Kernel, Kernels, OpTable};
pub use moves::{pad_cells, trim_cells};
pub use place::{block, row, whole_shape, Block, RowsOnce};
pub use record::{Record, Replay};
pub use result::assemble;
pub use rules::{check_rules, random, Outcome, Tried};
pub use steps::{Carry, Steps};
pub use store::{Along, Buffer, Device, Room, Share, Store, View};
pub use tensor::Tensor;
pub use transport::{Call, Transport};
pub use watch::Watch;

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
