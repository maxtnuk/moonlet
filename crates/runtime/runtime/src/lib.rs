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
//! - [`Ready::new`] checks everything that can be checked before a device starts, and [`Ready::run`] executes the program
//!   line by line: it loads the device's own pieces, drops every value after its last use and returns the result.
//! - [`Ready::overlapped`] does the same, and computes while it communicates, over the [`Lanes`] of a transport.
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
//! - [`Ready::overlapped`] computes while it communicates, but only with values in the memory of the host, without sizes of memories, and for one run: [`Steps`]
//!   does one instruction after the other.

mod compute;
mod error;
mod exchange;
mod execute;
mod pieces;
mod store;
mod tensor;

pub use compute::{check_rules, Backend, Compute, Kernel, Kernels, OpTable, Tried};
pub use error::{AssembleError, CarryError, EntryError, Error, NpyError, NpyReason, PlaceError, Reason, RowError, RuleError, Unsupported};
pub use exchange::{standard_exchange, Call, Exchange, Lane, Lanes, Meeting, Record, Replay, Transport};
pub use execute::{last_uses_inside, moved, Carry, Ready, Steps, Watch};
pub use pieces::{assemble, block, row, whole_shape, Block, Inputs, Needed, RowsOnce};
pub use store::{Along, Buffer, Device, Share, Store, View};
pub use tensor::{largest, maximum, minimum, npy, standard_codec, AxisLines, Codec, CodecError, Format, NumPy, Tensor};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
