//! Logical programs of Moonlet: a model written as functions of tensors with named axes. Nothing in it says how many
//! devices there are.
//!
//! [`File::parse`] reads the text, and printing a [`File`] writes it in canonical form. [`flatten()`] checks names and
//! axes and gives a [`Flat`] program with one computation per step, for a compiler that places it on devices.
//!
//! ```
//! use moonlet_logical::{flatten, File, Options};
//!
//! let text = "\
//! dim tok:8, hidden:4, ffn:16
//!
//! params Mlp:
//!   up   : {hidden, ffn}
//!   down : {ffn, hidden}
//!
//! mlp(x : {tok, hidden}, p : Mlp):
//!   return silu(x *[hidden] p.up) *[ffn] p.down
//! ";
//! let file = File::parse(text).unwrap();
//! assert_eq!(file.to_string(), text);
//!
//! let (flat, warnings) = flatten(&file, Options::default()).unwrap();
//! assert!(warnings.is_empty());
//! assert_eq!(flat.to_string(), "\
//! mlp(x : {tok:8, hidden:4} f32, p_up : {hidden:4, ffn:16} f32, p_down : {ffn:16, hidden:4} f32):
//!   up = x ·[hidden] p_up
//!   silu = silu(up)
//!   mlp = silu ·[ffn] p_down
//!   return mlp
//! ");
//! ```
//!
//! # Other front ends
//! A program that generates models can write text, or build a [`File`] and call [`flatten()`] directly. All types are
//! public for this. Names are [`Ident`]s, which can only be built if they can also be read.
//!
//! This crate executes nothing. The element types, such as `bf16`, are those of the IR ([`moonlet::dtype`]). So are the operations: [`ops`] says which a file can
//! call, and an `op` line defines another one.

mod conditions;
pub mod flat;
mod flatten;
pub mod ops;
mod parse;
mod print;
mod problem;
#[doc(hidden)]
pub mod reading;
pub mod syntax;

pub use flat::Flat;
pub use flatten::{flatten, flatten_with, usual, Options};
pub use moonlet::error::DecimalError;
pub use moonlet::Decimal;
pub use moonlet::near;
pub use problem::{Place, Problem, MAX_PROBLEMS};
pub use syntax::{File, Ident, Pos};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
