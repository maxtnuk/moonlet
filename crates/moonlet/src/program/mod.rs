//! Whole programs. [`system`] is a file with one program, and [`sections`] one with several, which [`split`](mod@split) lines belong to.
//! [`lines`] says in which order the lines of both are written.
//!
//! The others make a program into another one: [`sizes`] puts numbers in the place of upper bounds, and [`unroll`] writes loops out,
//! except those that [`pieces`] says go through the pieces of an axis.

pub(crate) mod lines;
pub(crate) mod pieces;
pub mod sections;
pub mod sizes;
pub mod split;
pub mod system;
pub mod unroll;
