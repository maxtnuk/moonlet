//! Whole programs. [`system`] is a file with one program, and [`sections`] one with several, which [`split`](mod@split) lines belong to.
//! [`parts`] is what both have in common, such as their text, and [`lines`] says in which order lines are written.
//!
//! [`turns`] says in which order the rounds of a loop are done if they overlap.
//!
//! The others make a program into another one: [`sizes`] puts numbers in the place of upper bounds, and [`unroll`] writes loops out,
//! except those that [`pieces`] says go through the pieces of an axis.

pub mod inputs;
pub(crate) mod lines;
pub(crate) mod parts;
pub(crate) mod pieces;
pub mod sections;
pub mod sizes;
pub mod split;
pub mod system;
pub mod turns;
pub mod unroll;
