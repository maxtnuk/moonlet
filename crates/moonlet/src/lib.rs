//! Core of Moonlet: types for instructions, values and distribution state, a strict parser ([`parse`]), the
//! canonical printer ([`mod@print`]) and a static verifier ([`mod@verify`]).
//!
//! The grammar and the rules are defined in `SPEC.md` at the root of the repository.
//!
//! A program is one file, a [`System`]: a [`mod@topology`], and the instructions with the binary that executes each.
//!
//! This crate does not execute anything, does not choose where or in how many stages to communicate, and reads no
//! environment variables.
//!
//! ```
//! use moonlet::System;
//!
//! let text = "\
//! topology
//!   level chip device
//!   level node = chip × 2  nvswitch bw=900
//!
//! program
//!   chip:ld1: load x ← ext → x : {tok:8, hidden:4/chip} f64
//!   chip:ld2: load W ← ext → W : {hidden:4/chip, ffn:16} f64
//!   chip:m1: matmul x[tok, hidden/chip], W[hidden/chip, ffn] contract=hidden → y.p : {tok:8, ffn:16} f64 +chip  after(chip:ld1, chip:ld2)
//!   nvswitch:ar1: all_reduce y.p group=chip op=sum order=[0 1] → y : {tok:8, ffn:16} f64 ^  after(chip:m1)
//!   return y
//! ";
//! let system = System::parse("example.system.moonlet", text).unwrap();
//! assert_eq!(system.to_string(), text);
//! assert!(system.verify().unwrap().violations.is_empty());
//! ```
//!
//! # Why the types are shaped this way
//! - **An [`Op`] is data, and what it means is a trait** ([`mod@ops`]). So a new instruction changes no crate. In exchange, the
//!   compiler does not point at places that forget one; a test asks every instruction for all its answers instead.
//! - **What a tool must distinguish is closed:** the six cases of [`ops::Kind`], such as computing alone and communicating.
//! - **An [`Op`] always fits its instruction.** Operands and attributes of the wrong number or kind cannot be built.
//! - **A [`Digit`] is a level or a part of a level (`chip⟨4⟩`).** Splits, tails and owners all refer to digits.
//!   `group=` of a communication instruction is a whole level, so it is a [`Name`]; only `send` names digits.
//! - **Splits belong to axes; partial sums and replication belong to the tail, [`Placement`].** The text is divided
//!   the same way, and only a split says which axis it concerns. `^` ([`Placement::Full`]) means "whole on every
//!   digit", so it is a variant without a list. No tail at all is `Marks([])`.
//! - **An element type is a trait too** ([`mod@dtype`]), and every [`Type`] has one ([`Elem`]). New formats keep coming, and most tools
//!   need only a few answers about them.
//! - **[`Size`] has five cases:** unknown (`{tok}`), known, padded (`16▹18`), and the last two with only an upper bound (`..16` and
//!   `..16▹×6`). Padding cannot exist without the actual size or its bound. [`mod@sizes`] puts numbers in the place of bounds.
//! - **group, from and to of `send` are one list of [`Hop`]s,** so they cannot differ in length.
//! - **Names can only be built through [`Name::new`].** This prevents names with spaces or symbols, which would print
//!   as text that cannot be read back. A layer number `@l` is a separate field, not part of the name. Suffixes of
//!   value names such as `.p` or `.c1` have no meaning.
//!
//! # What reading guarantees
//! Reading is strict: a single space out of canonical form is an error. So text that parses prints back byte for
//! byte, except that a [`Decimal`] is written in one form only: `eps=0.00001` becomes `eps=1e-5`. Nothing unknown is stored. Only a separate `.topo` file, which people write by hand, may have free spacing
//! and comments.
//!
//! Reading does **not** check whether `after` names an existing instruction, whether types agree with the meaning
//! of the instructions, whether names repeat, whether a digit is in both a split and a tail, or whether `order=` is
//! a permutation. That is the job of the verifier.

pub mod error;
mod formats;
mod ir;
pub mod ops;
mod program;
mod text;
pub mod topology;
pub mod verify;

pub use dtype::{DType, Elem};
pub use error::{ParseError, ParseReason};
pub use formats::{dtype, memory};
pub use ir::decimal::Decimal;
pub use ir::order::{Addend, ReduceOrder};
pub use ir::{rule, types};
pub use ops::{Attr, Op, OpDef};
pub use program::inputs::{at_entry, without_entry, Loaded};
pub use program::{sections, sizes, system, unroll};
pub use sections::{Group, Head, Section, Span, SystemFile};
pub use sizes::{Sizes, SizesError};
pub use program::turns::{Turn, Turns};
pub use system::{Placed, Program, Split, System};
pub use text::near::near;
pub use text::{parse, print};
pub use topology::Topology;
pub use types::*;

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
