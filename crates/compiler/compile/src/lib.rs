//! From a logical program, a topology and a placement to a system IR file.
//!
//! A [`Pipeline`] of passes makes a [`moonlet::System`] from a [`Flat`] program and a [`Context`]; see [`pass`]. [`bind`]
//! only checks a [`Placement`] and gives a [`Plan`], which says for every axis over which parts of the topology it is divided, and
//! with how much padding, and which devices compute which layers.
//!
//! The compiler does what the placement says. It looks for no better one.
//!
//! ```
//! use moonlet_compile::{bind, Placement};
//!
//! let logical = "f(x : {tok:8, hidden:4}, w : {hidden, ffn:15}):\n  return x *[hidden] w\n";
//! let topology = "level chip device\nlevel node = chip × 2  nvswitch bw=900\n";
//! let place = "place f on G:\n  chip: ffn\n";
//!
//! let logical = moonlet_logical::File::parse(logical).unwrap();
//! let (flat, _) = moonlet_logical::flatten(&logical, Default::default()).unwrap();
//! let topology = moonlet::Topology::parse("node.topo.moonlet", topology).unwrap();
//! let placement = Placement::parse(place).unwrap();
//! assert_eq!(placement.to_string(), place);
//!
//! let (plan, warnings) = bind(&placement, &flat, &topology).unwrap();
//! assert!(warnings.is_empty());
//! assert_eq!(plan.axes()[0].to_string(), "ffn:15▹16/chip");
//! assert_eq!(plan.inputs("f").unwrap()[1].1.to_string(), "{hidden:4, ffn:15▹16/chip} f32");
//! ```
//!
//! # Rules of this crate
//! - Things are pointed to by number, and one table owns each kind. Entries are only added. The numbers stay inside of this
//!   crate; its types have no lifetimes and give names.
//! - Inputs are not changed, there is no global state, and all public types are `Send` and `Sync`.
//! - Mistakes look like those of `moonlet_logical`, whose [`Problem`] is used here too. A [`Mistake`] says in which file it is.

mod error;
mod mistake;
pub mod pass;
mod passes;
pub mod placement;
mod sizes;
mod table;
#[cfg(test)]
mod testing;

pub use moonlet_logical::{Flat, Problem, MAX_PROBLEMS};
pub use error::{Failure, IrError, PipelineError};
pub use mistake::{Mistake, Within};
pub use pass::{Context, Ir, Pass, Pipeline};
pub use passes::divided::{Divided, Gathered};
pub use placement::bind::bind;
pub use placement::plan::{Blocks, Plan};
pub use placement::Placement;
pub use sizes::check_sizes;

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
