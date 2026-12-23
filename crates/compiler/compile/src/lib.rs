//! From a logical program, a topology and a placement to a system IR file.
//!
//! A [`Pipeline`] of passes makes a [`moonlet::System`] from a [`Flat`] program and a [`Context`]; see [`pass`]. [`Placement::bind`]
//! only checks a [`Placement`] and gives a [`Plan`], which says for every axis over which parts of the topology it is divided, and
//! with how much padding, and which devices compute which layers.
//!
//! The compiler does what the placement says. It looks for no better one.
//!
//! ```
//! use moonlet_compile::Placement;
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
//! let (plan, warnings) = placement.bind(&flat, &topology).unwrap();
//! assert!(warnings.is_empty());
//! assert_eq!(plan.axes()[0].to_string(), "ffn:15▹16/chip");
//! assert_eq!(plan.inputs("f").unwrap()[1].1.to_string(), "{hidden:4, ffn:15▹16/chip} f32");
//! ```
//!
//! # Modules
//!
//! From the text to the program, and each uses only those before it: [`placement`] is the text as types, `plan` what it means for a program
//! and a topology, `divided` the IR in the middle, and `passes` the steps. [`pass`] runs them.
//!
//! # Rules of this crate
//! - Things are pointed to by number, and one table owns each kind. Entries are only added. The numbers stay inside of this
//!   crate; its types have no lifetimes and give names.
//! - Inputs are not changed, there is no global state, and all public types are `Send` and `Sync`.
//! - Mistakes look like those of `moonlet_logical`, whose [`Problem`] is used here too. A [`Mistake`] says in which file it is.

mod divided;
mod error;
pub mod pass;
mod passes;
pub mod placement;
mod plan;

pub use divided::{Divided, Gathered};
pub use error::{Failure, IrError, Mistake, PipelineError, Within};
pub use moonlet_logical::{Flat, Problem, MAX_PROBLEMS};
pub use pass::{Context, Ir, Pass, Pipeline};
pub use placement::Placement;
pub use plan::{Blocks, Plan};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
