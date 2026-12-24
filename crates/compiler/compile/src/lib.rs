//! From a logical program, a topology and a placement to a system IR file. A [`Pipeline`] of passes makes it (see [`pass`]), and
//! [`Placement::bind`] only checks the placement.
//!
//! It looks for no better placement than the one that it is given.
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
//! # Rules of this crate
//! - Things are pointed to by number, and one table owns each kind. The numbers stay inside of this crate; its types have no lifetimes.
//! - Inputs are not changed, there is no global state, and all public types are `Send` and `Sync`.

mod divided;
mod error;
pub mod pass;
mod passes;
pub mod placement;
mod plan;
pub mod why;

pub use divided::{Divided, Gathered};
pub use error::{Failure, IrError, Mistake, PipelineError, Within};
pub use moonlet_logical::{Flat, Problem, MAX_PROBLEMS};
pub use pass::{Context, Ir, Pass, Pipeline};
pub use placement::Placement;
pub use plan::{Blocks, Plan};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
