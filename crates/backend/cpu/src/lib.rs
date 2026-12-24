//! A plain CPU backend: simple loops on one thread, written to be read and not to be fast.
//!
//! It executes every compute instruction of the core form. SPEC 3.3 has the formulas. [`Backend::supports`] refuses what is
//! missing, such as a `rename` with a range condition, before a run starts. [`kernels`] has the same functions in a table to
//! which others can be added.
//!
//! - Cells are matched by the **names** of their axes. The order in which a value has its axes makes no difference.
//! - **Padded cells** are not computed with, and in every result they are 0, as its type says.

mod error;
mod kernels;
pub mod loops;

pub use error::PlanError;
pub use kernels::kernels;

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use moonlet_runtime::{Backend, Compute, Kernels, Reason, Tensor};
use std::sync::LazyLock;

/// The backend. It has no state. All memories of a topology are the memory of the host here ([`Backend::imitates_memories`]).
pub struct Cpu;

static KERNELS: LazyLock<Kernels> = LazyLock::new(kernels);

impl Backend for Cpu {
    fn name(&self) -> &str {
        KERNELS.name()
    }

    fn supports(&self, c: &Compute) -> Result<(), Reason> {
        KERNELS.supports(c)
    }

    fn run(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Tensor, Reason> {
        KERNELS.run(c, inputs)
    }

    fn run_multi_output(&self, c: &Compute, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Reason> {
        KERNELS.run_multi_output(c, inputs)
    }

    fn run_reusing_inputs(&self, c: &Compute, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Reason> {
        KERNELS.run_reusing_inputs(c, inputs)
    }

    fn imitates_memories(&self) -> bool {
        KERNELS.imitates_memories()
    }
}
