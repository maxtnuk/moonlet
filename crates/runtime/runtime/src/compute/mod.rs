//! What executes compute instructions.
//!
//! - `backend`: [`Backend`], a device whose values are in the memory of the host, and [`Compute`], one instruction as it sees it
//! - `kernels`: [`Kernels`], a backend with one function for every instruction
//! - `rules`: [`check_rules`], whether functions do what the definitions of their instructions say

mod backend;
mod kernels;
mod rules;

pub(crate) use backend::format;
pub use backend::{Backend, Compute, Shapes};
pub use kernels::{Kernel, Kernels, OpTable};
pub use rules::{check_rules, random, Outcome, Tried};
