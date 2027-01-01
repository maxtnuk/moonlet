//! `moonlet._native`: what the Python package calls in Rust. It is not for users; what they use is written in Python.
//!
//! Everything goes in and out as values, and nothing is kept between two calls, except by `Running`.
//!
//! `programs` checks and compiles, `checks` compares a plan with its model or with a run, `pages` draws, `operations` says what a program can call, `costs` how long a plan would take, and `running` has devices
//! that stay. `summary` says what each device has and does, and `problems` is what the others find wrong.

mod checks;
mod costs;
mod operations;
mod pages;
mod problems;
mod programs;
mod running;
mod summary;

use pyo3::prelude::*;

/// Line, column and length in characters. The first two count from 1.
type Place = (usize, usize, usize);

/// The bytes of the stack of a thread for work. Enough for the deepest expressions that the checker accepts, which needs up to 1 MiB.
const STACK: usize = 8 << 20;

#[pymodule]
mod _native {
    #[pymodule_export]
    use crate::checks::{check, follow, same};
    #[pymodule_export]
    use crate::costs::{constants, estimate, wrong_constants};
    #[pymodule_export]
    use crate::operations::{Definition, decimal, definition, dtypes, formulas, is_another, names, op_line, operations, results};
    #[pymodule_export]
    use crate::pages::{page, run_page};
    #[pymodule_export]
    use crate::problems::{Gathered, Problem, Row, apart, draw, instead, mismatch, ranks};
    #[pymodule_export]
    use crate::programs::{canonical, compile, fit, flatten, joinable, topology};
    #[pymodule_export]
    use crate::running::{Running, device};
    #[pymodule_export]
    use crate::summary::{steps, summary};
}
