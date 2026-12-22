//! `moonlet._native`: what the Python package calls in Rust. It is not for users; what they use is written in Python.
//!
//! Everything goes in and out as values, and nothing is kept between two calls.

use pyo3::prelude::*;

/// Line, column and length in characters. The first two count from 1.
type Place = (usize, usize, usize);

type Argument = Option<&'static str>;
/// See `operations`.
type Operation = (&'static str, Argument, Argument, usize, Argument);

/// One mistake or warning.
#[pyclass(frozen, get_all, module = "moonlet._native")]
struct Problem {
    warning: bool,
    message: String,
    place: Option<Place>,
    help: Vec<String>,
    /// The calls that led here, innermost first: the function called, and where.
    calls: Vec<(String, Option<Place>)>,
}

#[pymodule]
mod _native {
    use super::{Operation, Place};
    #[pymodule_export]
    use super::Problem;
    use moonlet_logical::syntax::{MAX_NAME, RESERVED};
    use moonlet_logical::{Decimal, File, Options, Pos, ops};
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use std::thread::{Builder, scope};

    fn values(all: Vec<moonlet_logical::Problem>, text: &str) -> Vec<Problem> {
        let place = |p: Pos| -> Option<Place> { p.place(text).map(|p| (p.line, p.column, p.length)) };
        let value = |p: moonlet_logical::Problem| Problem {
            warning: p.warning,
            message: p.message,
            place: place(p.pos),
            help: p.help,
            calls: p.calls.into_iter().map(|(function, at)| (function, place(at))).collect(),
        };
        all.into_iter().map(value).collect()
    }

    /// Enough for the deepest expressions that the checker accepts, which needs up to 1 MiB.
    const STACK: usize = 8 << 20;

    /// Runs `f` in a thread of its own, because the stack of the caller can be too small, and running out of it would
    /// end the whole process. Other Python threads run meanwhile. A panic becomes a `RuntimeError`.
    fn work<T: Send>(py: Python, f: impl FnOnce() -> T + Send) -> PyResult<T> {
        let done = py.detach(|| scope(|s| Builder::new().stack_size(STACK).spawn_scoped(s, f).map(|t| t.join())))?;
        done.map_err(|e| {
            let why = e.downcast_ref::<String>().map(|s| s.as_str()).or(e.downcast_ref::<&str>().copied());
            PyRuntimeError::new_err(format!("this is a mistake in moonlet, not in the model: {}", why.unwrap_or("panic")))
        })
    }

    /// Checks a logical program. Gives it with one computation in each line, or `None` if there are mistakes; and all
    /// mistakes or warnings.
    #[pyfunction]
    fn flatten(py: Python, text: &str) -> PyResult<(Option<String>, Vec<Problem>)> {
        work(py, || match File::parse(text).and_then(|f| moonlet_logical::flatten(&f, Options::default())) {
            Ok((flat, warnings)) => (Some(flat.to_string()), values(warnings, text)),
            Err(errors) => (None, values(errors, text)),
        })
    }

    /// The same program in canonical form, or `None` if it cannot be read; and all mistakes.
    #[pyfunction]
    fn canonical(py: Python, text: &str) -> PyResult<(Option<String>, Vec<Problem>)> {
        work(py, || match File::parse(text) {
            Ok(file) => (Some(file.to_string()), vec![]),
            Err(errors) => (None, values(errors, text)),
        })
    }

    /// The operations that a program can call by name: the name, the argument for the axis to work along, the one for
    /// the axis that replaces it, the number of results, and the argument that is a number.
    #[pyfunction]
    fn operations() -> Vec<Operation> {
        ops::all().iter().map(|o| (o.name, o.axis, o.new_axis, o.results, o.decimal.map(|d| d.0))).collect()
    }

    /// How a number is written, or `None` if it is negative or not finite.
    #[pyfunction]
    fn decimal(n: f64) -> Option<String> {
        Decimal::new(n).map(|d| d.to_string())
    }

    /// Words that cannot be names, and the length of the longest name.
    #[pyfunction]
    fn names() -> (Vec<&'static str>, usize) {
        (RESERVED.to_vec(), MAX_NAME)
    }
}
