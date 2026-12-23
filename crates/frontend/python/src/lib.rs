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
    /// If the mistake is in the model: the lines of the placement that divide what is computed there.
    divided: Vec<Place>,
}

#[pymodule]
mod _native {
    use super::{Operation, Place};
    #[pymodule_export]
    use super::Problem;
    use moonlet::ops::AttrKind;
    use moonlet::{Name, OpDef, ParseError, Topology};
    use moonlet_compile::{Context, Failure, Mistake, Pipeline, Placement, Within};
    use moonlet_logical::syntax::{MAX_NAME, RESERVED};
    use moonlet_logical::{Decimal, File, Options, Pos, ops};
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::prelude::*;
    use std::thread::{Builder, scope};

    fn place(p: Pos, text: &str) -> Option<Place> {
        p.place(text).map(|p| (p.line, p.column, p.length))
    }

    fn value(p: moonlet_logical::Problem, text: &str) -> Problem {
        Problem {
            warning: p.warning,
            message: p.message,
            place: place(p.pos, text),
            help: p.help,
            calls: p.calls.into_iter().map(|(function, at)| (function, place(at, text))).collect(),
            divided: vec![],
        }
    }

    fn values(all: Vec<moonlet_logical::Problem>, text: &str) -> Vec<Problem> {
        all.into_iter().map(|p| value(p, text)).collect()
    }

    /// A mistake that the compiler found in the model.
    fn in_model(m: Mistake, model: &str, placement: &str) -> Problem {
        let divided = m.divided_in(placement).into_iter().filter_map(|p| place(p, placement)).collect();
        Problem { divided, ..value(m.problem, model) }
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

    /// A mistake in a topology, with the place that it names: a word, a whole line, or none.
    fn in_topology(e: ParseError, text: &str) -> Problem {
        let line = e.line.checked_sub(1).and_then(|n| text.lines().nth(n)).unwrap_or("");
        let code = line.split('#').next().unwrap_or("").trim_end();
        let word = |from: usize| line.chars().skip(from).take_while(|c| Name::allows(*c)).count().max(1);
        let place = match (e.line, e.column) {
            (0, _) => None,
            (n, 0) => {
                let indent = code.chars().take_while(|c| c.is_whitespace()).count();
                Some((n, indent + 1, (code.chars().count() - indent).max(1)))
            }
            (n, column) => Some((n, column, word(column - 1))),
        };
        Problem { warning: false, message: e.reason.to_string(), place, help: vec![], calls: vec![], divided: vec![] }
    }

    /// Makes the text of a system from the texts of a logical program, a topology and a placement, or `None` if there are
    /// mistakes. Then come the mistakes or warnings in each of the three. Those without a place that are about two of
    /// them stand with the placement; what the model computes and the placement does not fit stands with the model.
    ///
    /// The `use` lines of the placement are not followed.
    #[pyfunction]
    #[allow(clippy::type_complexity)]
    fn compile(py: Python, model: &str, topology: &str, placement: &str) -> PyResult<(Option<String>, Vec<Problem>, Vec<Problem>, Vec<Problem>)> {
        let done = work(py, || {
            let (mut of_model, mut on_devices, mut in_placement) = (vec![], vec![], vec![]);
            // all three are read before the first mistake stops anything
            let flat = File::parse(model).and_then(|f| moonlet_logical::flatten(&f, Options::default())).map_err(|e| of_model = values(e, model));
            let devices = Topology::parse("", topology).map_err(|e| on_devices.push(in_topology(e, topology)));
            let placed = Placement::parse(placement).map_err(|e| in_placement = values(e, placement));
            let (Ok((flat, warnings)), Ok(devices), Ok(placed)) = (flat, devices, placed) else {
                return Ok((None, of_model, on_devices, in_placement));
            };
            of_model = values(warnings, model);
            let system = match Pipeline::standard().run(&Context::new(placed, devices), flat, None) {
                Ok(done) => {
                    in_placement = values(done.warnings, placement);
                    Some(done.ir.to_string())
                }
                Err(Failure::Problems { problems, .. }) => {
                    for m in problems {
                        match m.within {
                            Within::Model => of_model.push(in_model(m, model, placement)),
                            Within::Placement => in_placement.push(value(m.problem, placement)),
                        }
                    }
                    None
                }
                Err(other) => return Err(other.to_string()),
            };
            Ok((system, of_model, on_devices, in_placement))
        })?;
        done.map_err(PyRuntimeError::new_err)
    }

    /// The operations that a program can call by name: the name, the argument for the axis to work along, the one for
    /// the axis that replaces it, the number of results, and the argument that is a number.
    #[pyfunction]
    fn operations() -> Vec<Operation> {
        let line = |l: &str| OpDef::read_ascii(l, &moonlet::ops::known()).expect("a definition");
        let all = ops::standard().values().map(|d| (**d).clone()).chain(ops::LINES.map(line));
        let one = |d: OpDef| {
            let key = |kind| d.attributes().find(|a| a.1 == kind).map(|a| a.0);
            (d.name(), key(AttrKind::Axis), key(AttrKind::NewAxis), d.results(), key(AttrKind::Decimal))
        };
        all.map(one).collect()
    }

    /// The `op` line of an operation, or `None` if every program can call it without one.
    #[pyfunction]
    fn op_line(name: &str) -> Option<String> {
        ops::line(name).map(|l| format!("op {l}"))
    }

    /// How a number is written, or `None` if it is negative or not finite.
    #[pyfunction]
    fn decimal(n: f64) -> Option<String> {
        Decimal::new(n).map(|d| d.to_string())
    }

    /// The names of the element types, and the one of an input that says none.
    #[pyfunction]
    fn dtypes() -> (Vec<String>, String) {
        (moonlet::dtype::DTypes::standard().names().into_iter().map(String::from).collect(), moonlet_logical::usual().to_string())
    }

    /// Words that cannot be names, and the length of the longest name.
    #[pyfunction]
    fn names() -> (Vec<&'static str>, usize) {
        (RESERVED.to_vec(), MAX_NAME)
    }
}
