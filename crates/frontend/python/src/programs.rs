//! Checks logical programs and compiles them.

use crate::STACK;
use crate::problems::{Gathered, Problem};
use moonlet::Topology;
use moonlet_compile::{Context, Failure, Ir, Pipeline, Placement, Within};
use moonlet_logical::{File, Options};
use moonlet_same::{Answer, same};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::thread::{Builder, scope};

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
pub(crate) fn flatten(py: Python, text: &str) -> PyResult<(Option<String>, Vec<Problem>)> {
    work(py, || match File::parse(text).and_then(|f| moonlet_logical::flatten(&f, Options::default())) {
        Ok((flat, warnings)) => (Some(flat.to_string()), Problem::all(warnings, text)),
        Err(errors) => (None, Problem::all(errors, text)),
    })
}

/// The same program in canonical form, or `None` if it cannot be read; and all mistakes.
#[pyfunction]
pub(crate) fn canonical(py: Python, text: &str) -> PyResult<(Option<String>, Vec<Problem>)> {
    work(py, || match File::parse(text) {
        Ok(file) => (Some(file.to_string()), vec![]),
        Err(errors) => (None, Problem::all(errors, text)),
    })
}

/// Makes the text of a system from the texts of a logical program, a topology and a placement, or `None` if there are
/// mistakes. Then come the mistakes or warnings in each of the three. Those without a place that are about two of
/// them stand with the placement; what the model computes and the placement does not fit stands with the model.
///
/// Last comes what is gathered in the middle of the program.
///
/// The system is compared with the model if `compare` is true. It is an error of Python if it computes something else, because
/// that is a mistake of the compiler, and a warning if that cannot be told.
///
/// The `use` lines of the placement are not followed.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn compile(py: Python, model: &str, topology: &str, placement: &str, compare: bool) -> PyResult<(Option<String>, Vec<Problem>, Vec<Problem>, Vec<Problem>, Vec<Gathered>)> {
    let done = work(py, || {
        let (mut of_model, mut on_devices, mut in_placement, mut gathers) = (vec![], vec![], vec![], vec![]);
        // all three are read before the first mistake stops anything
        let flat = File::parse(model).and_then(|f| moonlet_logical::flatten(&f, Options::default())).map_err(|e| of_model = Problem::all(e, model));
        let devices = Topology::parse("", topology).map_err(|e| on_devices.push(Problem::in_topology(e, topology)));
        let placed = Placement::parse(placement).map_err(|e| in_placement = Problem::all(e, placement));
        let (Ok((flat, warnings)), Ok(devices), Ok(placed)) = (flat, devices, placed) else {
            return Ok((None, of_model, on_devices, in_placement, gathers));
        };
        of_model = Problem::all(warnings, model);
        let function = placed.function.to_string();
        let wrong = |shown| format!("the result does not compute what the model says, which is a mistake of the compiler and not of the input\n{shown}");
        let system = match Pipeline::standard().run(&Context::new(placed, devices), flat.clone(), None) {
            Ok(done) => {
                in_placement = Problem::all(done.warnings, placement);
                gathers = done.gathers.into_iter().map(|g| Gathered::of(g, model)).collect();
                if let (Ir::System(system), true) = (&done.ir, compare) {
                    match same(&flat, &function, system, &moonlet::ops::known(), &[]) {
                        Ok(Answer::Same(_)) => {}
                        Ok(Answer::Different(d)) => {
                            return Err(wrong(d.problem.show("the model", model)));
                        }
                        Err(why) if why.is_broken() => return Err(wrong(why.to_string())),
                        Err(why) => in_placement.push(Problem::new(true, format!("the result was not compared with the model: {why}"))),
                    }
                }
                Some(done.ir.to_string())
            }
            Err(Failure::Problems { problems, .. }) => {
                for m in problems {
                    match m.within {
                        Within::Model => of_model.push(Problem::in_model(m, model, placement)),
                        Within::Placement => in_placement.push(Problem::of(m.problem, placement)),
                    }
                }
                None
            }
            Err(other) => return Err(other.to_string()),
        };
        Ok((system, of_model, on_devices, in_placement, gathers))
    })?;
    done.map_err(PyRuntimeError::new_err)
}
