//! Whether a plan keeps the rules, and whether it computes what a model says.

use crate::problems::Problem;
use crate::programs::work;
use moonlet::{System, SystemFile, counted};
use moonlet_logical::{File, Options, flatten};
use moonlet_same::{Answer, Unclear};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The rules that the text of a plan breaks, each with its line: what `moonlet check` finds.
#[pyfunction]
pub(crate) fn check(py: Python, text: &str) -> PyResult<Vec<Problem>> {
    work(py, || {
        let file = match SystemFile::parse("", text) {
            Ok(file) => file,
            Err(e) => return Ok(vec![Problem::in_plan(e, text)]),
        };
        let broken = file.verify().map_err(|e| PyValueError::new_err(e.to_string()))?.violations;
        Ok(broken.into_iter().map(|f| Problem::at_line(format!("{}: {}", f.rule, f.detail), f.line, text)).collect())
    })?
}

/// With a rule broken, the types say nothing.
fn sound(text: &str) -> PyResult<System> {
    let system = System::parse("plan", text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let broken = system.verify().map_err(|e| PyValueError::new_err(e.to_string()))?.violations;
    match broken.first() {
        Some(first) => Err(PyValueError::new_err(format!("the plan has {}, so its types say nothing. The first is {first}", counted(broken.len(), "violation")))),
        None => Ok(system),
    }
}

/// The answer, `None` if the model has mistakes, and for `same` the results that stay in pieces; the instruction that computes something else; and the reason.
type Same = (Option<&'static str>, Vec<String>, Option<String>, Vec<Problem>);

/// Compares a plan with a function of a model, and runs nothing. If the model has mistakes, there is no answer, and they are the reasons.
#[pyfunction]
pub(crate) fn same(py: Python, plan: &str, model: &str, function: &str) -> PyResult<Same> {
    work(py, || {
        let flat = match File::parse(model).and_then(|f| flatten(&f, Options::default())) {
            Ok((flat, _)) => flat,
            Err(all) => return Ok((None, vec![], None, Problem::all(all, model))),
        };
        let system = sound(plan)?;
        Ok(match moonlet_same::same(&flat, function, &system, &moonlet::ops::known(), &[]) {
            Ok(Answer::Same(same)) => {
                let pieces = same.divided.iter().map(|(v, ty)| format!("the result {v} is in pieces, which together are the value of the model: {ty}"));
                (Some("same"), pieces.collect(), None, vec![])
            }
            Ok(Answer::Different(d)) => (Some("different"), vec![], d.at.map(|at| at.to_string()), vec![Problem::of(d.problem, model)]),
            Err(Unclear::Unproven(d)) => {
                let mut problem = d.problem;
                problem.help.push("nothing proves that the result is another one: it can be computed in another way".into());
                (Some("unclear"), vec![], d.at.map(|at| at.to_string()), vec![Problem::of(problem, model)])
            }
            Err(e) => (Some("unclear"), vec![], None, vec![Problem::new(false, e.to_string())]),
        })
    })?
}
