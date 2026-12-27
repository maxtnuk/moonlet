//! Whether a plan keeps the rules, whether it computes what a model says, and whether a run did what it says.

use crate::problems::{Problem, Row};
use crate::programs::work;
use crate::running::{Given, Names, tensors};
use moonlet::{System, SystemFile, counted};
use moonlet_follow::folder::{self, compare};
use moonlet_logical::{File, Options, flatten};
use moonlet_runtime::NpyReason;
use moonlet_same::{Answer, Unclear};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;
use std::path::PathBuf;

/// The rules that the text of a plan breaks, each with its line: what `moonlet check` finds.
#[pyfunction]
pub(crate) fn check(py: Python, text: &str) -> PyResult<Vec<Problem>> {
    work(py, || {
        let file = match SystemFile::parse("", text) {
            Ok(file) => file,
            Err(e) => return Ok(vec![Problem::in_plan(e, text)]),
        };
        let broken = file.verify().map_err(|e| PyValueError::new_err(e.to_string()))?.violations;
        Ok(broken.into_iter().map(|f| Problem::broken(f, text)).collect())
    })?
}

/// The plan, or an error if it breaks a rule: then its types say nothing.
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

/// The folder with the files of the whole inputs, or the inputs themselves.
#[derive(FromPyObject)]
pub(crate) enum Whole {
    Tensors(Vec<(String, Given)>),
    Folder(PathBuf),
}

/// The ranks, the line of their source, the text, the shapes that it compares, and why it is so.
type Finding = (Vec<usize>, String, String, Vec<Row>, Vec<String>);
/// The kind of the answer, its first line, the conditions, what was found, the help, and the notes.
type Said = (&'static str, String, Vec<String>, Vec<Finding>, Vec<String>, Vec<String>);

/// Compares a recording with a plan. `names` is as for `Running`.
#[pyfunction]
pub(crate) fn follow(py: Python, plan: &str, folder: PathBuf, inputs: Option<Whole>, names: Vec<(String, String)>) -> PyResult<Said> {
    let names = Names::new(names);
    let (at, given) = match inputs {
        None => (None, None),
        Some(Whole::Folder(folder)) => (Some(folder), None),
        Some(Whole::Tensors(all)) => (None, Some(names.given(all)?)),
    };
    let system = work(py, || sound(plan))??;
    let given = given.map(|all| tensors(&all).map_err(|e| names.error(e, &all))).transpose()?;
    let whole = at.as_deref().map(folder::Given::Folder).or(given.as_ref().map(folder::Given::Tensors));
    let said = work(py, || compare(&system, &folder, whole, "inputs="))?.map_err(of_logs)?;
    let (kind, first) = (said.kind.name(), said.first());
    Ok((kind, first, said.conditions, said.findings.into_iter().map(|f| (f.ranks, f.place, f.text, f.shapes.into_iter().map(Row).collect(), f.notes)).collect(), said.help, said.notes))
}

/// A file that cannot be opened is an `OSError`, as everywhere in Python.
pub(crate) fn of_logs(e: folder::Error) -> PyErr {
    let kind = match &e {
        folder::Error::Io { error, .. } => Some(error.kind()),
        folder::Error::NoFolder { .. } | folder::Error::NoFiles { .. } | folder::Error::NoInputs { .. } => Some(io::ErrorKind::NotFound),
        folder::Error::IsFile { .. } => Some(io::ErrorKind::NotADirectory),
        folder::Error::Npy(e) => match &e.reason {
            NpyReason::Io(error) => Some(error.kind()),
            _ => None,
        },
        _ => None,
    };
    kind.map_or_else(|| PyValueError::new_err(e.to_string()), |kind| io::Error::new(kind, e.to_string()).into())
}
