//! Checks logical programs and compiles them.

use crate::STACK;
use crate::problems::{Gathered, Problem};
use moonlet::error::TopologyError;
use moonlet::topology::{ElementId, ElementIndex};
use moonlet::{Axis, ParseError, ParseReason, Topology};
use moonlet_compile::{Context, Failure, Ir, Pipeline, Placement, Within};
use moonlet_logical::flat::FlatInput;
use moonlet_logical::{File, Options};
use moonlet_same::{Answer, Unclear, same};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::thread::{Builder, scope};

/// Runs `f` in a thread of its own, because the stack of the caller can be too small, and running out of it would
/// end the whole process. Other Python threads run meanwhile. A panic becomes a `RuntimeError`.
pub(crate) fn work<T: Send>(py: Python, f: impl FnOnce() -> T + Send) -> PyResult<T> {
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

/// The device and the levels, from the inside out, and whether there are `element` or `edge` lines. Only a device is no mistake here, because
/// Python adds the levels one after the other.
#[pyfunction]
pub(crate) fn topology(py: Python, text: &str) -> PyResult<(Vec<String>, bool, Option<Problem>)> {
    work(py, || match Topology::parse("", text) {
        Ok(t) => {
            let names = [&t.device].into_iter().chain(t.levels.iter().map(|l| &l.name));
            (names.map(|n| n.to_string()).collect(), !(t.elements.is_empty() && t.edges.is_empty()), None)
        }
        Err(ParseError { reason: ParseReason::Topology(TopologyError::NoLevels), .. }) => (vec![], false, None),
        Err(e) => (vec![], false, Some(Problem::in_topology(e, text))),
    })
}

/// What the numbers of a device count, the outermost first; and all that an edge can join, with the devices first: the name, how many of its
/// first numbers are those of groups, and the numbers of each. The topology has no mistakes.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn joinable(py: Python, text: &str) -> PyResult<(Vec<String>, Vec<(String, usize, Vec<Vec<usize>>)>)> {
    work(py, || {
        let t = Topology::parse("", text).expect("a topology without mistakes");
        let g = t.graph().expect("reading it made the graph");
        // the number of a level without links of its own is part of the number below it
        let own = |i: usize| !g.levels.get(i + 1).is_some_and(|l| l.inherited);
        let counted: Vec<String> = g.levels.iter().enumerate().filter(|(i, _)| own(*i)).map(|(_, l)| l.sub.to_string()).collect();
        let mut all: Vec<(String, usize, Vec<Vec<usize>>)> = vec![];
        for (ElementId { base, index }, _) in &g.elements {
            // an edge line cannot name what has no number, such as the switch of the outermost group
            if index.is_empty() {
                continue;
            }
            let name = base.to_string();
            if let Some(same) = all.iter_mut().find(|(n, ..)| *n == name) {
                same.2.push(index.clone());
                continue;
            }
            let written = t.elements.iter().filter(|l| l.base == *base).map(|l| groups(&l.index, counted.len())).min();
            all.push((name, written.unwrap_or(index.len()), vec![index.clone()]));
        }
        (counted, all)
    })
}

/// How many of the first numbers of an `element` line are those of groups, if a device has `depth`: 1 for `nic[n, 0..1]`. Of `nic[0..3, 0..1]`
/// it is not known, because the first number need not be that of a node.
fn groups(index: &[ElementIndex], depth: usize) -> usize {
    let at = |i: usize, back: usize| i + back == depth;
    let known = |(i, x): (usize, &ElementIndex)| match x {
        ElementIndex::Var(v) => at(i, if v.as_str() == "c" { 1 } else { 2 }),
        _ => false,
    };
    index.iter().enumerate().rposition(known).map_or(0, |i| i + 1)
}

/// Compares a placement with its model and its topology, and compiles nothing. Gives what a device has of every input of the
/// function that is placed, or `None` if there are mistakes; and the mistakes in the model and in the placement. The topology has none.
///
/// Whether every step of the model can read its pieces is only known after compiling.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn fit(py: Python, model: &str, topology: &str, placement: &str) -> PyResult<(Option<Vec<(String, String)>>, Vec<Problem>, Vec<Problem>)> {
    let done = work(py, || {
        let devices = Topology::parse("", topology)?;
        // both are read before the first mistake stops anything
        let flat = File::parse(model).and_then(|f| moonlet_logical::flatten(&f, Options::default()));
        let placed = Placement::parse(placement);
        let (flat, placed) = match (flat, placed) {
            (Ok((flat, _)), Ok(placed)) => (flat, placed),
            (flat, placed) => {
                let wrong = |all: Option<Vec<_>>, text| all.map_or(vec![], |all| Problem::all(all, text));
                return Ok((None, wrong(flat.err(), model), wrong(placed.err(), placement)));
            }
        };
        if let Err(all) = placed.check_sizes(&flat) {
            return Ok((None, all.into_iter().map(|m| Problem::in_model(m, model, placement)).collect(), vec![]));
        }
        Ok::<_, ParseError>(match placed.bind(&flat, &devices) {
            Ok((plan, _)) => {
                let axes = |all: &[Axis]| all.iter().map(Axis::to_string).collect::<Vec<_>>().join(", ");
                (Some(plan.pieces_of_inputs().iter().map(|(name, all)| (name.to_string(), format!("{{{}}}", axes(all)))).collect()), vec![], vec![])
            }
            Err(all) => (None, vec![], Problem::all(all, placement)),
        })
    })?;
    done.map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// The names that this input can have in a plan, without the entry of a layer after an `@`, if they are not those of the model. Which one it is
/// depends on whether its layers are repeated: entry 1 of 2 of `p.layers.k` is `p_layers_k@1` or `p_layers_k_l1`.
fn names(input: &FlatInput) -> Vec<(String, String)> {
    let whole = &input.whole.as_ref().unwrap_or(&input.value).name;
    let own = input.own_file().map(|(name, _)| name);
    let all = [Some(input.value.name.clone()), own, Some(whole.clone())].into_iter().flatten();
    all.filter_map(|plan| Some((format!("{}{}", input.path, plan.strip_prefix(whole)?), plan))).filter(|(model, plan)| model != plan).collect()
}

/// Makes the text of a system from the texts of a logical program, a topology and a placement, or `None` if there are
/// mistakes. Then come the mistakes or warnings in each of the three. Those without a place that are about two of
/// them stand with the placement; what the model computes and the placement does not fit stands with the model.
///
/// Then comes what is gathered in the middle of the program, and last the inputs that the plan calls differently than the model, as pairs of both:
/// `p.gate` and `p_gate`.
///
/// The system is compared with the model if `compare` is true. It is an error of Python if it computes something else, because
/// that is a mistake of the compiler, and a warning if that cannot be told.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn compile(py: Python, model: &str, topology: &str, placement: &str, compare: bool) -> PyResult<(Option<String>, Vec<Problem>, Vec<Problem>, Vec<Problem>, Vec<Gathered>, Vec<(String, String)>)> {
    let done = work(py, || {
        let (mut of_model, mut on_devices, mut in_placement, mut gathers) = (vec![], vec![], vec![], vec![]);
        // all three are read before the first mistake stops anything
        let flat = File::parse(model).and_then(|f| moonlet_logical::flatten(&f, Options::default())).map_err(|e| of_model = Problem::all(e, model));
        let devices = Topology::parse("", topology).map_err(|e| on_devices.push(Problem::in_topology(e, topology)));
        let placed = Placement::parse(placement).map_err(|e| in_placement = Problem::all(e, placement));
        let (Ok((flat, warnings)), Ok(devices), Ok(placed)) = (flat, devices, placed) else {
            return Ok((None, of_model, on_devices, in_placement, gathers, vec![]));
        };
        of_model = Problem::all(warnings, model);
        let (function, in_pieces) = (placed.function.to_string(), placed.time().is_some());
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
                        // without pieces, the compiler writes the lines of the model, so there is no other way that could be right too
                        Err(Unclear::Unproven(d)) if !in_pieces => return Err(wrong(d.problem.show("the model", model))),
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
        let names = flat.functions.iter().filter(|f| f.name == function).flat_map(|f| &f.inputs).flat_map(names).collect();
        Ok((system, of_model, on_devices, in_placement, gathers, names))
    })?;
    done.map_err(PyRuntimeError::new_err)
}
