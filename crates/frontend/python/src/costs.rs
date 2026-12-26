//! Estimated times of the instructions of a plan, by the model `basic` of `moonlet-cost`.

use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_cost::{CostModel, Fact, Loaded, Seconds, Times, facts, schedule};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::fmt::Display;

/// Multiplications and bytes of memory in a second, the latency of links, the speeds of single instructions, the start of one, their steps, and the bytes of the
/// other memories in a second.
pub(crate) type Constants = (f64, f64, BTreeMap<String, Seconds>, BTreeMap<String, f64>, Seconds, BTreeMap<String, Seconds>, BTreeMap<String, f64>);

pub(crate) fn basic((muls_per_s, memory_bytes_per_s, latency, bytes_per_s, start, step, memories): Constants) -> Basic {
    Basic { muls_per_s, memory_bytes_per_s, memories, latency, bytes_per_s, start, step }
}

fn wrong(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The constants of a file. What is wrong raises `ValueError`.
#[pyfunction]
pub(crate) fn constants(text: &str) -> PyResult<Constants> {
    let Basic { muls_per_s, memory_bytes_per_s, memories, latency, bytes_per_s, start, step } = Basic::parse(text).map_err(wrong)?;
    Ok((muls_per_s, memory_bytes_per_s, latency, bytes_per_s, start, step, memories))
}

/// What is wrong with the constants, or `None`.
#[pyfunction]
pub(crate) fn wrong_constants(constants: Constants) -> Option<String> {
    basic(constants).check().err().map(|e| e.to_string())
}

/// Where an instruction is, the numbers of its rounds, its name, and its seconds or why there are none.
type Timed = (String, Vec<usize>, &'static str, Option<Seconds>, Option<String>);

/// The number of an instruction, the devices that run it together, and from when to when.
type Spans = Vec<(usize, Vec<usize>, Seconds, Seconds)>;

/// In this order:
///
/// - the seconds of one line after the other, and overlapped
/// - the part of the communication that is hidden
/// - what is not hidden: the number of the instruction, for how long, and why
/// - when every line runs, one after the other, and overlapped
type Lanes = (Seconds, Seconds, Option<f64>, Vec<(usize, Seconds, String)>, Spans, Spans);

fn spans(all: &[Fact], known: &[Seconds], overlap: bool) -> Spans {
    let times = Times::new(all, known, overlap);
    (0..all.len()).flat_map(|line| times.spans(line).into_iter().map(move |s| (line, s.devices, s.start, s.end))).collect()
}

/// The times of all instructions, and when they run if all have one. With `loaded`, a `load` takes no time.
#[pyfunction]
pub(crate) fn estimate(py: Python, plan: &str, constants: Constants, loaded: bool) -> PyResult<(Vec<Timed>, Option<Lanes>)> {
    let model = basic(constants);
    let without_load = Loaded(model.clone());
    py.detach(|| {
        let model: &dyn CostModel = if loaded { &without_load } else { &model };
        let all = facts(&System::parse("plan", plan).map_err(wrong)?).map_err(wrong)?;
        let times: Vec<_> = all.iter().map(|f| f.work.time(model)).collect();
        let known: Option<Vec<Seconds>> = times.iter().map(|t| t.as_ref().ok().copied()).collect();
        let lanes = known.map(|known| {
            let s = schedule(&all, &known);
            (s.one_by_one, s.overlapped, s.hidden, s.exposed.into_iter().map(|e| (e.line, e.seconds, e.to_string())).collect(), spans(&all, &known, false), spans(&all, &known, true))
        });
        let timed = all.into_iter().zip(times).map(|(f, t)| (f.at, f.rounds.iter().map(|r| r.number).collect(), f.work.kind(), t.as_ref().ok().copied(), t.err().map(|e| e.to_string())));
        Ok((timed.collect(), lanes))
    })
}
