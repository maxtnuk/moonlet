//! Estimated times of the instructions of a plan, by the model `basic` of `moonlet-cost`.

use moonlet::System;
use moonlet_cost::models::Basic;
use moonlet_cost::{Seconds, facts};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::fmt::Display;

/// Multiplications and bytes of memory in a second, the latency of links, and the speeds of single instructions.
type Constants = (f64, f64, BTreeMap<String, Seconds>, BTreeMap<String, f64>);

fn basic((muls_per_s, memory_bytes_per_s, latency, bytes_per_s): Constants) -> Basic {
    Basic { muls_per_s, memory_bytes_per_s, latency, bytes_per_s }
}

fn wrong(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The constants of a file.
#[pyfunction]
pub(crate) fn constants(text: &str) -> PyResult<Constants> {
    let Basic { muls_per_s, memory_bytes_per_s, latency, bytes_per_s } = Basic::parse(text).map_err(wrong)?;
    Ok((muls_per_s, memory_bytes_per_s, latency, bytes_per_s))
}

/// What is wrong with constants, or `None`.
#[pyfunction]
pub(crate) fn wrong_constants(constants: Constants) -> Option<String> {
    basic(constants).check().err().map(|e| e.to_string())
}

/// For every instruction: where it is, its name, and its seconds or why there are none.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub(crate) fn estimate(py: Python, plan: &str, constants: Constants) -> PyResult<Vec<(String, &'static str, Option<Seconds>, Option<String>)>> {
    let model = basic(constants);
    py.detach(|| {
        let all = facts(&System::parse("plan", plan).map_err(wrong)?).map_err(wrong)?;
        Ok(all.into_iter().map(|f| {
            let time = f.work.time(&model).map_err(|e| e.to_string());
            (f.at, f.work.kind(), time.as_ref().ok().copied(), time.err())
        }).collect())
    })
}
