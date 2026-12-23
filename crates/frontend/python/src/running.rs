//! Devices that stay, for `moonlet.running`.

use crate::STACK;
use moonlet::Type;
use moonlet_cpu::Cpu;
use moonlet_device::{Carry, Error, Format, Parts, Start, StepsError, Stopper, Tensor};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyByteArray;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Mutex, PoisonError};
use std::thread::{Builder, scope};
use std::time::Duration;

/// The format as `memoryview` calls it, the shape, and the bytes of the cells.
type Given = (char, Vec<usize>, PyBackedBytes);
type Back<'py> = (char, Vec<usize>, Bound<'py, PyByteArray>);

/// How long Ctrl-C can take to be seen.
const SOON: Duration = Duration::from_millis(50);

/// Runs `f` in another thread, while other Python threads can run and this one looks for Ctrl-C. Then it calls `stop`, which has to end `f`.
fn waiting<T: Send>(py: Python, f: impl FnOnce() -> T + Send, stop: impl Fn()) -> PyResult<T> {
    scope(|s| {
        let (done, mut wait) = channel();
        let work = Builder::new().stack_size(STACK).spawn_scoped(s, move || {
            let x = f();
            // nobody can have stopped waiting
            let _ = done.send(());
            x
        })?;
        let mut interrupted = Ok(());
        // the channel closes if f panics
        let mut soon = || {
            let wait = &mut wait;
            py.detach(move || wait.recv_timeout(SOON))
        };
        while soon() == Err(RecvTimeoutError::Timeout) {
            if interrupted.is_ok() {
                interrupted = py.check_signals();
                if interrupted.is_err() {
                    stop();
                }
            }
        }
        let x = work.join().map_err(|_| PyRuntimeError::new_err("this is a mistake in moonlet: the thread that talks to the devices has failed"))?;
        interrupted.and_then(|_| py.check_signals()).map(|_| x)
    })
}

/// What the caller can do better is a `ValueError`. After a `RuntimeError`, the devices are gone.
fn error(e: Error) -> PyErr {
    let gone = |e: &Error| matches!(e, Error::Steps(StepsError::Failed { .. } | StepsError::Over { .. } | StepsError::Stopped) | Error::Tcp(_) | Error::Start { .. });
    if gone(&e) { PyRuntimeError::new_err(e.to_string()) } else { PyValueError::new_err(e.to_string()) }
}

fn tensors(all: &[(String, Given)]) -> Result<BTreeMap<String, Tensor>, Error> {
    let tensor = |(name, (format, shape, bytes)): &(String, Given)| {
        let dtype = match format {
            'e' => "f16",
            'f' => "f32",
            'd' => "f64",
            'i' => "i32",
            _ => "i64",
        };
        let x = Format::standard(dtype).decode(bytes, shape).map_err(|error| StepsError::Value { input: name.clone(), error })?;
        Ok((name.clone(), x))
    };
    all.iter().map(tensor).collect()
}

/// `bf16` is what no `memoryview` has, but `f32` has all its numbers.
fn back(ty: &Type, x: &Tensor) -> Result<(char, Vec<usize>, Vec<u8>), Error> {
    let (format, dtype) = match ty.elem.dtype.name() {
        "f16" => ('e', "f16"),
        "bf16" | "f32" => ('f', "f32"),
        "i32" => ('i', "i32"),
        "i64" => ('q', "i64"),
        _ => ('d', "f64"),
    };
    Ok((format, x.shape().to_vec(), Format::standard(dtype).encode(x).map_err(moonlet_runtime::Error::from)?))
}

/// Devices that wait for inputs.
#[pyclass(frozen, module = "moonlet._native")]
pub struct Running {
    all: Mutex<Option<moonlet_device::Running<'static>>>,
    stopper: Stopper,
    #[pyo3(get)]
    inputs: Vec<String>,
    #[pyo3(get)]
    returns: Vec<String>,
    #[pyo3(get)]
    processes: Vec<u32>,
}

impl Running {
    fn with<T: Send>(&self, py: Python, f: impl FnOnce(&mut moonlet_device::Running<'static>) -> Result<T, Error> + Send) -> PyResult<T> {
        let work = || self.all.lock().unwrap_or_else(PoisonError::into_inner).as_mut().map(f);
        waiting(py, work, || self.stopper.stop())?.ok_or_else(|| PyRuntimeError::new_err("the devices have ended, because close was called"))?.map_err(error)
    }
}

#[pymethods]
impl Running {
    /// Starts the devices of a system. `folder` does not exist yet, and is needed only until this returns. `program` is what starts Python,
    /// and `before` are its arguments up to those for `device`. `others` has another program for some kinds of devices. Without `carry`, the
    /// names say which results stay.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python, system: &str, folder: &str, program: &str, before: Vec<String>, others: BTreeMap<String, PathBuf>, first: Vec<(String, Given)>, carry: Option<Vec<(String, String)>>, limit: f64) -> PyResult<Running> {
        let limit = Duration::try_from_secs_f64(limit).map_err(|e| PyValueError::new_err(format!("limit: {e}")))?;
        let files = moonlet_split::split(system).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let start = || {
            moonlet_device::write_folder(folder, &files)?;
            let parts = Parts::read(folder, &files)?;
            let carry = carry.map(|c| c.into_iter().map(|(result, input)| Carry { input, result }).collect()).unwrap_or_else(|| parts.carried());
            parts.has_kinds(others.keys().map(String::as_str))?;
            let how = |d: &moonlet_device::Planned| match others.get(d.kind.as_str()) {
                Some(file) => Start::Program(file.clone()),
                None => Start::Through { file: program.into(), before: before.clone() },
            };
            parts.start(folder, &Cpu, how, tensors(&first)?, carry, limit)
        };
        let all = waiting(py, start, || ())?.map_err(error)?;
        Ok(Running {
            stopper: all.stopper().map_err(error)?,
            inputs: all.inputs().keys().cloned().collect(),
            returns: all.returns().map(|v| v.name.to_string()).collect(),
            processes: all.processes().to_vec(),
            all: Mutex::new(Some(all)),
        })
    }

    fn run<'py>(&self, py: Python<'py>, inputs: Vec<(String, Given)>) -> PyResult<Vec<Back<'py>>> {
        let done = self.with(py, |all| {
            let results = all.run(&tensors(&inputs)?)?;
            all.returns().zip(&results).map(|(v, x)| back(&v.ty, x)).collect::<Result<Vec<_>, _>>()
        })?;
        Ok(done.into_iter().map(|(format, shape, bytes)| (format, shape, PyByteArray::new(py, &bytes))).collect())
    }

    fn read<'py>(&self, py: Python<'py>, input: &str) -> PyResult<Back<'py>> {
        let (format, shape, bytes) = self.with(py, |all| {
            let x = all.read(input)?;
            back(&all.inputs()[input], &x)
        })?;
        Ok((format, shape, PyByteArray::new(py, &bytes)))
    }

    /// Ends the devices. What another thread waits for fails then.
    fn close(&self, py: Python) {
        self.stopper.stop();
        py.detach(|| drop(self.all.lock().unwrap_or_else(PoisonError::into_inner).take()));
    }
}

/// Is one device, with the arguments of `moonlet run`. Returns the exit code.
#[pyfunction]
pub fn device(py: Python, args: Vec<String>) -> u8 {
    py.detach(|| moonlet_device::interpret_args(args, &Cpu, &moonlet::ops::known()))
}
