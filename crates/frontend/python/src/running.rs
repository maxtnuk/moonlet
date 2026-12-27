//! Devices that stay, for `moonlet.running`.

use crate::STACK;
use moonlet::{Type, codes, near};
use moonlet_cpu::Cpu;
use moonlet_device::{Carry, Error, Format, Parts, Start, StepsError, Stopper, Tensor};
use moonlet_runtime::CodecError;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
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
pub(crate) type Given = (char, Vec<usize>, PyBackedBytes);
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

/// What the model calls its inputs, and what the plan does, which has no dots in its names: `p.gate` and `p_gate`.
pub(crate) struct Names {
    plan: BTreeMap<String, String>,
    model: BTreeMap<String, String>,
}

impl Names {
    pub(crate) fn new(all: Vec<(String, String)>) -> Names {
        Names { model: all.iter().map(|(model, plan)| (plan.clone(), model.clone())).collect(), plan: all.into_iter().collect() }
    }

    /// A name that the model does not have can be one of the plan, and stays. Where they disagree, the model counts: next to `p.k`, its own
    /// input `p_k` is `p_k_2` in the plan.
    fn in_plan(&self, name: &str) -> String {
        other(&self.plan, name)
    }

    fn in_model(&self, name: &str) -> String {
        other(&self.model, name)
    }

    /// The same mistake, in the words of the model.
    fn of_model(&self, mut e: StepsError) -> StepsError {
        use StepsError::{Kept, Missing, NoFirst, NoInput, NotKept, Padding, Shape, Value};
        match &mut e {
            NoInput { inputs, .. } | Missing { inputs } => {
                inputs.iter_mut().for_each(|i| *i = self.in_model(i));
                inputs.sort();
            }
            NoFirst { input, .. } | Kept { input } | NotKept { input } | Shape { input, .. } | Padding { input, .. } | Value { input, .. } => *input = self.in_model(input),
            _ => {}
        }
        e
    }

    /// What the caller can do better is a `ValueError`. After a `RuntimeError`, the devices are gone.
    pub(crate) fn error(&self, e: Error, given: &BTreeMap<String, Given>) -> PyErr {
        if let Error::Steps(StepsError::Value { input, error }) = &e
            && let Some(text) = given.get(input).and_then(|x| rounded(&self.in_model(input), x.0, error))
        {
            return PyValueError::new_err(text);
        }
        let e = if let Error::Steps(e) = e { Error::Steps(self.of_model(e)) } else { e };
        if gone(&e) { error(e) } else { PyValueError::new_err(format!("{e}{}", self.help(&e))) }
    }

    fn help(&self, e: &Error) -> String {
        let Error::Steps(e) = e else { return String::new() };
        match e {
            StepsError::NoInput { name, inputs } => self.meant(name, inputs).map(|h| format!("\n  help: {h}")).unwrap_or_default(),
            _ => turned(e),
        }
    }

    /// Help for `up` in place of the weight `p.up`, or for a name that is nearly right.
    fn meant(&self, name: &str, inputs: &[String]) -> Option<String> {
        let own: Vec<&String> = inputs.iter().filter(|i| i.rsplit_once('.').is_some_and(|(_, last)| last == name)).collect();
        match own[..] {
            [] => near(name, inputs.iter().map(String::as_str)).map(|n| format!("did you mean `{n}`?")),
            [one] => Some(format!("`{name}` is called `{one}` here, since it is in a group of weights: write `{}=…`, or `{{\"{one}\": …}}` as the first argument", self.in_plan(one))),
            _ => Some(format!("write one of {}, since `{name}` is in several groups of weights", codes(own.iter().map(|i| format!("{}=…", self.in_plan(i)))))),
        }
    }

    pub(crate) fn given(&self, all: Vec<(String, Given)>) -> PyResult<BTreeMap<String, Given>> {
        let (mut found, mut called) = (BTreeMap::new(), BTreeMap::new());
        for (name, x) in all {
            let plan = self.in_plan(&name);
            if let Some(before) = called.insert(plan.clone(), name.clone()) {
                return Err(PyTypeError::new_err(format!("given twice: `{before}` and `{name}` are the same input")));
            }
            found.insert(plan, x);
        }
        Ok(found)
    }
}

/// `p_layers_k@1` is entry 1 of `p.layers.k`.
fn other(names: &BTreeMap<String, String>, name: &str) -> String {
    let (whole, entry) = name.split_at(name.find('@').unwrap_or(name.len()));
    names.get(whole).map_or_else(|| name.to_string(), |n| format!("{n}{entry}"))
}

/// Whether the devices have ended.
fn gone(e: &Error) -> bool {
    matches!(e, Error::Steps(StepsError::Failed { .. } | StepsError::Over { .. } | StepsError::Stopped) | Error::Tcp(_) | Error::Start { .. })
}

fn error(e: Error) -> PyErr {
    if gone(&e) { PyRuntimeError::new_err(e.to_string()) } else { PyValueError::new_err(e.to_string()) }
}

/// Says the type of the array, since `f32 cannot hold 0.1` sounds like a number that is too large. For one that is, this is `None`: rounded, it
/// would become infinite.
fn rounded(input: &str, format: char, e: &CodecError) -> Option<String> {
    let CodecError::Cell { cell, number, dtype } = e else { return None };
    let given = match format {
        'd' => "float64",
        'f' => "float32",
        'e' => "float16",
        'i' => "int32",
        _ => "int64",
    };
    let (numpy, largest) = match dtype.as_str() {
        "f32" => ("float32", f64::from(f32::MAX)),
        "f16" => ("float16", 65504.0),
        _ => return None,
    };
    let name = input.rsplit('.').next()?;
    number.parse::<f64>().is_ok_and(|n| n.abs() <= largest).then(|| {
        let float = if format == 'd' { ", and numbers are `float64` in Python and NumPy if nothing else is said" } else { "" };
        format!("`{input}` is `{given}`, and `{numpy}` in the plan. The cell {cell:?} is {number}, which would be rounded\n  help: give `np.asarray({name}, \"{numpy}\")`, which rounds it. Nothing is rounded here by itself{float}")
    })
}

/// Help for a matrix whose two sizes are exchanged. It begins with "if", because the numbers can as well be others, which only happen to have the shape that fits when it is turned.
fn turned(e: &StepsError) -> String {
    match e {
        StepsError::Shape { input, found, expected, axes } if found.len() == 2 && found[0] == expected[1] && found[1] == expected[0] => {
            let (a, b) = (&axes[0], &axes[1]);
            format!(
                "\n  help: if your `{input}` is `{{{b}, {a}}}`, give `{input}.T`\n  help: if its numbers are in the order of `{{{a}, {b}}}` already, give `{input}.reshape({}, {})`. The wrong one of the two gives other results, and no error",
                expected[0], expected[1]
            )
        }
        _ => String::new(),
    }
}

pub(crate) fn tensors(all: &BTreeMap<String, Given>) -> Result<BTreeMap<String, Tensor>, Error> {
    let tensor = |(name, (format, shape, bytes)): (&String, &Given)| {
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
    names: Names,
    /// As the model calls them.
    #[pyo3(get)]
    inputs: Vec<String>,
    #[pyo3(get)]
    returns: Vec<String>,
    #[pyo3(get)]
    processes: Vec<u32>,
}

impl Running {
    /// `given` is what the caller gave for this.
    fn with<T: Send>(&self, py: Python, given: &BTreeMap<String, Given>, f: impl FnOnce(&mut moonlet_device::Running<'static>) -> Result<T, Error> + Send) -> PyResult<T> {
        let work = || self.all.lock().unwrap_or_else(PoisonError::into_inner).as_mut().map(f);
        waiting(py, work, || self.stopper.stop())?.ok_or_else(|| PyRuntimeError::new_err("the devices have ended, because close was called"))?.map_err(|e| self.names.error(e, given))
    }
}

#[pymethods]
impl Running {
    /// Starts the devices of a system. `folder` does not exist yet, and is needed only until this returns. `program` is what starts Python,
    /// and `before` are its arguments up to those for `device`. `others` has another program for some kinds of devices. Without `carry`, the
    /// names say which results stay. `names` has the inputs that the model and the plan call differently, as pairs in this order.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python, system: &str, folder: &str, program: &str, before: Vec<String>, others: BTreeMap<String, PathBuf>, first: Vec<(String, Given)>, carry: Option<Vec<(String, String)>>, timeout: f64, names: Vec<(String, String)>) -> PyResult<Running> {
        let names = Names::new(names);
        let first = names.given(first)?;
        let timeout = Duration::try_from_secs_f64(timeout).map_err(|e| PyValueError::new_err(format!("timeout: {e}")))?;
        let files = moonlet_split::split(system).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let start = || {
            moonlet_device::write_folder(folder, &files)?;
            let parts = Parts::read(folder, &files)?;
            let carry = carry.map(|c| c.into_iter().map(|(result, input)| Carry { input: names.in_plan(&input), result }).collect()).unwrap_or_else(|| parts.carried());
            parts.has_kinds(others.keys().map(String::as_str))?;
            let how = |d: &moonlet_device::Planned| match others.get(d.kind.as_str()) {
                Some(file) => Start::Program(file.clone()),
                None => Start::Through { file: program.into(), before: before.clone() },
            };
            parts.start(folder, &Cpu, how, tensors(&first)?, carry, timeout)
        };
        let all = waiting(py, start, || ())?.map_err(|e| names.error(e, &first))?;
        Ok(Running {
            stopper: all.stopper().map_err(error)?,
            inputs: { let mut inputs: Vec<String> = all.inputs().keys().map(|i| names.in_model(i)).collect(); inputs.sort(); inputs },
            returns: all.returns().map(|v| v.name.to_string()).collect(),
            processes: all.processes().to_vec(),
            all: Mutex::new(Some(all)),
            names,
        })
    }

    fn run<'py>(&self, py: Python<'py>, inputs: Vec<(String, Given)>) -> PyResult<Vec<Back<'py>>> {
        let inputs = self.names.given(inputs)?;
        let done = self.with(py, &inputs, |all| {
            let results = all.run(&tensors(&inputs)?)?;
            all.returns().zip(&results).map(|(v, x)| back(&v.ty, x)).collect::<Result<Vec<_>, _>>()
        })?;
        Ok(done.into_iter().map(|(format, shape, bytes)| (format, shape, PyByteArray::new(py, &bytes))).collect())
    }

    fn read<'py>(&self, py: Python<'py>, input: &str) -> PyResult<Back<'py>> {
        let input = self.names.in_plan(input);
        let (format, shape, bytes) = self.with(py, &BTreeMap::new(), |all| {
            let x = all.read(&input)?;
            back(&all.inputs()[&input], &x)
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
