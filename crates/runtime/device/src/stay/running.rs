//! All devices of a system, which stay and run their programs again and again.

use super::serve::encoded;
use super::words::{kept, say, shapes, DONE, READ, RUN};
use crate::launch::Started;
use crate::one::STOP_ON_EOF;
use crate::{Error, Parts, Planned, Start};
use moonlet::{at_entry, code, codes, Sizes, Type, Value};
use moonlet_runtime::{block, whole_shape, Carry, CodecError, Device, Format, Needed, Steps, Tensor, Unsupported};
use moonlet_tcp::{Message, Talk, TcpError};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;

/// Devices that wait for inputs. Made by [`Parts::start`]. No process outlives this value, or this program if it is killed.
///
/// If a device fails, all are stopped, and what they have kept is lost.
pub struct Running<'a> {
    parts: Parts,
    backend: &'a (dyn Device + Sync),
    carry: Vec<Carry>,
    /// The types of all inputs, by name.
    inputs: BTreeMap<String, Type>,
    /// The types with padding of the inputs that have it in the program, by name.
    padded: BTreeMap<String, Type>,
    /// The inputs that only the first run needs, until then.
    first: Option<BTreeMap<String, Tensor>>,
    kept: Vec<String>,
    // the connections are closed before the processes are ended
    pub(super) talks: Vec<Talk>,
    pub(super) started: Started,
    pub(super) processes: Vec<u32>,
    pub(super) stopped: Arc<AtomicBool>,
    over: Option<String>,
}

/// What is wrong with a [`Running`], or with what it is given. Only after [`StepsError::Failed`] can it not go on.
fn sizes(input: &str, found: &[usize], expected: &[usize], axes: &[String]) -> String {
    let needed: Vec<(String, usize)> = axes.iter().cloned().zip(expected.iter().copied()).collect();
    let (message, rows) = moonlet::shapes::sizes(&code(input), found, &needed);
    format!("{message}\n{}", moonlet::shapes::draw(&rows)).trim_end().to_string()
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StepsError {
    #[error("there is no input `{name}`. The inputs are {}", codes(.inputs))]
    NoInput { name: String, inputs: Vec<String> },
    #[error("there is no result `{name}`. The results are {}", codes(.results))]
    NoResult { name: String, results: Vec<String> },
    #[error("`{result}` is the next `{input}`, but the first run needs `{input}` too: give it at the start")]
    NoFirst { input: String, result: String },
    #[error("these inputs are missing: {}", codes(.inputs))]
    Missing { inputs: Vec<String> },
    #[error("`{input}` was given at the start, and stays on the devices")]
    Kept { input: String },
    #[error("`{input}` does not stay on the devices")]
    NotKept { input: String },
    #[error("{}", sizes(input, found, expected, axes))]
    Shape { input: String, found: Vec<usize>, expected: Vec<usize>, axes: Vec<String> },
    #[error("the cells that padding adds to `{input}` must be 0: `{ty}`")]
    Padding { input: String, ty: Box<Type> },
    #[error("`{input}`: {error}")]
    Value { input: String, error: CodecError },
    #[error("an executable of `moonlet build` runs its program only once")]
    Built,
    #[error("device {device}: {why}")]
    Failed { device: usize, why: String },
    #[error("the devices were stopped: {why}")]
    Over { why: String },
    #[error("the devices were stopped on request, and what they kept is lost")]
    Stopped,
}

impl Parts {
    /// The results that are the next value of an input, by their names: `kc.new` is the next `kc`. Not one whose entries are read by themselves, because
    /// no result can take its place.
    pub fn carried(&self) -> Vec<Carry> {
        let mut inputs = self.inputs();
        self.entries().iter().for_each(|name| drop(inputs.remove(name)));
        let pair = |v: &Value| {
            let result = v.name.to_string();
            let input = result.strip_suffix(".new").filter(|i| inputs.contains_key(*i))?.to_string();
            Some(Carry { input, result })
        };
        self.returns.iter().filter_map(pair).collect()
    }

    fn inputs(&self) -> BTreeMap<String, Type> {
        self.devices.iter().flat_map(|d| d.program.loads()).map(|r| (r.input, r.ty.without_padding())).collect()
    }

    /// The inputs of which some line reads single entries.
    fn entries(&self) -> BTreeSet<String> {
        self.devices.iter().flat_map(|d| d.program.loads()).filter(|r| !r.entry.is_empty()).map(|r| r.input).collect()
    }

    /// [`DeviceProgram::padded_inputs`](moonlet_split::DeviceProgram::padded_inputs) of all devices.
    pub fn padded(&self) -> BTreeMap<String, Type> {
        self.devices.iter().flat_map(|d| d.program.padded_inputs()).collect()
    }

    /// Starts all devices on this computer, as [`Parts::run_all_with`] does, and returns when they have met. They wait for [`Running::run`].
    ///
    /// The inputs in `first` stay on the devices: they are given once, and every run has them. The results that `carry` names stay there too,
    /// and are inputs of the next run ([`Parts::carried`] finds them by their names). So `first` has to have the first values of these inputs.
    /// What is wrong with all this is found before anything starts.
    ///
    /// `dir` is the folder of the parts, and `limit` is how long the devices may take to meet.
    pub fn start<'a>(
        self,
        dir: &str,
        backend: &'a (dyn Device + Sync),
        start: impl Fn(&Planned) -> Start,
        mut first: BTreeMap<String, Tensor>,
        carry: Vec<Carry>,
        limit: Duration,
    ) -> Result<Running<'a>, Error> {
        if std::env::var_os(STOP_ON_EOF).is_some() {
            return Err(Error::StartedAsDevice);
        }
        let (inputs, padded) = (self.inputs(), self.padded());
        self.can_carry(&carry, &first, &inputs)?;
        let stay: Vec<String> = first.keys().filter(|name| carry.iter().all(|c| c.input != **name)).cloned().collect();
        let starts: Vec<_> = self.devices.iter().map(start).collect();
        self.can_stay(&starts, backend, &inputs, (&carry, &stay))?;
        // none of these has an axis with an upper bound, which was checked for every device
        first.iter_mut().try_for_each(|(name, x)| fits(name, (&inputs[name], padded.get(name)), x, backend))?;
        let processes = self.devices.iter().zip(starts).map(|(d, start)| d.process(start, dir, self.source)).collect::<Result<Vec<_>, _>>()?;
        let (start, kept) = (kept(&carry, &stay), first.keys().cloned().collect());
        let (talks, started, stopped) = (vec![], Started(vec![]), Arc::default());
        let mut all = Running { parts: self, backend, carry, inputs, padded, first: Some(first), kept, talks, started, processes: vec![], stopped, over: None };
        all.meet(&processes, limit, &start)?;
        Ok(all)
    }

    /// Whether the values that stay are inputs and results of the program, and those that change have a first value.
    fn can_carry(&self, carry: &[Carry], first: &BTreeMap<String, Tensor>, inputs: &BTreeMap<String, Type>) -> Result<(), StepsError> {
        for name in first.keys() {
            known(name, inputs)?;
        }
        for c in carry {
            known(&c.input, inputs)?;
            if self.returns.iter().all(|v| v.name.to_string() != c.result) {
                return Err(StepsError::NoResult { name: c.result.clone(), results: self.returns.iter().map(|v| v.name.to_string()).collect() });
            }
            if !first.contains_key(&c.input) {
                return Err(StepsError::NoFirst { input: c.input.clone(), result: c.result.clone() });
            }
        }
        Ok(())
    }

    /// Whether every device can run its program again and again, with these inputs that change and that `stay`.
    fn can_stay(&self, starts: &[Start], backend: &(dyn Device + Sync), inputs: &BTreeMap<String, Type>, (carry, stay): (&[Carry], &[String])) -> Result<(), Error> {
        // whether a backend can do something does not depend on the size, but it has to have one
        let largest = self.with_sizes(&self.sizes_of(|name| Ok(inputs[name].axes.iter().map(|a| a.size.bound().or(a.size.cells()).unwrap_or(0)).collect()))?)?;
        for (device, (d, start)) in self.devices.iter().zip(starts).enumerate() {
            let failed = |error: Error| Error::Device { device, error: Box::new(error) };
            Steps::check(&d.program, carry, stay).map_err(|e| failed(e.into()))?;
            match start {
                Start::Built(_) => return Err(failed(StepsError::Built.into())),
                Start::Program(_) => {}
                Start::Myself(_) | Start::Through { .. } => {
                    let lines = Unsupported::of(&largest.devices[device].program, device, backend);
                    if !lines.is_empty() {
                        return Err(failed(moonlet_runtime::Error::Unsupported { backend: backend.name().to_string(), lines }.into()));
                    }
                }
            }
        }
        Ok(())
    }
}

fn known(name: &str, inputs: &BTreeMap<String, Type>) -> Result<(), StepsError> {
    if inputs.contains_key(name) { Ok(()) } else { Err(StepsError::NoInput { name: name.to_string(), inputs: inputs.keys().cloned().collect() }) }
}

/// Whether a value has the shape of its type, and only numbers that its element type has. It can also have the shape of the type `padded`, with 0 in
/// the added cells, as a result can. Then these are taken away.
fn fits(name: &str, (ty, padded): (&Type, Option<&Type>), x: &mut Tensor, backend: &(dyn Device + Sync)) -> Result<(), Error> {
    let expected = whole_shape(ty).map_err(moonlet_runtime::Error::from)?;
    if let Some(p) = padded.filter(|p| whole_shape(p).is_ok_and(|p| p == x.shape())) {
        *x = x.without_padding(&expected).ok_or_else(|| StepsError::Padding { input: name.to_string(), ty: Box::new(p.clone()) })?;
    }
    if x.shape() != expected {
        let axes = ty.axes.iter().map(|a| a.name.to_string()).collect();
        return Err(StepsError::Shape { input: name.to_string(), found: x.shape().to_vec(), expected, axes }.into());
    }
    Ok(Format::on(backend, ty)?.check(x).map_err(|error| StepsError::Value { input: name.to_string(), error })?)
}

impl Running<'_> {
    /// What [`Running::run`] returns, in this order: all results but those that stay on the devices.
    pub fn returns(&self) -> impl Iterator<Item = &Value> {
        self.parts.returns.iter().filter(|v| self.carry.iter().all(|c| v.name.to_string() != c.result))
    }

    /// The types of the inputs by name, also of those that stay on the devices.
    pub fn inputs(&self) -> &BTreeMap<String, Type> {
        &self.inputs
    }

    /// The process ids, in the order of the devices.
    pub fn processes(&self) -> &[u32] {
        &self.processes
    }

    /// Runs the program once. `inputs` are all those that do not stay on the devices. Returns the whole results, in the order of
    /// [`Running::returns`].
    ///
    /// If an input is wrong, nothing has run, and the next call can be right.
    pub fn run(&mut self, inputs: &BTreeMap<String, Tensor>) -> Result<Vec<Tensor>, Error> {
        self.alive()?;
        for name in inputs.keys() {
            known(name, &self.inputs)?;
            if self.kept.contains(name) {
                return Err(StepsError::Kept { input: name.clone() }.into());
            }
        }
        let missing: Vec<String> = self.inputs.keys().filter(|n| !inputs.contains_key(*n) && !self.kept.contains(*n)).cloned().collect();
        if !missing.is_empty() {
            return Err(StepsError::Missing { inputs: missing }.into());
        }
        let sizes = self.parts.sizes_of(|name| Ok(inputs.get(name).map(|x| x.shape().to_vec()).ok_or_else(|| StepsError::Missing { inputs: vec![name.to_string()] })?))?;
        let mut inputs = inputs.clone();
        for (name, x) in &mut inputs {
            fits(name, (&sizes.ty(&self.inputs[name])?, self.padded.get(name)), x, self.backend)?;
        }
        let bounded = inputs.iter().filter(|(name, _)| self.inputs[*name].axes.iter().any(|a| a.size.bound().is_some()));
        let run = say(RUN, shapes(bounded.map(|(name, x)| (name, x.shape()))));
        let messages = self.messages(&inputs, &sizes)?;
        for (talk, all) in self.talks.iter_mut().zip(&messages) {
            // a device that does not take this has failed, and its answer says why
            let _ = std::iter::once(&run).chain(all).try_for_each(|m| talk.tell(m));
        }
        drop(messages);
        self.first = None;
        let results = self.results(&sizes);
        self.noted(results)
    }

    /// The inputs for each device, as the pieces that it needs. The first run also gets what stays.
    fn messages(&self, inputs: &BTreeMap<String, Tensor>, sizes: &Sizes) -> Result<Vec<Vec<Message>>, Error> {
        let first = |name: &String| self.first.as_ref().and_then(|all| all.get(name));
        let mut messages = vec![];
        for (device, d) in self.parts.devices.iter().enumerate() {
            let mut all = vec![];
            for n in Needed::of(&d.program, device, sizes)? {
                if let Some(x) = inputs.get(&n.input).or_else(|| first(&n.input)) {
                    all.push(encoded(&n.input, &n.ty, &x.part(&n.block), self.backend)?);
                }
            }
            messages.push(all);
        }
        Ok(messages)
    }

    fn results(&mut self, sizes: &Sizes) -> Result<Vec<Tensor>, Error> {
        let returns = self.returns().map(|v| Ok(Value { name: v.name.clone(), ty: sizes.ty(&v.ty)? })).collect::<Result<Vec<_>, Error>>()?;
        let mut found: Vec<Vec<(usize, Vec<u8>)>> = returns.iter().map(|_| vec![]).collect();
        for device in 0..self.parts.devices.len() {
            for (k, v) in returns.iter().enumerate() {
                if !self.parts.devices[device].program.returns.contains(&v.name) {
                    continue;
                }
                found[k].push((device, self.value(device, &v.name.to_string())?.ok_or(Error::NothingReturned)?));
            }
            self.heard(device, DONE)?;
        }
        returns.iter().zip(found).map(|(v, found)| self.whole(&v.ty, found)).collect()
    }

    fn whole(&self, ty: &Type, found: Vec<(usize, Vec<u8>)>) -> Result<Tensor, Error> {
        let format = Format::on(self.backend, ty)?;
        let mut bytes = found.iter();
        self.parts.assembled(ty, found.iter().map(|(device, _)| *device), |_, shape| Ok(format.decode(&bytes.next().ok_or(Error::NothingReturned)?.1, shape)?))
    }

    /// The whole value of an input that stays on the devices, as the next run will read it: after a run, that is what `kc.new` was.
    pub fn read(&mut self, input: &str) -> Result<Tensor, Error> {
        self.alive()?;
        known(input, &self.inputs)?;
        if !self.kept.iter().any(|k| k == input) {
            return Err(StepsError::NotKept { input: input.to_string() }.into());
        }
        if let Some(x) = self.first.as_ref().and_then(|f| f.get(input)) {
            return Ok(x.clone());
        }
        let found = self.asked(input);
        self.noted(found)
    }

    fn asked(&mut self, input: &str) -> Result<Tensor, Error> {
        for t in &mut self.talks {
            let _ = t.tell(&say(READ, input.to_string()));
        }
        if self.parts.entries().contains(input) {
            return self.asked_entries(input);
        }
        let mut found = vec![];
        for device in 0..self.parts.devices.len() {
            found.extend(self.value(device, input)?.map(|bytes| (device, bytes)));
        }
        // a result that took the place of the input can have padding
        let place = self.carry.iter().filter(|c| c.input == input).flat_map(|c| self.parts.devices.iter().map(move |d| c.place(&d.program)));
        let place = place.filter_map(|ty| ty.ok().flatten()).next().cloned();
        // the `load` can have padding too
        let loaded = || self.parts.devices.iter().flat_map(|d| d.program.loads()).find(|r| r.input == input).map(|r| r.ty);
        let x = self.whole(&place.or_else(loaded).ok_or(Error::NothingReturned)?, found)?;
        Ok(x.part(&whole_shape(&self.inputs[input]).map_err(moonlet_runtime::Error::from)?.into_iter().map(|n| 0..n).collect::<Vec<_>>()).into_owned())
    }

    /// Every device gives the entries that it has, one after the other.
    fn asked_entries(&mut self, input: &str) -> Result<Tensor, Error> {
        let mut x = Tensor::full(whole_shape(&self.inputs[input]).map_err(moonlet_runtime::Error::from)?, 0.0);
        for device in 0..self.parts.devices.len() {
            let mut reads = self.parts.devices[device].program.loads();
            reads.retain(|r| r.input == input);
            if reads.is_empty() && self.value(device, input)?.is_some() {
                return Err(TcpError::Unexpected { device, what: "an input that it does not read" }.into());
            }
            for r in reads {
                let bytes = self.value(device, input)?.ok_or(Error::NothingReturned)?;
                let program = &self.parts.devices[device].program;
                let own = block(&program.machine, &r.ty, program.local(device).map_err(moonlet_runtime::Error::from)?).map_err(moonlet_runtime::Error::from)?;
                let cells = at_entry(own, &r.entry);
                let piece = Format::on(self.backend, &r.ty)?.decode(&bytes, &cells.iter().map(|c| c.len()).collect::<Vec<_>>())?;
                let there: Vec<_> = cells.iter().zip(x.shape()).map(|(c, n)| c.start.min(*n)..c.end.min(*n)).collect();
                let actual: Vec<_> = there.iter().map(|c| 0..c.len()).collect();
                x.put(&there.iter().map(|c| c.start).collect::<Vec<_>>(), &piece.part(&actual));
            }
        }
        Ok(x)
    }

    fn alive(&self) -> Result<(), StepsError> {
        if self.are_stopped() {
            return Err(StepsError::Stopped);
        }
        self.over.as_ref().map_or(Ok(()), |why| Err(StepsError::Over { why: why.clone() }))
    }

    /// Gives back `done`. If that is a failure, all devices are stopped.
    fn noted<T>(&mut self, done: Result<T, Error>) -> Result<T, Error> {
        done.inspect_err(|e| {
            self.over = Some(e.to_string());
            self.end();
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet_runtime::Kernels;
    use test_case::test_case;

    /// An input `{t:3} bf16`, which the program pads to 4 cells.
    #[test_case(&[1.0, 2.0, 3.0] => "[1.0, 2.0, 3.0]"; "as the type says")]
    #[test_case(&[1.0, f64::NAN, 3.0, -0.0] => "[1.0, NaN, 3.0]"; "with the padding, which goes away")]
    #[test_case(&[1.0, 2.0, 3.0, 4.0] => "Padding"; "a number in the padding")]
    #[test_case(&[1.0, 2.0] => "Shape"; "too short")]
    #[test_case(&[1.0, 2.0, 257.0] => "Value"; "a number that bf16 does not have")]
    fn a_value_for_an_input(cells: &[f64]) -> String {
        let [ty, padded]: [Type; 2] = ["{t:3} bf16", "{t:3▹4} bf16"].map(|t| t.parse().unwrap());
        let mut x = Tensor::new(vec![cells.len()], cells.to_vec());
        match fits("x", (&ty, Some(&padded)), &mut x, &Kernels::new("none")) {
            Ok(()) => format!("{:?}", x.data()),
            Err(Error::Steps(e)) => format!("{e:?}").split(' ').next().unwrap().to_string(),
            Err(e) => panic!("{e}"),
        }
    }
}
