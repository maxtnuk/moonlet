//! All devices of a system, which stay and run their programs again and again.

use crate::all::{process, Process, Started, GRACE};
use crate::options::CALLER;
use crate::run::STOP_ON_EOF;
use crate::serve::{encoded, format, kept, say, shapes, DONE, JOIN, LISTENS, NONE, READ, READY, RUN, START};
use crate::{Error, Parts, Planned, Start};
use moonlet::{Sizes, Type, Value};
use moonlet_runtime::{loads, pieces, unsupported, whole_shape, Carry, CodecError, Device, Steps, Tensor};
use moonlet_tcp::{Caller, Closer, Message, Talk, TcpError};
use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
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
    /// The inputs that only the first run needs, until then.
    first: Option<BTreeMap<String, Tensor>>,
    kept: Vec<String>,
    // the connections are closed before the processes are ended
    talks: Vec<Talk>,
    started: Started,
    processes: Vec<u32>,
    over: Option<String>,
    stopped: Arc<AtomicBool>,
}

/// Stops the devices from another thread, also while [`Running::run`] waits for them. Made by [`Running::stopper`].
pub struct Stopper {
    closers: Vec<Closer>,
    stopped: Arc<AtomicBool>,
}

impl Stopper {
    /// What waits returns [`StepsError::Stopped`], and so does everything after that. What the devices have kept is lost.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.closers.iter().for_each(|c| c.close());
    }
}

/// What is wrong with a [`Running`], or with what it is given. Only after [`StepsError::Failed`] can it not go on.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StepsError {
    #[error("there is no input {name}. The inputs are {}", .inputs.join(", "))]
    NoInput { name: String, inputs: Vec<String> },
    #[error("there is no result {name}. The results are {}", .results.join(", "))]
    NoResult { name: String, results: Vec<String> },
    #[error("{result} is the next {input}, but the first run needs {input} too: give it at the start")]
    NoFirst { input: String, result: String },
    #[error("these inputs are missing: {}", .inputs.join(", "))]
    Missing { inputs: Vec<String> },
    #[error("{input} was given at the start, and stays on the devices")]
    Kept { input: String },
    #[error("{input} does not stay on the devices")]
    NotKept { input: String },
    #[error("{input} has the shape {found:?}, the program needs {expected:?}")]
    Shape { input: String, found: Vec<usize>, expected: Vec<usize> },
    #[error("{input}: {error}")]
    Value { input: String, error: CodecError },
    #[error("an executable of moonlet build runs its program only once")]
    Built,
    #[error("device {device}: {why}")]
    Failed { device: usize, why: String },
    #[error("the devices were stopped: {why}")]
    Over { why: String },
    #[error("the devices were stopped on request, and what they kept is lost")]
    Stopped,
}

impl Parts {
    /// The results that are the next value of an input, by their names: `kc.new` is the next `kc`.
    pub fn carried(&self) -> Vec<Carry> {
        let inputs = self.inputs();
        let pair = |v: &Value| {
            let result = v.name.to_string();
            let input = result.strip_suffix(".new").filter(|i| inputs.contains_key(*i))?.to_string();
            Some(Carry { input, result })
        };
        self.returns.iter().filter_map(pair).collect()
    }

    fn inputs(&self) -> BTreeMap<String, Type> {
        self.devices.iter().flat_map(|d| loads(&d.program)).map(|(_, name, ty)| (name, ty.clone())).collect()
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
        first: BTreeMap<String, Tensor>,
        carry: Vec<Carry>,
        limit: Duration,
    ) -> Result<Running<'a>, Error> {
        if std::env::var_os(STOP_ON_EOF).is_some() {
            return Err(Error::StartedAsDevice);
        }
        let inputs = self.inputs();
        for name in first.keys() {
            known(name, &inputs)?;
        }
        for c in &carry {
            known(&c.input, &inputs)?;
            if self.returns.iter().all(|v| v.name.to_string() != c.result) {
                return Err(StepsError::NoResult { name: c.result.clone(), results: self.returns.iter().map(|v| v.name.to_string()).collect() }.into());
            }
            if !first.contains_key(&c.input) {
                return Err(StepsError::NoFirst { input: c.input.clone(), result: c.result.clone() }.into());
            }
        }
        let stay: Vec<String> = first.keys().filter(|name| carry.iter().all(|c| c.input != **name)).cloned().collect();
        let starts: Vec<_> = self.devices.iter().map(start).collect();
        // whether a backend can do something does not depend on the size, but it has to have one
        let largest = self.with_sizes(&self.sizes_of(|name| Ok(inputs[name].axes.iter().map(|a| a.size.bound().or(a.size.cells()).unwrap_or(0)).collect()))?)?;
        for (device, (d, start)) in self.devices.iter().zip(&starts).enumerate() {
            let failed = |error: Error| Error::Device { device, error: Box::new(error) };
            Steps::check(&d.program, &carry, &stay).map_err(|e| failed(e.into()))?;
            match start {
                Start::Built(_) => return Err(failed(StepsError::Built.into())),
                Start::Program(_) => {}
                Start::Myself(_) | Start::Through { .. } => {
                    let lines = unsupported(&largest.devices[device].program, device, backend);
                    if !lines.is_empty() {
                        return Err(failed(moonlet_runtime::Error::Unsupported { backend: backend.name().to_string(), lines }.into()));
                    }
                }
            }
        }
        // none of these has an axis with an upper bound, which was checked for every device
        first.iter().try_for_each(|(name, x)| fits(name, &inputs[name], x, backend))?;
        let processes = self.devices.iter().zip(starts).map(|(d, start)| process(d, start)).collect::<Result<Vec<_>, _>>()?;
        let (talks, started) = meet(dir, &processes, limit, &kept(&carry, &stay))?;
        let processes = started.0.iter().map(|(_, c)| c.id()).collect();
        let kept = first.keys().cloned().collect();
        Ok(Running { parts: self, backend, carry, inputs, first: Some(first), kept, talks, started, processes, over: None, stopped: Arc::default() })
    }
}

fn known(name: &str, inputs: &BTreeMap<String, Type>) -> Result<(), StepsError> {
    if inputs.contains_key(name) { Ok(()) } else { Err(StepsError::NoInput { name: name.to_string(), inputs: inputs.keys().cloned().collect() }) }
}

/// Whether a value has the shape of its type, and only numbers that its element type has.
fn fits(name: &str, ty: &Type, x: &Tensor, backend: &(dyn Device + Sync)) -> Result<(), Error> {
    let expected = whole_shape(ty).map_err(moonlet_runtime::Error::from)?;
    if x.shape() != expected {
        return Err(StepsError::Shape { input: name.to_string(), found: x.shape().to_vec(), expected }.into());
    }
    Ok(format(ty, backend)?.check(x).map_err(|error| StepsError::Value { input: name.to_string(), error })?)
}

/// Starts the processes, and waits until all have met.
fn meet(dir: &str, processes: &[Process], limit: Duration, kept: &str) -> Result<(Vec<Talk>, Started), Error> {
    let caller = Caller::bind()?;
    let (at, key) = (caller.address()?.to_string(), caller.key());
    let mut started = Started(vec![]);
    for (device, p) in processes.iter().enumerate() {
        let Process::Interpreter { file, before, more } = p else { return Err(StepsError::Built.into()) };
        let mut c = Command::new(file);
        c.args(before).args(["run", dir, "--device", &device.to_string(), CALLER, &at, "--timeout", &limit.as_secs().max(1).to_string()]).args(more);
        let failed = |error| Error::Start { device, file: file.clone(), error };
        let mut child = c.env(STOP_ON_EOF, "1").stdin(Stdio::piped()).stdout(Stdio::null()).spawn().map_err(failed)?;
        // the pipe stays open: a device ends when it closes. If the device is gone already, that is found below
        let _ = child.stdin.as_mut().ok_or(Error::NoOutput)?.write_all(format!("{key}\n").as_bytes());
        started.0.push((device, child));
    }
    let mut talks = caller.wait(processes.len(), limit, || {
        started.0.iter_mut().try_for_each(|(device, c)| match c.try_wait() {
            Ok(None) => Ok(()),
            _ => Err(Error::from(StepsError::Failed { device: *device, why: ended(c) })),
        })
    })?;
    let mut all = |what: &str, text: &str, from: usize| talks[from..].iter_mut().try_for_each(|t| t.tell(&say(what, text.to_string())));
    // a device that does not take this has failed, and its answer says why
    let _ = all(START, kept, 0);
    let at = heard(&mut talks, &mut started, 0, LISTENS)?;
    let mut all = |what: &str, text: &str, from: usize| talks[from..].iter_mut().try_for_each(|t| t.tell(&say(what, text.to_string())));
    let _ = all(JOIN, &at, 1);
    for device in 0..processes.len() {
        heard(&mut talks, &mut started, device, READY)?;
    }
    Ok((talks, started))
}

/// The text of the next message of a device, which must be this one.
fn heard(talks: &mut [Talk], started: &mut Started, device: usize, what: &str) -> Result<String, Error> {
    match talks[device].hear(None) {
        Ok(Message::Say { what: found, text }) if found == what => Ok(text),
        other => Err(why(talks, started, device, other, &AtomicBool::new(false)).into()),
    }
}

/// Why the run fails, if a device gives this instead of its answer. A device often fails only because another one has, so this asks the
/// others too, and gives them a moment to say it.
fn why(talks: &mut [Talk], started: &mut Started, device: usize, said: Result<Message, TcpError>, stopped: &AtomicBool) -> StepsError {
    if stopped.load(Ordering::SeqCst) {
        return StepsError::Stopped;
    }
    let deadline = Instant::now() + GRACE;
    let mut said = Some(said);
    let mut found: Vec<(u8, usize, String)> = vec![];
    let order = std::iter::once(device).chain((0..talks.len()).filter(|d| *d != device)).collect::<Vec<_>>();
    for d in order {
        let mut next = said.take();
        loop {
            match next.take().unwrap_or_else(|| talks[d].hear(Some(deadline))) {
                Ok(Message::Failed { own, why }) => found.push((if own { 1 } else { 2 }, d, why)),
                // what it has answered before
                Ok(_) if d != device => continue,
                Ok(_) => found.push((3, d, "it sent something else than its answer".to_string())),
                Err(TcpError::Late { .. }) => {}
                Err(TcpError::Closed { .. }) => found.push((0, d, started.0.iter_mut().find(|(k, _)| *k == d).map_or(String::new(), |(_, c)| ended(c)))),
                Err(e) => found.push((3, d, e.to_string())),
            }
            break;
        }
    }
    let (_, device, why) = found.into_iter().min().unwrap_or((3, device, "it does not answer".to_string()));
    StepsError::Failed { device, why }
}

/// How a process ended that has closed its connection.
fn ended(c: &mut Child) -> String {
    let deadline = Instant::now() + GRACE;
    while Instant::now() < deadline {
        match c.try_wait() {
            Ok(Some(status)) => return format!("its process has ended ({status})"),
            Ok(None) => std::thread::sleep(Duration::from_millis(2)),
            Err(e) => return e.to_string(),
        }
    }
    "it closed its connection".to_string()
}

impl Running<'_> {
    /// The values that a run returns, in this order: all results but those that stay on the devices.
    pub fn returns(&self) -> impl Iterator<Item = &Value> {
        self.parts.returns.iter().filter(|v| self.carry.iter().all(|c| v.name.to_string() != c.result))
    }

    /// The type of every input, by name, also of those that stay on the devices.
    pub fn inputs(&self) -> &BTreeMap<String, Type> {
        &self.inputs
    }

    pub fn stopper(&self) -> Result<Stopper, Error> {
        Ok(Stopper { closers: self.talks.iter().map(|t| t.closer()).collect::<Result<_, _>>()?, stopped: self.stopped.clone() })
    }

    /// The numbers of the processes, in the order of the devices.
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
        for (name, x) in inputs {
            fits(name, &sizes.ty(&self.inputs[name])?, x, self.backend)?;
        }
        let bounded = inputs.iter().filter(|(name, _)| self.inputs[*name].axes.iter().any(|a| a.size.bound().is_some()));
        let run = say(RUN, shapes(bounded.map(|(name, x)| (name, x.shape()))));
        // the first run also gets what stays
        let none = BTreeMap::new();
        let first = self.first.as_ref().unwrap_or(&none);
        let mut messages = vec![];
        for (device, d) in self.parts.devices.iter().enumerate() {
            let mut all = vec![];
            for n in pieces(&d.program, device, &sizes)? {
                if let Some(x) = inputs.get(&n.input).or_else(|| first.get(&n.input)) {
                    all.push(encoded(&n.input, &n.ty, &x.part(&n.block), self.backend)?);
                }
            }
            messages.push(all);
        }
        for (talk, all) in self.talks.iter_mut().zip(&messages) {
            // a device that does not take this has failed, and its answer says why
            let _ = std::iter::once(&run).chain(all).try_for_each(|m| talk.tell(m));
        }
        drop(messages);
        self.first = None;
        let results = self.results(&sizes);
        self.noted(results)
    }

    fn results(&mut self, sizes: &Sizes) -> Result<Vec<Tensor>, Error> {
        let returns = self.returns().map(|v| Ok(Value { name: v.name.clone(), ty: sizes.ty(&v.ty)? })).collect::<Result<Vec<_>, Error>>()?;
        let mut found: Vec<Vec<(usize, Vec<u8>)>> = returns.iter().map(|_| vec![]).collect();
        for device in 0..self.talks.len() {
            for (k, v) in returns.iter().enumerate() {
                if !self.parts.devices[device].program.returns.contains(&v.name) {
                    continue;
                }
                found[k].push((device, self.value(device, &v.name.to_string())?.ok_or(Error::NothingReturned)?));
            }
            match self.talks[device].hear(None) {
                Ok(Message::Say { what, .. }) if what == DONE => {}
                other => return Err(why(&mut self.talks, &mut self.started, device, other, &self.stopped).into()),
            }
        }
        returns.iter().zip(found).map(|(v, found)| self.whole(&v.ty, found)).collect()
    }

    /// The bytes of the value that a device sends next. `None` if it does not have it.
    fn value(&mut self, device: usize, name: &str) -> Result<Option<Vec<u8>>, Error> {
        match self.talks[device].hear(None) {
            Ok(Message::Value { name: found, bytes }) if found == name => Ok(Some(bytes)),
            Ok(Message::Say { what, .. }) if what == NONE => Ok(None),
            other => Err(why(&mut self.talks, &mut self.started, device, other, &self.stopped).into()),
        }
    }

    /// Puts what some devices have together.
    fn whole(&self, ty: &Type, found: Vec<(usize, Vec<u8>)>) -> Result<Tensor, Error> {
        let format = format(ty, self.backend)?;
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
        let mut found = vec![];
        for device in 0..self.talks.len() {
            found.extend(self.value(device, input)?.map(|bytes| (device, bytes)));
        }
        self.whole(&self.inputs[input], found)
    }

    fn alive(&self) -> Result<(), StepsError> {
        if self.stopped.load(Ordering::SeqCst) {
            return Err(StepsError::Stopped);
        }
        self.over.as_ref().map_or(Ok(()), |why| Err(StepsError::Over { why: why.clone() }))
    }

    /// After a failure all devices are stopped.
    fn noted<T>(&mut self, done: Result<T, Error>) -> Result<T, Error> {
        done.inspect_err(|e| {
            self.over = Some(e.to_string());
            self.talks.clear();
            self.started = Started(vec![]);
        })
    }
}
