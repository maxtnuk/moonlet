//! All devices of a system on this computer, one process each.

use super::start::{process, wait, Process, Started};
use crate::one::{piece, LISTENS, STOP_ON_EOF};
use crate::{Error, Folders, Parts, Planned, Start, SOURCE};
use moonlet::{DType, Op, Type, Value};
use moonlet_runtime::{assemble, npy, prepare, Backend, Codec, CodecError, Compute, Device, Exchange, Format, Reason, Tensor};
use moonlet_split::Fingerprint;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

impl Parts {
    /// Runs all devices on this computer, each as a process of its own that is **this program once more**, and returns the whole
    /// results, in the order of [`Parts::returns`]. Prints nothing. They also stand in the new folder `folders.results`, each as
    /// `<value>.npy`, next to the pieces of the devices.
    ///
    /// If the backend only [imitates](moonlet_runtime::Backend::imitates_memories) the memories of the topology, sizes and times are not
    /// real, and it is for the caller to say so.
    ///
    /// `dir` is the folder of the parts (see [`write_folder`](crate::write_folder)), and `backend` the one that the devices compute with.
    ///
    /// "This program" is [`std::env::current_exe`]: its `main` function must call [`interpret_with`](crate::interpret_with), or
    /// [`interpret`](crate::interpret), with the same backend if the first argument is `run`:
    ///
    /// ```no_run
    /// # fn backend() -> moonlet_runtime::Kernels { moonlet_runtime::Kernels::new("mine") }
    /// use moonlet_device::{interpret, read_folder, Folders, Parts};
    /// use std::process::ExitCode;
    ///
    /// fn main() -> ExitCode {
    ///     if std::env::args().nth(1).is_some_and(|a| a == "run") {
    ///         return interpret(&backend()); // one of the devices
    ///     }
    ///     let parts = Parts::read("parts", &read_folder("parts").unwrap()).unwrap();
    ///     let folders = Folders { inputs: "inputs".into(), results: "results".into(), record: None, limit: std::time::Duration::from_secs(30) };
    ///     let whole = parts.run_all("parts", &folders, &backend()).unwrap();
    ///     whole.iter().zip(&parts.returns).for_each(|(x, v)| println!("{}: {:?}", v.name, x.data()));
    ///     ExitCode::SUCCESS
    /// }
    /// ```
    ///
    /// **In a test** this program is the test itself, which has another `main` function. There, use [`Parts::run_all_with`] and
    /// `Start::Program(env!("CARGO_BIN_EXE_<name>").into())`. A device that calls this function again gets an error, so the processes do
    /// not multiply.
    pub fn run_all(&self, dir: &str, folders: &Folders, backend: &dyn Device) -> Result<Vec<Tensor>, Error> {
        self.run_all_with(dir, folders, backend, |_| Start::Myself(vec![]), |_| ())
    }

    /// Like [`Parts::run_all`], and `start` says what each device is. `started` gets the numbers of the processes when all have started,
    /// in the order of the devices.
    ///
    /// What `backend` cannot do, and inputs that are missing or wrong, are found before anything starts. An executable is asked only
    /// for what it contains, so for these `backend` answers for communication and element types alone. It also stores the results.
    ///
    /// If a device fails, the others get two seconds to stop by themselves. No process outlives this call, or this program if it is
    /// killed. If the run fails, the folders of the results and of the recording, which must be new, are removed.
    pub fn run_all_with(
        &self,
        dir: &str,
        folders: &Folders,
        backend: &dyn Device,
        start: impl Fn(&Planned) -> Start,
        started: impl FnOnce(&[u32]),
    ) -> Result<Vec<Tensor>, Error> {
        if std::env::var_os(STOP_ON_EOF).is_some() {
            return Err(Error::StartedAsDevice);
        }
        let parts = self.with_sizes(&self.sizes(&folders.inputs)?)?;
        let starts: Vec<_> = parts.devices.iter().map(start).collect();
        // mistakes that every device would find by itself are reported once, before anything starts
        let built = Built(backend);
        for (device, (d, start)) in parts.devices.iter().zip(&starts).enumerate() {
            let backend: &dyn Device = match start {
                Start::Myself(_) | Start::Through { .. } => backend,
                Start::Program(_) => continue,
                Start::Built(_) => &built,
            };
            prepare(&d.program, device, backend, &folders.inputs).map_err(|e| Error::Device { device, error: Box::new(e.into()) })?;
        }
        let processes = parts.devices.iter().zip(starts).map(|(d, start)| process(d, start)).collect::<Result<Vec<_>, _>>()?;
        let new: Vec<_> = [Some(&folders.results), folders.record.as_ref()].into_iter().flatten().collect();
        if let Some(p) = new.iter().find(|p| p.exists()) {
            return Err(Error::NotWritten { path: p.to_path_buf() });
        }
        // an executable finds the sizes itself, so it is told the fingerprint without them
        let done = run(dir, self.source, folders, &processes, started).and_then(|_| {
            let whole = |v: &Value| {
                let format = Format::new(&v.ty, backend.codec(&*v.ty.elem.dtype)?);
                let whole = parts.whole(v, &folders.results, &format)?;
                // the pieces of y are in y.device0.npy, …, and another value can have that name
                let file = whole_file(folders, v);
                if file.exists() {
                    return Err(Error::Exists { file });
                }
                npy::write(&file, &whole, &format)?;
                Ok(whole)
            };
            parts.returns.iter().map(whole).collect::<Result<_, Error>>()
        });
        done.inspect_err(|_| {
            // both were made by this run, and half of a result or recording is of no use
            new.iter().for_each(|p| drop(std::fs::remove_dir_all(p)));
        })
    }

    /// Puts the pieces of a returned value together.
    fn whole(&self, v: &Value, results: &Path, format: &Format) -> Result<Tensor, Error> {
        let returning = self.devices.iter().enumerate().filter(|(_, d)| d.program.returns.contains(&v.name)).map(|(device, _)| device);
        self.assembled(&v.ty, returning, |device, shape| Ok(npy::read(&piece(results, &v.name, device), shape, format)?))
    }

    /// Puts the pieces of these devices together, which all run the same program. `read` gives the piece of a device, which has this shape.
    pub(crate) fn assembled(&self, ty: &Type, devices: impl Iterator<Item = usize>, mut read: impl FnMut(usize, &[usize]) -> Result<Tensor, Error>) -> Result<Tensor, Error> {
        let mut first = None;
        let mut pieces = vec![];
        for device in devices {
            let p = &self.devices[device].program;
            first.get_or_insert(p);
            let shape = p.machine.local_shape(ty).map_err(moonlet_runtime::Error::from)?;
            let number = p.local(device).map_err(moonlet_runtime::Error::from)?;
            pieces.push((number, read(device, &shape)?));
        }
        let first = first.ok_or(Error::NothingReturned)?;
        assemble(&first.machine, ty, &pieces).map_err(|error| match &first.section {
            None => error.into(),
            Some(program) => Error::Within { program: program.clone(), error: error.into() },
        })
    }
}

/// The file of a whole result.
pub(crate) fn whole_file(folders: &Folders, v: &Value) -> PathBuf {
    folders.results.join(format!("{}.npy", v.name))
}

/// Stands for executables, which contain all that they compute.
struct Built<'a>(&'a dyn Device);

impl Backend for Built<'_> {
    fn name(&self) -> &str {
        "built"
    }

    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }

    fn run(&self, _: &Compute, _: &[&Tensor]) -> Result<Tensor, Reason> {
        Err("executables compute by themselves".into())
    }

    fn exchange(&self, op: &Op) -> Result<&dyn Exchange, Reason> {
        self.0.exchange(op)
    }

    fn codec(&self, dtype: &dyn DType) -> Result<&dyn Codec, CodecError> {
        self.0.codec(dtype)
    }

    fn imitates_memories(&self) -> bool {
        true
    }
}

/// `system` is the fingerprint that executables were built with.
fn run(dir: &str, system: Fingerprint, folders: &Folders, processes: &[Process], started: impl FnOnce(&[u32])) -> Result<(), Error> {
    let start = |device: usize, at: &str, out: Stdio| {
        let source = system.to_string();
        let (file, before, first, more) = match &processes[device] {
            Process::Interpreter { file, before, more } => (file, &before[..], ["run", dir], &more[..]),
            Process::Executable { file } => (file, &[][..], [SOURCE, &source], &[][..]),
        };
        let mut c = Command::new(file);
        c.args(before).args(first).args(["--device", &device.to_string(), "--join", at, "--timeout", &folders.limit.as_secs().to_string()]);
        c.arg("--inputs").arg(&folders.inputs).arg("--results").arg(&folders.results).args(more);
        if let Some(r) = &folders.record {
            c.arg("--record").arg(r);
        }
        // errors go straight to the standard error of this process; every device puts its number in front
        let child = c.env(STOP_ON_EOF, "1").stdin(Stdio::piped()).stdout(out).spawn();
        child.map(|c| (device, c)).map_err(|error| Error::Start { device, file: file.clone(), error })
    };
    // Device 0 takes a free port and says which one, so that no other program can take it in between
    let mut all = Started(vec![start(0, "127.0.0.1:0", Stdio::piped())?]);
    let mut out = BufReader::new(all.0[0].1.stdout.take().ok_or(Error::NoOutput)?);
    let mut line = String::new();
    out.read_line(&mut line).map_err(|error| Error::Output { error })?;
    if let Some(at) = line.trim_end().strip_prefix(LISTENS) {
        for device in 1..processes.len() {
            all.0.push(start(device, at, Stdio::null())?);
        }
        started(&all.0.iter().map(|(_, c)| c.id()).collect::<Vec<_>>());
    }
    let failed = wait(&mut all)?;
    if failed.is_empty() { Ok(()) } else { Err(Error::Failed { devices: failed }) }
}
