//! A device that interprets its program, with any backend.

use crate::options::named;
use crate::{options, run, Error, Folders, OptionsError, Others, Part, DEVICE};
use moonlet::ops::{self, Instructions};
use moonlet::{Name, Section, SystemFile, Value};
use moonlet_runtime::{prepare, Device, Format, Ready, Reason, Tensor, Transport};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, PLAN, PROGRAM, SYSTEM};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: a device program for `moonlet run --device-program <kind>=<this file>`, which can also be started by itself:
  run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
  run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>";

/// The name that `moonlet split` once gave to the copy of the system.
const OLD_SYSTEM: &str = "system.ir";

/// The files that `moonlet split` writes, from a folder.
pub fn read_folder(dir: &str) -> Result<Files, Error> {
    let mut files = Files::new();
    let of_dir = |error| Error::Io { path: dir.into(), error };
    for e in std::fs::read_dir(dir).map_err(of_dir)? {
        let e = e.map_err(of_dir)?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name == SYSTEM || name == PLAN || name.ends_with(PROGRAM) {
            files.insert(name, std::fs::read_to_string(e.path()).map_err(|error| Error::Io { path: e.path(), error })?);
        }
    }
    let old = Path::new(dir).join(OLD_SYSTEM);
    if !files.contains_key(SYSTEM) && old.exists() {
        return Err(Error::OldFolder { dir: dir.to_string(), found: OLD_SYSTEM, old });
    }
    Ok(files)
}

/// All devices of a system, from the files of `moonlet split`.
pub struct Parts {
    pub source: Fingerprint,
    /// In the order of their numbers.
    pub devices: Vec<Planned>,
    /// The value that the system returns.
    pub returns: Value,
}

/// What `run.plan` says about a device.
pub struct Planned {
    pub kind: Name,
    /// The name of the program in the plan.
    pub name: Name,
    pub program: DeviceProgram,
}

impl Parts {
    /// Checks all files, as `moonlet join` does. So devices with the same fingerprint have programs that fit together.
    /// `dir` is the name to use in errors.
    pub fn read(dir: &str, files: &Files) -> Result<Parts, Error> {
        Parts::read_with(dir, files, &ops::known())
    }

    /// Like [`Parts::read`], with another table of instructions than the default one.
    pub fn read_with(dir: &str, files: &Files, known: &Instructions) -> Result<Parts, Error> {
        let system = moonlet_split::join_with(files, known).map_err(|error| Error::Files { dir: dir.to_string(), error: error.into() })?;
        let source = Fingerprint::of(&system);
        let system = SystemFile::parse_with(dir, &system, known)?;
        // one program returns a value (RT3)
        let made = |s: &Section| s.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| Some(&v.name) == s.returns.as_ref()).cloned();
        let returns = system.sections.iter().find_map(made).ok_or(Error::NothingReturned)?;
        let plan = RunPlan::parse(PLAN, &files[PLAN])?;
        let device = |d: moonlet_split::PlanLine| {
            let file = format!("{}{PROGRAM}", d.program);
            let program = DeviceProgram::parse_with(&file, &files[&file], known)?;
            Ok(Planned { kind: d.kind.unwrap_or_else(|| system.topology.device.clone()), name: d.program, program })
        };
        let devices = plan.devices.into_iter().map(device).collect::<Result<_, Error>>()?;
        Ok(Parts { source, devices, returns })
    }

    /// Is one device: runs its program with this backend and writes its piece of the result.
    pub fn run(&self, device: usize, from: &Others, folders: &Folders, backend: &dyn Device) -> Result<(), Error> {
        self.run_with(device, from, folders, backend, |ready, net| Ok(ready.run(net)?))
    }

    /// Like [`Parts::run`], but `how` runs the program, for example with a [`Watch`](moonlet_runtime::Watch). If it fails, the other
    /// devices have to be told ([`Transport::stop`]); [`Ready`] does that for its own errors.
    pub fn run_with(
        &self,
        device: usize,
        from: &Others,
        folders: &Folders,
        backend: &dyn Device,
        how: impl FnOnce(&Ready, &mut dyn Transport) -> Result<Option<Tensor>, Reason>,
    ) -> Result<(), Error> {
        let started = self.with_sizes(&self.sizes(&folders.inputs)?)?;
        started.run_sized(device, from, folders, backend, how)
    }

    /// The same if all sizes are known.
    fn run_sized(
        &self,
        device: usize,
        from: &Others,
        folders: &Folders,
        backend: &dyn Device,
        how: impl FnOnce(&Ready, &mut dyn Transport) -> Result<Option<Tensor>, Reason>,
    ) -> Result<(), Error> {
        let mine = self.devices.get(device).ok_or(Error::NoDevice { devices: self.devices.len() })?;
        let ready = prepare(&mine.program, device, backend, &folders.inputs)?;
        let returns = &self.returns;
        let format = Format::new(&returns.ty, backend.codec(&*returns.ty.elem.dtype)?);
        let part = Part { source: self.source, devices: self.devices.len(), device, returns: &returns.name.to_string(), format };
        run(&part, from, folders, |net| how(&ready, net))
    }
}

/// The `main` function of a program that is one device with a backend of its own. It takes the arguments that `moonlet run` takes
/// for one device. The exit code is 1 if the run fails and 2 for wrong usage.
///
/// A new kind of device needs no change in the crates of Moonlet: write one that implements [`Backend`](moonlet_runtime::Backend), or [`Device`] if it has memory of its own, with this `main`,
///
/// ```no_run
/// # struct MyBackend;
/// # impl moonlet_runtime::Backend for MyBackend {
/// #     fn name(&self) -> &str { "mine" }
/// #     fn supports(&self, _: &moonlet_runtime::Compute) -> Result<(), moonlet_runtime::Reason> { Ok(()) }
/// #     fn run(&self, _: &moonlet_runtime::Compute, x: &[&moonlet_runtime::Tensor]) -> Result<moonlet_runtime::Tensor, moonlet_runtime::Reason> { Ok(x[0].clone()) }
/// # }
/// fn main() -> std::process::ExitCode {
///     moonlet_device::interpret(&MyBackend)
/// }
/// ```
///
/// and say which kind of device it stands for: `moonlet run … --device-program chip=<file>`. **Provisional.**
pub fn interpret(backend: &dyn Device) -> ExitCode {
    interpret_with(backend, &ops::known())
}

/// Like [`interpret`], with another table of instructions than the default one.
pub fn interpret_with(backend: &dyn Device, known: &Instructions) -> ExitCode {
    let (n, fault) = match start(std::env::args().skip(1), backend, known) {
        Err(wrong_usage) => (2, wrong_usage.to_string()),
        Ok(Err(e)) => (1, e),
        Ok(Ok(())) => return ExitCode::SUCCESS,
    };
    eprintln!("{fault}");
    ExitCode::from(n)
}

/// The outer error is wrong usage.
fn start(mut args: impl Iterator<Item = String>, backend: &dyn Device, known: &Instructions) -> Result<Result<(), String>, OptionsError> {
    let (Some("run"), Some(dir)) = (args.next().as_deref(), args.next()) else { return Err(OptionsError::Usage(USAGE.to_string())) };
    let o = options(&named(args, &DEVICE, USAGE)?, USAGE)?;
    let (device, from) = o.device.ok_or_else(|| OptionsError::Usage(USAGE.to_string()))?;
    let done = read_folder(&dir).and_then(|f| Parts::read_with(&dir, &f, known)).and_then(|p| p.run(device, &from, &o.folders, backend));
    Ok(done.map_err(|e| format!("device {device}: {e}")))
}
