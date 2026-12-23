//! A device that interprets its program, with any backend.

use crate::options::named;
use crate::{options, run, Folders, Others, Part, DEVICE};
use moonlet::ops::{self, Instructions};
use moonlet::{Name, Section, SystemFile, Value};
use moonlet_runtime::{prepare, Backend, Format, Ready, Tensor, Transport};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, PLAN, PROGRAM, SYSTEM};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: a device program for `moonlet run --device-program <kind>=<this file>`, which can also be started by itself:
  run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
  run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>";

/// The name that `moonlet split` once gave to the copy of the system.
const OLD_SYSTEM: &str = "system.ir";

/// The files that `moonlet split` writes, from a folder.
pub fn read_folder(dir: &str) -> Result<Files, String> {
    let mut files = Files::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))? {
        let e = e.map_err(|e| format!("{dir}: {e}"))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name == SYSTEM || name == PLAN || name.ends_with(PROGRAM) {
            files.insert(name, std::fs::read_to_string(e.path()).map_err(|x| format!("{}: {x}", e.path().display()))?);
        }
    }
    let old = Path::new(dir).join(OLD_SYSTEM);
    if !files.contains_key(SYSTEM) && old.exists() {
        return Err(format!("{dir}: made by an older moonlet split: it has {OLD_SYSTEM} instead of {SYSTEM}. Split it again: moonlet split {} -o <new folder>", old.display()));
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
    pub fn read(dir: &str, files: &Files) -> Result<Parts, String> {
        Parts::read_with(dir, files, &ops::known())
    }

    /// Like [`Parts::read`], with another table of instructions than the default one.
    pub fn read_with(dir: &str, files: &Files, known: &Instructions) -> Result<Parts, String> {
        let system = moonlet_split::join_with(files, known).map_err(|e| format!("{dir}: {e}"))?;
        let source = Fingerprint::of(&system);
        let system = SystemFile::parse_with(dir, &system, known).map_err(|e| e.to_string())?;
        // one program returns a value (RT3)
        let made = |s: &Section| s.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| Some(&v.name) == s.returns.as_ref()).cloned();
        let returns = system.sections.iter().find_map(made).ok_or("nothing is returned")?;
        let plan = RunPlan::parse(PLAN, &files[PLAN]).map_err(|e| e.to_string())?;
        let device = |d: moonlet_split::PlanLine| {
            let file = format!("{}{PROGRAM}", d.program);
            let program = DeviceProgram::parse_with(&file, &files[&file], known).map_err(|e| e.to_string())?;
            Ok(Planned { kind: d.kind.unwrap_or_else(|| system.topology.device.clone()), name: d.program, program })
        };
        let devices = plan.devices.into_iter().map(device).collect::<Result<_, String>>()?;
        Ok(Parts { source, devices, returns })
    }

    /// Is one device: runs its program with this backend and writes its piece of the result.
    pub fn run(&self, device: usize, from: &Others, folders: &Folders, backend: &dyn Backend) -> Result<(), String> {
        self.run_with(device, from, folders, backend, |ready, net| ready.run(net))
    }

    /// Like [`Parts::run`], but `how` runs the program, for example with a [`Watch`](moonlet_runtime::Watch). If it fails, the other
    /// devices have to be told ([`Transport::stop`]); [`Ready`] does that for its own errors.
    pub fn run_with(
        &self,
        device: usize,
        from: &Others,
        folders: &Folders,
        backend: &dyn Backend,
        how: impl FnOnce(&Ready, &mut dyn Transport) -> Result<Option<Tensor>, String>,
    ) -> Result<(), String> {
        let mine = self.devices.get(device).ok_or_else(|| format!("there is no such device; there are {}", self.devices.len()))?;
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
/// A new kind of device needs no change in the crates of Moonlet: write one that implements [`Backend`], with this `main`,
///
/// ```no_run
/// # struct MyBackend;
/// # impl moonlet_runtime::Backend for MyBackend {
/// #     fn name(&self) -> &str { "mine" }
/// #     fn supports(&self, _: &moonlet_runtime::Compute) -> Result<(), String> { Ok(()) }
/// #     fn run(&self, _: &moonlet_runtime::Compute, x: &[&moonlet_runtime::Tensor]) -> Result<moonlet_runtime::Tensor, String> { Ok(x[0].clone()) }
/// # }
/// fn main() -> std::process::ExitCode {
///     moonlet_device::interpret(&MyBackend)
/// }
/// ```
///
/// and say which kind of device it stands for: `moonlet run … --device-program chip=<file>`. **Provisional.**
pub fn interpret(backend: &dyn Backend) -> ExitCode {
    interpret_with(backend, &ops::known())
}

/// Like [`interpret`], with another table of instructions than the default one.
pub fn interpret_with(backend: &dyn Backend, known: &Instructions) -> ExitCode {
    let (n, fault) = match start(std::env::args().skip(1), backend, known) {
        Err(wrong_usage) => (2, wrong_usage),
        Ok(Err(e)) => (1, e),
        Ok(Ok(())) => return ExitCode::SUCCESS,
    };
    eprintln!("{fault}");
    ExitCode::from(n)
}

/// The outer error is wrong usage.
fn start(mut args: impl Iterator<Item = String>, backend: &dyn Backend, known: &Instructions) -> Result<Result<(), String>, String> {
    let (Some("run"), Some(dir)) = (args.next().as_deref(), args.next()) else { return Err(USAGE.to_string()) };
    let o = options(&named(args, &DEVICE, USAGE)?, USAGE)?;
    let (device, from) = o.device.ok_or(USAGE)?;
    let done = read_folder(&dir).and_then(|f| Parts::read_with(&dir, &f, known)).and_then(|p| p.run(device, &from, &o.folders, backend));
    Ok(done.map_err(|e| format!("device {device}: {e}")))
}
