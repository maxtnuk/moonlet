//! A device that interprets its program, with any backend.

use crate::options::{code, exit, named, Ended, CALLER};
use crate::{options, output, run, serve, Error, Folders, OptionsError, Others, Part, Returned, Start, DEVICE};
use moonlet::ops::{self, Instructions};
use moonlet::{Name, Section, SystemFile, Value};
use moonlet_runtime::{prepare, Device, Format, Ready, Reason, Tensor, Transport};
use moonlet_split::{DeviceProgram, Files, Fingerprint, RunPlan, PLAN, PROGRAM, SYSTEM};
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage: a device program for `moonlet run --device-program <kind>=<this file>`, which can also be started by itself:
  run <folder> --inputs <folder> --results <new folder> [--record <new folder>] [--timeout <seconds>]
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

/// Writes the files of `moonlet split` to a new folder, which [`read_folder`] reads. An error if there is something with this name.
///
/// ```
/// let text = "topology\n  level chip device\n  level node = chip × 1  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2} f64 ^\n  return x\n";
/// let files = moonlet_split::split(text)?;
/// # let dir = std::env::temp_dir().join(format!("moonlet-write-folder-{}", std::process::id()));
/// # let dir = dir.to_str().unwrap();
/// moonlet_device::write_folder(dir, &files)?;
/// assert_eq!(moonlet_device::read_folder(dir)?, files);
/// # std::fs::remove_dir_all(dir)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_folder(dir: impl AsRef<Path>, files: &Files) -> Result<(), Error> {
    let dir = dir.as_ref();
    if dir.exists() {
        return Err(Error::NotWritten { path: dir.to_path_buf() });
    }
    std::fs::create_dir_all(dir).map_err(|error| Error::Io { path: dir.to_path_buf(), error })?;
    for (name, text) in files {
        let path = dir.join(name);
        std::fs::write(&path, text).map_err(|error| Error::Io { path, error })?;
    }
    Ok(())
}

/// All devices of a system, from the files of `moonlet split`.
pub struct Parts {
    pub source: Fingerprint,
    /// In the order of their numbers.
    pub devices: Vec<Planned>,
    /// The values that the system returns, in its order.
    pub returns: Vec<Value>,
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
        // one program returns values, and its lines make them (RT3)
        let made = |s: &Section| s.returns.iter().filter_map(|r| s.program.instrs.iter().flat_map(|p| p.instr.outs()).find(|v| v.name == *r).cloned()).collect::<Vec<_>>();
        let returns = system.sections.iter().map(made).find(|all| !all.is_empty()).ok_or(Error::NothingReturned)?;
        let plan = RunPlan::parse(PLAN, &files[PLAN])?;
        let device = |d: moonlet_split::PlanLine| {
            let file = format!("{}{PROGRAM}", d.program);
            let program = DeviceProgram::parse_with(&file, &files[&file], known)?;
            Ok(Planned { kind: d.kind.unwrap_or_else(|| system.topology.device.clone()), name: d.program, program })
        };
        let devices = plan.devices.into_iter().map(device).collect::<Result<_, Error>>()?;
        Ok(Parts { source, devices, returns })
    }

    /// Is one device: runs its program with this backend and writes its pieces of the results.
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
        how: impl FnOnce(&Ready, &mut dyn Transport) -> Result<Vec<Tensor>, Reason>,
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
        how: impl FnOnce(&Ready, &mut dyn Transport) -> Result<Vec<Tensor>, Reason>,
    ) -> Result<(), Error> {
        let mine = self.devices.get(device).ok_or(Error::NoDevice { devices: self.devices.len() })?;
        let ready = prepare(&mine.program, device, backend, &folders.inputs)?;
        let here = self.returns.iter().filter(|v| mine.program.returns.contains(&v.name));
        let returns = here.map(|v| Ok(Returned { value: v.name.to_string(), format: Format::new(&v.ty, backend.codec(&*v.ty.elem.dtype)?) })).collect::<Result<_, Error>>()?;
        let part = Part { source: self.source, devices: self.devices.len(), device, returns };
        run(&part, from, folders, |net| how(&ready, net))
    }
}

/// The `main` function of a program that is one device with a backend of its own, or all devices of a system. It takes the arguments
/// that `moonlet run` takes. Without `--device` it starts itself once for every device, and prints and writes what `moonlet run` does:
/// `my-device run parts --inputs in --results out`. The exit code is 1 if the run fails and 2 for wrong usage.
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
    exit(start(std::env::args().skip(1), backend, known))
}

/// Like [`interpret_with`], for a program that gets its arguments in another way: the first one is `run`. Returns the exit code.
pub fn interpret_args(args: impl IntoIterator<Item = String>, backend: &dyn Device, known: &Instructions) -> u8 {
    code(start(args.into_iter(), backend, known))
}

fn start(mut args: impl Iterator<Item = String>, backend: &dyn Device, known: &Instructions) -> Ended {
    let (Some("run"), Some(dir)) = (args.next().as_deref(), args.next()) else { return Err(OptionsError::Usage(USAGE.to_string())) };
    let mut named = named(args, &[&DEVICE[..], &[CALLER]].concat(), USAGE)?;
    if let Some(caller) = named.remove(CALLER) {
        return serve::start(&dir, &caller, &named, backend, known);
    }
    let o = options(&named, USAGE)?;
    let parts = read_folder(&dir).and_then(|f| Parts::read_with(&dir, &f, known));
    let imitates = backend.backend().is_some_and(|b| b.imitates_memories());
    Ok(match o.device {
        None => parts.and_then(|p| {
            if imitates {
                output::say_imitated(&p.devices);
            }
            output::run_all(&p, &dir, &o.folders, backend, |_| Start::Myself(vec![]))
        }).map_err(|e| e.to_string()),
        Some((device, from)) => parts.and_then(|p| {
            // whoever started this process does not know it; the first device of the kind says it for all of them
            let alike = |d: &&Planned| p.devices.get(device).is_some_and(|own| own.kind == d.kind);
            if imitates && p.devices.iter().position(|d| alike(&d)) == Some(device) {
                output::say_imitated(p.devices.iter().filter(alike));
            }
            p.run(device, &from, &o.folders, backend)
        }).map_err(|e| format!("device {device}: {e}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_that_exists_is_left_as_it_is() {
        let top = std::env::temp_dir().join(format!("moonlet-new-folder-{}", std::process::id()));
        let files = Files::from([(SYSTEM.to_string(), "new".to_string())]);
        // the folders above it are made too
        let dir = top.join("a/b");
        write_folder(&dir, &files).unwrap();
        std::fs::write(dir.join(SYSTEM), "old").unwrap();
        let again = write_folder(&dir, &files).map_err(|e| e.to_string());
        let kept = std::fs::read_to_string(dir.join(SYSTEM)).unwrap();
        std::fs::remove_dir_all(&top).unwrap();
        assert_eq!((again, kept.as_str()), (Err(format!("{} already exists, not written", dir.display())), "old"));
    }
}
