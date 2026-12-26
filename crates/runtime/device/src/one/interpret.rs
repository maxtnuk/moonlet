//! A device that interprets its program, with any backend.

use super::options::{code, exit, named, Ended, Options, CALLER, DEVICE};
use super::run::{Folders, Others, Part};
use crate::{read_folder, stay, Error, OptionsError, Parts, Planned, Start};
use moonlet::ops::{self, Instructions};
use moonlet_runtime::{Device, Format, Ready, Reason, Tensor, Transport};
use std::process::ExitCode;

const USAGE: &str = "usage: a device program for `moonlet run --device-program <kind>=<this file>`, which can also be started by itself:
  run <folder> --inputs <folder> --results <new folder> [--record <new folder>] [--timeout <seconds>]
  run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
  run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>";

impl Parts {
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

    /// [`Parts::run_with`] once all sizes are known.
    fn run_sized(
        &self,
        device: usize,
        from: &Others,
        folders: &Folders,
        backend: &dyn Device,
        how: impl FnOnce(&Ready, &mut dyn Transport) -> Result<Vec<Tensor>, Reason>,
    ) -> Result<(), Error> {
        let mine = self.devices.get(device).ok_or(Error::NoDevice { devices: self.devices.len() })?;
        let ready = Ready::new(&mine.program, device, backend, &folders.inputs)?;
        let here = self.returns.iter().filter(|v| mine.program.returns.contains(&v.name));
        let returns = here.map(|v| Ok((v.name.to_string(), Format::on(backend, &v.ty)?))).collect::<Result<_, Error>>()?;
        let part = Part { source: self.source, devices: self.devices.len(), device, returns };
        part.run(from, folders, |net| how(&ready, net))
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
        return stay::start(&dir, &caller, &named, backend, known);
    }
    let o = Options::read(&named, USAGE)?;
    if o.device.is_none() {
        o.folders.are_new()?;
    }
    let parts = read_folder(&dir).and_then(|f| Parts::read_with(&dir, &f, known));
    let imitates = backend.backend().is_some_and(|b| b.imitates_memories());
    Ok(match o.device {
        None => parts.and_then(|p| {
            if imitates {
                Planned::say_imitated(&p.devices);
            }
            p.run_all_and_print(&dir, &o.folders, backend, |_| Start::Myself(vec![]))
        }).map_err(|e| e.to_string()),
        Some((device, from)) => parts.and_then(|p| {
            // whoever started this process does not know that its backend imitates memories; the first device of the kind says it for all of them
            let alike = |d: &&Planned| p.devices.get(device).is_some_and(|own| own.kind == d.kind);
            if imitates && p.devices.iter().position(|d| alike(&d)) == Some(device) {
                Planned::say_imitated(p.devices.iter().filter(alike));
            }
            p.run(device, &from, &o.folders, backend)
        }).map_err(|e| format!("device {device}: {e}")),
    })
}
