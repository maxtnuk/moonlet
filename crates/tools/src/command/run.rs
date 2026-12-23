//! `moonlet run`: all devices of a folder on this computer, or one of them.

use crate::{or_print, USAGE};
use crate::error::Error;
use crate::trial::{compare, time};
use super::Args;
use moonlet::Name;
use moonlet_cpu::Cpu;
use moonlet_device::{read_folder, Folders, Others, Parts, Planned, Start};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub fn run() -> Result<bool, Error> {
    let a = Args::read(&[&moonlet_device::DEVICE[..], &["--built", "--device-program", compare::VALUES, time::TIMES, time::REPEAT]].concat())?;
    let [dir] = &a.rest[..] else { return Err(Error::Usage) };
    let watched = [compare::VALUES, time::TIMES, time::REPEAT].iter().any(|o| a.named.contains_key(*o));
    let mut others = DevicePrograms::new();
    for p in &a.repeated {
        let (kind, file) = p.split_once('=').and_then(|(k, f)| Some((Name::new(k)?, f))).ok_or_else(|| Error::DeviceProgram { given: p.clone() })?;
        if others.insert(kind, file.into()).is_some() {
            return Err(Error::KindTwice { given: p.clone() });
        }
    }
    let o = moonlet_device::Options::read(&a.named, USAGE)?;
    let parts = || -> Result<Parts, Error> { Ok(Parts::read(dir, &read_folder(dir)?)?) };
    let done = match (o.device, a.named.get("--built")) {
        (None, built) if !watched => parts().and_then(|p| {
            // what the other programs do with memories is for them to say
            moonlet_device::Planned::say_imitated(p.devices.iter().filter(|d| !others.contains_key(&d.kind)));
            all(dir, &p, &o.folders, built.map(Path::new), &others)
        }),
        (Some((device, from)), None) if others.is_empty() => parts().and_then(|p| device_run(&p, device, &from, &o.folders, &a.named)).map_err(Error::device(device)),
        // one device with another program is started as that program, and only the commands that need values or times ask for them
        _ => return Err(Error::Usage),
    };
    Ok(or_print(done).is_some())
}

/// Is one device. `moonlet compare` and `moonlet time` start it with an option of their own, which says what else to write.
fn device_run(p: &Parts, device: usize, from: &Others, folders: &Folders, named: &BTreeMap<String, String>) -> Result<(), Error> {
    let program = || p.devices.get(device).map(|d| &d.program).ok_or(Error::NoDevice { devices: p.devices.len() });
    if let Some(values) = named.get(compare::VALUES) {
        let mut keep = compare::Keep::new(program()?, Path::new(values), device)?;
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| Ok(ready.watched(net, &mut keep)?))?);
    }
    if let Some(times) = named.get(time::TIMES) {
        let repeat = named.get(time::REPEAT).and_then(|n| n.parse().ok()).ok_or(Error::Together { option: time::TIMES, other: time::REPEAT })?;
        let (devices, lines) = (p.devices.len(), program()?.steps.len());
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| time::measure(ready, net, (device, devices), lines, repeat, Path::new(times)))?);
    }
    Ok(p.run(device, from, folders, &Cpu)?)
}

/// The file to start for a device, by kind of device.
pub type DevicePrograms = BTreeMap<Name, PathBuf>;

/// Every device is the program for its kind in `others`, or else the executable of its program in the folder `built`, or else this
/// program.
pub fn all(dir: &str, parts: &Parts, folders: &Folders, built: Option<&Path>, others: &DevicePrograms) -> Result<(), Error> {
    if let Some(kind) = others.keys().find(|k| parts.devices.iter().all(|d| d.kind != **k)) {
        return Err(Error::NoSuchKind { kind: kind.clone() });
    }
    let start = |d: &Planned| match (others.get(&d.kind), built) {
        (Some(file), _) => Start::Program(file.clone()),
        (None, Some(folder)) => Start::Built(folder.to_path_buf()),
        (None, None) => Start::Myself(vec![]),
    };
    // a folder that no device needs is still one that was asked for
    if let Some(b) = built.filter(|_| parts.devices.iter().all(|d| others.contains_key(&d.kind))) {
        b.canonicalize().map_err(Error::io(b))?;
    }
    Ok(parts.run_all_and_print(dir, folders, &Cpu, start)?)
}
