//! `moonlet run` for all devices of a folder on this computer.

use crate::error::Error;
use moonlet::Name;
use moonlet_cpu::Cpu;
use moonlet_device::{output, Folders, Parts, Planned, Start};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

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
    Ok(output::run_all(parts, dir, folders, &Cpu, start)?)
}
