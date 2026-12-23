//! One device of a run.

use crate::Error;
use moonlet_runtime::{npy, Format, Reason, Record, Replay, Tensor, Transport};
use moonlet_split::Fingerprint;
use moonlet_tcp::{Host, Run};
use std::fmt::Display;
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// If this variable is set, a device ends when its standard input ends. `moonlet run` sets it for the devices it starts, so
/// that none outlives it, however it ends.
pub(crate) const STOP_ON_EOF: &str = "MOONLET_STOP_ON_EOF";
/// What device 0 prints before the address.
pub(crate) const LISTENS: &str = "device 0 listens at ";

/// Where values are, and how long to wait for the devices to meet.
pub struct Folders {
    pub inputs: PathBuf,
    pub results: PathBuf,
    pub record: Option<PathBuf>,
    pub limit: Duration,
}

/// Where a device gets the values of other devices from.
pub enum Others {
    /// From the devices that meet at this address.
    Join(SocketAddr),
    /// From a folder that `--record` wrote.
    Replay(PathBuf),
}

/// Which device of which system.
pub struct Part<'a> {
    pub source: Fingerprint,
    /// The number of devices of the system.
    pub devices: usize,
    pub device: usize,
    /// The value that the system returns.
    pub returns: &'a str,
    /// How that value is stored.
    pub format: Format<'a>,
}

/// The file for one device's piece of the result.
pub fn piece(results: &Path, returns: impl Display, device: usize) -> PathBuf {
    results.join(format!("{returns}.device{device}.npy"))
}

/// Is one device: connects it, calls `program`, and writes its piece of the result. If `program` fails, it has to tell the
/// others itself ([`Transport::stop`]).
pub fn run(part: &Part, from: &Others, folders: &Folders, program: impl FnOnce(&mut dyn Transport) -> Result<Option<Tensor>, Reason>) -> Result<(), Error> {
    let device = part.device;
    if std::env::var_os(STOP_ON_EOF).is_some() {
        stop_on_eof(device);
    }
    let file = piece(&folders.results, part.returns, device);
    if file.exists() {
        return Err(Error::Exists { file });
    }
    let result = match from {
        Others::Replay(recording) => program(&mut Replay::open(recording, part.source, device)?).map_err(Error::Program)?,
        Others::Join(at) => {
            let run = Run { source: part.source, devices: part.devices };
            let mut net = if device == 0 {
                let host = Host::bind(*at)?;
                println!("{LISTENS}{}", host.address()?);
                host.meet(run, folders.limit)?
            } else {
                moonlet_tcp::join(*at, run, device, folders.limit)?
            };
            match &folders.record {
                None => program(&mut net).map_err(Error::Program)?,
                Some(recording) => {
                    let mut net = Record::new(net, recording, part.source, device)?;
                    let result = program(&mut net).map_err(Error::Program)?;
                    net.finish()?;
                    result
                }
            }
        }
    };
    let Some(x) = result else {
        println!("device {device} returns nothing");
        return Ok(());
    };
    std::fs::create_dir_all(&folders.results).map_err(|error| Error::Io { path: folders.results.clone(), error })?;
    npy::write(&file, &x, &part.format)?;
    println!("device {device}: {} → {}", part.returns, file.display());
    Ok(())
}

/// Ends this process when the standard input ends. The only thread of a device.
fn stop_on_eof(device: usize) {
    std::thread::spawn(move || {
        while std::io::stdin().read(&mut [0; 64]).is_ok_and(|n| n > 0) {}
        eprintln!("device {device}: stopped, because the process that started it is gone");
        std::process::exit(1);
    });
}
