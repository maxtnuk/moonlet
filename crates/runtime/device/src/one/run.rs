//! One device of a run.

use crate::{Error, OptionsError};
use moonlet_runtime::{npy, Format, Reason, Record, Replay, Tensor, Transport};
use moonlet_split::Fingerprint;
use moonlet_tcp::{Host, Run, Tcp};
use std::fmt::Display;
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

/// If this variable is set, a device ends when its standard input ends. `moonlet run` sets it for the devices it starts, so
/// that none outlives it, however it ends.
pub(crate) const STOP_ON_EOF: &str = "MOONLET_STOP_ON_EOF";
/// What device 0 prints in front of its address.
pub(crate) const LISTENS: &str = "device 0 listens at ";

/// Where values are, and how long to wait for the devices to meet.
pub struct Folders {
    pub inputs: PathBuf,
    pub results: PathBuf,
    pub record: Option<PathBuf>,
    pub limit: Duration,
}

impl Folders {
    /// An error if a folder that is to be written is there already. Devices that are started one by one share theirs, so this is for a run of all.
    pub fn are_new(&self) -> Result<(), OptionsError> {
        match [Some(&self.results), self.record.as_ref()].into_iter().flatten().find(|p| p.exists()) {
            Some(p) => Err(OptionsError::Exists { path: p.clone() }),
            None => Ok(()),
        }
    }

    /// The file with the piece that a device has of a returned value.
    pub fn piece(&self, value: impl Display, device: usize) -> PathBuf {
        self.results.join(format!("{value}.device{device}.npy"))
    }

    pub fn whole(&self, value: impl Display) -> PathBuf {
        self.results.join(format!("{value}.npy"))
    }
}

pub enum Others {
    /// The values of the others come from the devices themselves, which meet at this address.
    Join(SocketAddr),
    /// The values of the others come from a folder that `--record` wrote.
    Replay(PathBuf),
}

/// Which device of which system.
pub struct Part<'a> {
    pub source: Fingerprint,
    /// How many devices the system has.
    pub devices: usize,
    pub device: usize,
    /// In the order in which the program gives them, each with its name and how it is stored.
    pub returns: Vec<(String, Format<'a>)>,
}

impl Part<'_> {
    /// Connects the device, calls `program`, and writes its pieces of the results. If `program` fails, it has to tell the others itself
    /// ([`Transport::stop`]).
    pub fn run(&self, from: &Others, folders: &Folders, program: impl FnOnce(&mut dyn Transport) -> Result<Vec<Tensor>, Reason>) -> Result<(), Error> {
        let device = self.device;
        if std::env::var_os(STOP_ON_EOF).is_some() {
            stop_on_eof(device);
        }
        let files: Vec<_> = self.returns.iter().map(|(value, _)| folders.piece(value, device)).collect();
        if let Some(file) = files.iter().find(|f| f.exists()) {
            return Err(Error::Exists { file: file.clone() });
        }
        let results = match from {
            Others::Replay(recording) => program(&mut Replay::open(recording, self.source, device)?).map_err(Error::Program)?,
            Others::Join(at) => self.together(*at, folders, program)?,
        };
        if results.len() != self.returns.len() {
            return Err(Error::Results { found: results.len(), expected: self.returns.len() });
        }
        self.write(&results, &files, folders)
    }

    /// Meets the other devices at this address first.
    fn together(&self, at: SocketAddr, folders: &Folders, program: impl FnOnce(&mut dyn Transport) -> Result<Vec<Tensor>, Reason>) -> Result<Vec<Tensor>, Error> {
        let run = Run { source: self.source, devices: self.devices };
        let mut net = if self.device == 0 {
            let host = Host::bind(at)?;
            println!("{LISTENS}{}", host.address()?);
            host.meet(run, folders.limit)?
        } else {
            Tcp::join(at, run, self.device, folders.limit)?
        };
        let Some(recording) = &folders.record else { return program(&mut net).map_err(Error::Program) };
        let mut net = Record::new(net, recording, self.source, self.device)?;
        let results = program(&mut net).map_err(Error::Program)?;
        net.finish()?;
        Ok(results)
    }

    /// Writes each piece to its file.
    fn write(&self, results: &[Tensor], files: &[PathBuf], folders: &Folders) -> Result<(), Error> {
        let device = self.device;
        if results.is_empty() {
            println!("device {device} returns nothing");
            return Ok(());
        }
        std::fs::create_dir_all(&folders.results).map_err(|error| Error::Io { path: folders.results.clone(), error })?;
        for (((value, format), x), file) in self.returns.iter().zip(results).zip(files) {
            npy::write(file, x, format)?;
            println!("device {device}: {value} → {}", file.display());
        }
        Ok(())
    }
}

/// Ends this process when the standard input ends. That needs a thread of its own, because reading waits.
pub(crate) fn stop_on_eof(device: usize) {
    std::thread::spawn(move || {
        while std::io::stdin().read(&mut [0; 64]).is_ok_and(|n| n > 0) {}
        eprintln!("device {device}: stopped, because the process that started it is gone");
        std::process::exit(1);
    });
}
