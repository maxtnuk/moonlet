//! Running one device alone: what it received in a joint run is stored, and played back later.
//!
//! The folder of a device, `device1`, has one `.npy` file per communication instruction that gave it a value
//! (`nvswitch.ar1.npy`; `nvswitch.ar1#2.npy` for the second value of the same one), and `recording.txt`, which is written last and therefore only there if the run finished.

use crate::execute::file_name;
use crate::{npy, Call, Tensor, Transport};
use moonlet::{InstrRef, ReduceOp};
use moonlet_split::Fingerprint;
use std::path::{Path, PathBuf};

const HEAD: &str = "recording.txt";

fn folder(recording: &Path, device: usize) -> PathBuf {
    recording.join(format!("device{device}"))
}

fn head(source: Fingerprint, device: usize) -> String {
    format!("moonlet recording (provisional)\nsource {source}\ndevice {device}\n")
}

/// Gives a file to every value that an instruction receives.
#[derive(Default)]
struct Received {
    last: Option<InstrRef>,
    /// How many values the last instruction has received.
    count: usize,
}

impl Received {
    fn file(&mut self, folder: &Path, call: &Call) -> PathBuf {
        self.count = if self.last.as_ref() == Some(call.id) { self.count + 1 } else { 1 };
        self.last = Some(call.id.clone());
        let more = if self.count > 1 { format!("#{}", self.count) } else { String::new() };
        folder.join(format!("{}{more}.npy", file_name(call.id)))
    }
}

/// Communicates through another transport and stores what this device receives.
pub struct Record<T> {
    inner: T,
    folder: PathBuf,
    head: String,
    received: Received,
}

impl<T: Transport> Record<T> {
    /// Creates the folder of the device inside `recording`. An error if it exists.
    pub fn new(inner: T, recording: &Path, source: Fingerprint, device: usize) -> Result<Record<T>, String> {
        let folder = folder(recording, device);
        std::fs::create_dir_all(recording).and_then(|_| std::fs::create_dir(&folder)).map_err(|e| format!("{}: {e}", folder.display()))?;
        Ok(Record { inner, folder, head: head(source, device), received: Received::default() })
    }

    /// Marks the recording as complete.
    pub fn finish(self) -> Result<(), String> {
        let file = self.folder.join(HEAD);
        std::fs::write(&file, self.head).map_err(|e| format!("{}: {e}", file.display()))
    }

    fn keep(&mut self, call: &Call, x: Tensor) -> Result<Tensor, String> {
        npy::write(&self.received.file(&self.folder, call), &x, &call.format)?;
        Ok(x)
    }
}

impl<T: Transport> Transport for Record<T> {
    fn all_reduce(&mut self, call: &Call, op: ReduceOp, x: &Tensor) -> Result<Tensor, String> {
        let y = self.inner.all_reduce(call, op, x)?;
        self.keep(call, y)
    }

    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, String> {
        let y = self.inner.all_gather(call, axis, order, x)?;
        self.keep(call, y)
    }

    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), String> {
        self.inner.send(call, x)
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, String> {
        let y = self.inner.recv(call, shape)?;
        self.keep(call, y)
    }

    fn stop(&mut self, why: &str) {
        self.inner.stop(why)
    }
}

/// Gives a device what it received in a recorded run. There is no network, and what the device sends is ignored.
///
/// The recording belongs to the inputs of the recorded run. It does not contain them, so other inputs are not noticed.
pub struct Replay {
    folder: PathBuf,
    received: Received,
}

impl Replay {
    /// An error if the recording is of another system, or incomplete.
    pub fn open(recording: &Path, source: Fingerprint, device: usize) -> Result<Replay, String> {
        let folder = folder(recording, device);
        let file = folder.join(HEAD);
        let found = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}; there is no complete recording of device {device}", file.display()))?;
        if found != head(source, device) {
            return Err(format!("{} is not a recording of device {device} of the system {source}", file.display()));
        }
        Ok(Replay { folder, received: Received::default() })
    }

    fn next(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, String> {
        npy::read(&self.received.file(&self.folder, call), shape, &call.format)
    }
}

impl Transport for Replay {
    fn all_reduce(&mut self, call: &Call, _: ReduceOp, x: &Tensor) -> Result<Tensor, String> {
        self.next(call, x.shape())
    }

    fn all_gather(&mut self, call: &Call, axis: usize, _: &[usize], x: &Tensor) -> Result<Tensor, String> {
        let mut shape = x.shape().to_vec();
        shape[axis] *= call.group.len();
        self.next(call, &shape)
    }

    fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), String> {
        Ok(())
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, String> {
        self.next(call, shape)
    }

    fn stop(&mut self, _: &str) {}
}
