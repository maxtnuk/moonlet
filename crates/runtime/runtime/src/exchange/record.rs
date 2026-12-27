//! Running one device alone: what it received in a joint run is stored, and played back later.
//!
//! The folder of a device, `device1`, has one `.npy` file per communication instruction that gave it a value
//! (`nvswitch.ar1.npy`; `nvswitch.ar1#2.npy` for the second value of the same one), and `recording.txt`, which is written last and therefore only there if the run finished.

use crate::{npy, Call, Error, Lane, Lanes, NpyError, Reason, Tensor, Transport};
use moonlet::{BinaryName, InstrRef, ReduceOp, ReduceOrder};
use moonlet_split::Fingerprint;
use std::path::{Path, PathBuf};

const HEAD: &str = "recording.txt";

/// Communicates through another transport and stores what this device receives.
pub struct Record<T> {
    inner: T,
    /// Only for the names of the files, so that they are the ones that are read later.
    received: Replay,
}

impl<T: Transport> Record<T> {
    /// Creates the folder of the device inside `recording`. An error if it exists.
    pub fn new(inner: T, recording: &Path, source: Fingerprint, device: usize) -> Result<Record<T>, Error> {
        let received = Replay::new(recording, source, device);
        std::fs::create_dir_all(recording).and_then(|_| std::fs::create_dir(&received.folder)).map_err(|error| Error::Io { path: received.folder.clone(), error })?;
        Ok(Record { inner, received })
    }

    /// Marks the recording as complete.
    pub fn finish(self) -> Result<(), Error> {
        let file = self.received.folder.join(HEAD);
        std::fs::write(&file, self.received.head).map_err(|error| Error::Io { path: file, error })
    }

    fn keep(&mut self, call: &Call, x: Tensor) -> Result<Tensor, Reason> {
        npy::write(&self.received.file(call), &x, &call.format)?;
        Ok(x)
    }
}

impl<T: Transport> Transport for Record<T> {
    fn all_reduce(&mut self, call: &Call, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        let y = self.inner.all_reduce(call, op, x)?;
        self.keep(call, y)
    }

    fn all_reduce_ordered(&mut self, call: &Call, order: &ReduceOrder, op: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        let y = self.inner.all_reduce_ordered(call, order, op, x)?;
        self.keep(call, y)
    }

    fn all_gather(&mut self, call: &Call, axis: usize, order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let y = self.inner.all_gather(call, axis, order, x)?;
        self.keep(call, y)
    }

    fn all_to_all(&mut self, call: &Call, axes: [usize; 2], order: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let y = self.inner.all_to_all(call, axes, order, x)?;
        self.keep(call, y)
    }

    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        self.inner.send(call, x)
    }

    fn send_to_each(&mut self, call: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
        self.inner.send_to_each(call, to, x)
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        let y = self.inner.recv(call, shape)?;
        self.keep(call, y)
    }

    fn lanes(&mut self, names: &[BinaryName]) -> Result<Lanes, Reason> {
        let received = self.received.clone();
        Ok(self.inner.lanes(names)?.map(|inner| Box::new(Record { inner, received: received.clone() })))
    }

    fn stop(&mut self, why: &str) {
        self.inner.stop(why)
    }
}

/// Whether `moonlet.torch.Recorder` wrote this: `rank0.rec`.
fn of_program(recording: &Path) -> bool {
    let is_rank = |name: &str| name.starts_with("rank") && name.ends_with(".rec");
    std::fs::read_dir(recording).is_ok_and(|all| all.flatten().any(|e| e.file_name().to_str().is_some_and(is_rank)))
}

/// Gives a device what it received in a recorded run. There is no network, and what the device sends is ignored.
///
/// The recording belongs to the inputs of the recorded run. It does not contain them, so other inputs are not noticed.
#[derive(Clone)]
pub struct Replay {
    /// The `device1` in the recording.
    folder: PathBuf,
    head: String,
    last: Option<InstrRef>,
    /// How many values the last instruction has received.
    count: usize,
}

impl Replay {
    fn new(recording: &Path, source: Fingerprint, device: usize) -> Replay {
        let head = format!("moonlet recording (provisional)\nsource {source}\ndevice {device}\n");
        Replay { folder: recording.join(format!("device{device}")), head, last: None, count: 0 }
    }

    /// An error if the recording is of another system, or incomplete.
    pub fn open(recording: &Path, source: Fingerprint, device: usize) -> Result<Replay, Error> {
        let replay = Replay::new(recording, source, device);
        let file = replay.folder.join(HEAD);
        let found = std::fs::read_to_string(&file).map_err(|error| match of_program(recording) {
            true => Error::ProgramRecording { folder: recording.into() },
            false => Error::NoRecording { file: file.clone(), device, error },
        })?;
        if found != replay.head {
            return Err(Error::OtherRecording { file, device, system: source });
        }
        Ok(replay)
    }

    /// The file of the next value: `nvswitch.ar1.npy`, then `nvswitch.ar1#2.npy`.
    fn file(&mut self, call: &Call) -> PathBuf {
        self.count = if self.last.as_ref() == Some(call.id) { self.count + 1 } else { 1 };
        self.last = Some(call.id.clone());
        let more = if self.count > 1 { format!("#{}", self.count) } else { String::new() };
        // `nvswitch.ar1` for `nvswitch:ar1`, `train.pcie.mv1` for `train/pcie:mv1`
        self.folder.join(format!("{}{more}.npy", call.id.to_string().replace(['/', ':'], ".")))
    }

    fn next(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, NpyError> {
        npy::read(&self.file(call), shape, &call.format)
    }
}

impl Transport for Replay {
    fn all_reduce(&mut self, call: &Call, _: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        Ok(self.next(call, x.shape())?)
    }

    fn all_reduce_ordered(&mut self, call: &Call, _: &ReduceOrder, _: ReduceOp, x: &Tensor) -> Result<Tensor, Reason> {
        Ok(self.next(call, x.shape())?)
    }

    fn all_gather(&mut self, call: &Call, axis: usize, _: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let mut shape = x.shape().to_vec();
        shape[axis] *= call.group.len();
        Ok(self.next(call, &shape)?)
    }

    fn all_to_all(&mut self, call: &Call, [from, to]: [usize; 2], _: &[usize], x: &Tensor) -> Result<Tensor, Reason> {
        let mut shape = x.shape().to_vec();
        shape[from] *= call.group.len();
        shape[to] /= call.group.len();
        Ok(self.next(call, &shape)?)
    }

    fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
        Ok(())
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        Ok(self.next(call, shape)?)
    }

    /// Every instruction has files of its own, so the lanes do not have to know of each other.
    fn lanes(&mut self, names: &[BinaryName]) -> Result<Lanes, Reason> {
        Ok(Lanes::new(names.iter().map(|n| (n.clone(), Box::new(self.clone()) as Lane)), || {}))
    }

    fn stop(&mut self, _: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Format;
    use moonlet::{InstrId, Name};

    struct Several(Vec<usize>);

    impl Transport for Several {
        fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
            unreachable!()
        }
        fn send_to_each(&mut self, _: &Call, to: &[usize], _: &Tensor) -> Result<(), Reason> {
            self.0.extend(to);
            Ok(())
        }
        fn recv(&mut self, _: &Call, _: &[usize]) -> Result<Tensor, Reason> {
            unreachable!()
        }
        fn stop(&mut self, _: &str) {}
    }

    /// To record a run must not take away what the transport does better.
    #[test]
    fn the_other_transport_sends_to_all_at_once() {
        let id = InstrRef { section: None, binary: BinaryName::new("pcie").unwrap(), id: InstrId { name: Name::new("mv1").unwrap(), layer: None } };
        let call = Call { id: &id, group: &[0, 1, 2], device: 0, format: Format::f64() };
        let mut net = Record { inner: Several(vec![]), received: Replay::new(Path::new(""), Fingerprint::of(""), 0) };
        net.send_to_each(&call, &[1, 2], &Tensor::full(vec![1], 0.0)).unwrap();
        assert_eq!(net.inner.0, [1, 2]);
    }

    /// Device 1 gets the second column of both rows, and later it finds the same two cells in the recording.
    #[test]
    fn pieces_from_each_other_are_found_again() {
        struct Column;
        impl Transport for Column {
            fn send(&mut self, _: &Call, _: &Tensor) -> Result<(), Reason> {
                Ok(())
            }
            fn recv(&mut self, _: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
                Ok(Tensor::full(shape.to_vec(), 2.0))
            }
            fn stop(&mut self, _: &str) {}
        }
        let dir = std::env::temp_dir().join(format!("moonlet-exchange-{}", std::process::id()));
        let id = InstrRef { section: None, binary: BinaryName::new("pcie").unwrap(), id: InstrId { name: Name::new("aa1").unwrap(), layer: None } };
        let call = Call { id: &id, group: &[0, 1], device: 1, format: Format::f64() };
        let x = Tensor::new(vec![1, 2], vec![3.0, 4.0]);
        let mut net = Record::new(Column, &dir, Fingerprint::of(""), 1).unwrap();
        let got = net.all_to_all(&call, [0, 1], &[0, 1], &x).unwrap();
        net.finish().unwrap();
        let again = Replay::open(&dir, Fingerprint::of(""), 1).unwrap().all_to_all(&call, [0, 1], &[0, 1], &x);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(got.shape() == [2, 1] && got.data() == [2.0, 4.0] && got.same_bits(&again.unwrap()));
    }
}
