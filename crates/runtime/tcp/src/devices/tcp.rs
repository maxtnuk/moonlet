//! The connections of one device.

use super::lanes::Above;
use crate::stream::{Fault, Head, Kind, Stream};
use crate::TcpError;
use moonlet::{BinaryName, InstrRef};
use moonlet_runtime::{Call, Format, Lanes, Reason, Tensor, Transport};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How long a device that stops waits for the others to take the message.
pub(super) const GOODBYE: Duration = Duration::from_secs(1);

/// The connections of one device to all others. Made by [`Host::meet`](crate::Host::meet) and [`Tcp::join`].
pub struct Tcp {
    pub(super) device: usize,
    pub(super) peers: BTreeMap<usize, Stream>,
    /// Another device has stopped the run; its reason, to be passed on unchanged.
    pub(super) heard: Arc<Mutex<Option<String>>>,
    /// If this is a lane: the connections beside it.
    pub(super) above: Option<Arc<Above>>,
}

impl Tcp {
    pub(super) fn new(device: usize) -> Tcp {
        Tcp { device, peers: BTreeMap::new(), heard: Arc::default(), above: None }
    }

    pub(super) fn peer(&self, device: usize) -> Result<&Stream, TcpError> {
        self.peers.get(&device).ok_or(TcpError::NotConnected { device })
    }

    /// Sends the same message to one device after the other.
    fn give(&mut self, to: &[usize], id: &InstrRef, x: &Tensor, format: &Format) -> Result<(), TcpError> {
        if to.is_empty() {
            return Ok(());
        }
        let message = Kind::Data.filled(&id.to_string(), format.size(x.shape()), |out| format.encode_into(x, out))?;
        to.iter().try_for_each(|d| self.hand(*d, id, &message))
    }

    fn hand(&mut self, to: usize, id: &InstrRef, message: &[u8]) -> Result<(), TcpError> {
        let stream = self.peer(to)?;
        // While this device writes here, the other one has nothing to say to it, unless it stops or is somewhere else
        let written = stream.write(message, || if stream.incoming() { Err(Fault::Late) } else { Ok(()) });
        match written {
            Ok(()) => return Ok(()),
            Err(over @ Fault::Over(_)) => return Err(over.of(to)),
            Err(_) => {}
        }
        // a device that stops says why before it closes the connection
        let h = self.next(to, Some(Instant::now() + GOODBYE))?;
        Err(h.out_of_order(to, id))
    }

    fn take(&mut self, from: usize, id: &InstrRef, shape: &[usize], format: &Format) -> Result<Tensor, TcpError> {
        let h = self.next(from, None)?;
        if h.kind != Kind::Data || h.label != id.to_string() {
            return Err(h.out_of_order(from, id));
        }
        let size = format.size(shape);
        if h.body != size {
            return Err(TcpError::Length { device: from, found: h.body, expected: size });
        }
        let body = self.peer(from)?.bytes(size, None).map_err(|f| self.why(f, from))?;
        Ok(format.decode(&body, shape)?)
    }

    /// The error if this went wrong with the connection to `device`.
    fn why(&self, f: Fault, device: usize) -> TcpError {
        match &self.above {
            Some(above) if f == Fault::Closed => above.closed(device),
            _ => f.of(device),
        }
    }

    /// The next message of a device. If the device has stopped, that is an error with its reason.
    pub(super) fn next(&mut self, from: usize, deadline: Option<Instant>) -> Result<Head, TcpError> {
        let stream = self.peer(from)?;
        let h = stream.head(deadline).map_err(|f| self.why(f, from))?;
        if h.kind == Kind::Stop {
            let reason = stream.text(&h, deadline).map_err(|f| self.why(f, from))?;
            *self.heard.lock().unwrap_or_else(PoisonError::into_inner) = Some(reason.clone());
            return Err(TcpError::Stopped { reason });
        }
        Ok(h)
    }
}

impl Transport for Tcp {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        Ok(self.give(&call.group[1..2], call.id, x, &call.format)?)
    }

    fn send_to_each(&mut self, call: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
        Ok(self.give(to, call.id, x, &call.format)?)
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        Ok(self.take(call.group[0], call.id, shape, &call.format)?)
    }

    fn lanes(&mut self, names: &[BinaryName]) -> Result<Lanes, Reason> {
        Ok(self.open_lanes(names)?)
    }

    fn stop(&mut self, why: &str) {
        let why = self.heard.lock().unwrap_or_else(PoisonError::into_inner).take().unwrap_or_else(|| format!("device {}: {why}", self.device));
        let deadline = Instant::now() + GOODBYE;
        let peers = std::mem::take(&mut self.peers);
        for stream in peers.values() {
            stream.refuse(&why, deadline);
        }
        Stream::drain(peers.values(), deadline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{InstrId, Name, ReduceOp};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    /// Device 0 of four, and the other ends of its connections. Nobody is behind them, so a test sees the bytes themselves.
    fn first() -> (Tcp, Vec<TcpStream>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut net = Tcp::new(0);
        let ends = (1..4).map(|d| {
            net.peers.insert(d, Stream::connect(l.local_addr().unwrap(), Instant::now() + GOODBYE).unwrap().unwrap());
            l.accept().unwrap().0
        });
        let ends = ends.collect();
        (net, ends)
    }

    fn message(body: &[u8]) -> Vec<u8> {
        let mut m = b"MLT1\x03\0\0\0\x0c\0\0\0".to_vec();
        m.extend((body.len() as u64).to_le_bytes());
        m.extend(b"nvswitch:ar1");
        m.extend(body);
        m
    }

    /// Everybody gets the message that it would get alone, once.
    #[test]
    fn the_bytes_of_collectives() {
        let id = InstrRef { section: None, binary: BinaryName::new("nvswitch").unwrap(), id: InstrId { name: Name::new("ar1").unwrap(), layer: None } };
        let call = Call { id: &id, group: &[0, 1, 2, 3], device: 0, format: Format::standard("bf16") };
        let x = Tensor::new(vec![2], vec![1.0, -2.0]);
        let run = |f: &dyn Fn(&mut Tcp) -> Tensor| {
            let (mut net, mut ends) = first();
            // 1 and 0.5
            ends.iter_mut().for_each(|s| s.write_all(&message(&[0x80, 0x3f, 0, 0x3f])).unwrap());
            f(&mut net);
            drop(net);
            ends.into_iter().map(|mut s| {
                let mut all = vec![];
                s.read_to_end(&mut all).unwrap();
                all
            }).collect::<Vec<_>>()
        };
        // 4 and −0.5
        let sum = run(&|net| net.all_reduce(&call, ReduceOp::Sum, &x).unwrap());
        assert_eq!(sum, vec![message(&[0x80, 0x40, 0, 0xbf]); 3]);
        let whole = run(&|net| net.all_gather(&call, 0, &[1, 0, 2, 3], &x).unwrap());
        assert_eq!(whole, vec![message(&[0x80, 0x3f, 0, 0x3f, 0x80, 0x3f, 0, 0xc0, 0x80, 0x3f, 0, 0x3f, 0x80, 0x3f, 0, 0x3f]); 3]);
    }
}
