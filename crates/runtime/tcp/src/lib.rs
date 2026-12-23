//! Communication over TCP, with nothing but the standard library. Every device has a connection to every other device.
//!
//! **Only for one computer.** There is no authentication and no encryption: whoever can reach the ports can take part in a
//! run. So only loopback addresses (`127.0.0.1`, `::1`) are accepted. Other users of the same computer can still reach them.
//!
//! # Finding each other
//! Device 0 listens at an address that all devices are given ([`Host`]); the others call [`join`]. Each one says which system
//! it runs (the fingerprint), its number, how many devices it expects, and where it listens itself. When all are there,
//! device 0 sends the list of addresses, and the others connect to each other. If anything does not fit, or a device does not
//! appear in time, all devices that are there get an error with the reason.
//!
//! With the list comes a random number for this run, which the others say to each other. A device of another run that connects to one of them
//! by mistake does not know it and is ignored. Device 0 cannot tell: a device of another system that comes to it stops the run.
//!
//! # Whoever started the devices
//! can keep a connection to each of them ([`Caller`], [`Talk`]), to give it inputs and to get results. The caller listens and makes a random
//! [`Key`], which it gives to its devices in another way. Whoever connects without the key is sent away.
//!
//! # Collectives
//! They are those that [`Transport`] makes of `send` and `recv`: the first device of the group receives the values of the others, one
//! after the other, and sends the result to all of them.
//! - **Order of summation:** `((x₀ + x₁) + x₂) + …`, in the order of the device numbers in the group. The sum is computed once,
//!   so all devices have the same bits.
//! - This is simple and not fast: the first device handles the data of the whole group.
//!
//! # Values
//! They travel as the bytes of their element type ([`Format::encode`]), so a cell of `bf16` takes 2 bytes. Nothing is rounded on the
//! way: to send a number that the type does not have is an error.
//!
//! # Why it does not deadlock
//! A device may have to wait until its message is taken, because a large one does not fit into the buffers of the socket.
//! Within a collective, the first device reads everything before it writes, and the others write before they read. Between
//! instructions, all devices keep one common order, so the argument of `moonlet_split` holds. No thread is needed.
//!
//! # When something goes wrong
//! - Every message carries the name of its instruction. If a device gets the message of another instruction, that is an error.
//! - A device that fails tells the others why ([`Transport::stop`]). One that dies closes its connections; whoever waits for
//!   it notices, names it, and tells the rest.
//! - **Not noticed:** a device that hangs without ending. The others wait for it, as they would for a long computation.
//! - Programs of different systems are found when the devices meet. A program in another order than its system is only found
//!   if a message shows it, and could make devices wait for each other; `moonlet_split::join` finds it before a run.

mod caller;
mod error;
mod frame;
mod meet;

pub use caller::{Caller, Closer, Key, Message, Talk};
pub use error::TcpError;
pub use meet::{join, Host, Run};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use frame::{Fault, Head, Kind};
use moonlet::InstrRef;
use moonlet_runtime::{Call, Format, Reason, Tensor, Transport};
use std::collections::BTreeMap;
use std::io::{ErrorKind, Read};
use std::net::{Shutdown, TcpStream};
use std::time::{Duration, Instant};

/// How long a device that stops waits for the others to take the message.
const GOODBYE: Duration = Duration::from_secs(1);

/// The connections of one device to all others. Made by [`Host::meet`] and [`join`].
pub struct Tcp {
    device: usize,
    peers: BTreeMap<usize, TcpStream>,
    /// Another device has stopped the run; its reason, to be passed on unchanged.
    heard: Option<String>,
}

impl Tcp {
    fn new(device: usize) -> Tcp {
        Tcp { device, peers: BTreeMap::new(), heard: None }
    }

    fn peer(&self, device: usize) -> Result<&TcpStream, TcpError> {
        self.peers.get(&device).ok_or(TcpError::NotConnected { device })
    }

    /// Sends the same message to one device after the other.
    fn give(&mut self, to: &[usize], id: &InstrRef, x: &Tensor, format: &Format) -> Result<(), TcpError> {
        if to.is_empty() {
            return Ok(());
        }
        let message = frame::filled(Kind::Data, &id.to_string(), format.size(x.shape()), |out| format.encode_into(x, out))?;
        to.iter().try_for_each(|d| self.hand(*d, id, &message))
    }

    fn hand(&mut self, to: usize, id: &InstrRef, message: &[u8]) -> Result<(), TcpError> {
        let stream = self.peer(to)?;
        // While this device writes here, the other one has nothing to say to it, unless it stops or is somewhere else
        let written = frame::write(stream, message, || if incoming(stream) { Err(Fault::Late) } else { Ok(()) });
        if written.is_ok() {
            return Ok(());
        }
        // a device that stops says why before it closes the connection
        let h = self.next(to, Some(Instant::now() + GOODBYE))?;
        Err(out_of_order(to, &h, id))
    }

    fn take(&mut self, from: usize, id: &InstrRef, shape: &[usize], format: &Format) -> Result<Tensor, TcpError> {
        let h = self.next(from, None)?;
        if h.kind != Kind::Data || h.label != id.to_string() {
            return Err(out_of_order(from, &h, id));
        }
        let size = format.size(shape);
        if h.body != size {
            return Err(TcpError::Length { device: from, found: h.body, expected: size });
        }
        let body = frame::bytes(self.peer(from)?, size, None).map_err(|f| gone(from, &f))?;
        Ok(format.decode(&body, shape)?)
    }

    /// The next message of a device. If the device has stopped, that is an error with its reason.
    fn next(&mut self, from: usize, deadline: Option<Instant>) -> Result<Head, TcpError> {
        let stream = self.peer(from)?;
        let h = frame::head(stream, deadline).map_err(|f| gone(from, &f))?;
        if h.kind == Kind::Stop {
            let reason = frame::text(stream, &h, deadline).map_err(|f| gone(from, &f))?;
            self.heard = Some(reason.clone());
            return Err(TcpError::Stopped { reason });
        }
        Ok(h)
    }
}

impl Transport for Tcp {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), Reason> {
        Ok(self.give(&call.group[1..2], call.id, x, &call.format)?)
    }

    fn send_all(&mut self, call: &Call, to: &[usize], x: &Tensor) -> Result<(), Reason> {
        Ok(self.give(to, call.id, x, &call.format)?)
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, Reason> {
        Ok(self.take(call.group[0], call.id, shape, &call.format)?)
    }

    fn stop(&mut self, why: &str) {
        let why = self.heard.take().unwrap_or_else(|| format!("device {}: {why}", self.device));
        let deadline = Instant::now() + GOODBYE;
        let peers = std::mem::take(&mut self.peers);
        for stream in peers.values() {
            refuse(stream, &why, deadline);
        }
        // Closing a connection with unread data in it would throw away the message on its way. So read until the others close it
        let mut open: Vec<&TcpStream> = peers.values().filter(|s| s.set_nonblocking(true).is_ok()).collect();
        while !open.is_empty() && Instant::now() < deadline {
            open.retain(|s| {
                let mut s: &TcpStream = s;
                match s.read(&mut [0; 1 << 16]) {
                    Ok(n) => n > 0,
                    Err(e) => matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
                }
            });
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Says that the run is over. Nothing can be done if that fails.
fn refuse(stream: &TcpStream, why: &str, deadline: Instant) {
    let late = || if Instant::now() < deadline { Ok(()) } else { Err(Fault::Late) };
    let _ = frame::write(stream, &frame::frame(Kind::Stop, "", why.as_bytes()), late);
    let _ = stream.shutdown(Shutdown::Write);
}

/// Whether there is something to read, or the connection was closed.
fn incoming(stream: &TcpStream) -> bool {
    stream.set_read_timeout(Some(Duration::from_millis(1))).is_ok() && stream.peek(&mut [0]).is_ok()
}

fn gone(device: usize, f: &Fault) -> TcpError {
    match f {
        Fault::Closed => TcpError::Closed { device },
        Fault::Late => TcpError::Late { device },
        Fault::Wrong(what) => TcpError::Unexpected { device, what },
    }
}

fn out_of_order(device: usize, h: &Head, here: &InstrRef) -> TcpError {
    TcpError::Order { device, theirs: h.label.clone(), here: here.clone().into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet::{BinaryName, InstrId, Name, ReduceOp};
    use std::io::Write;
    use std::net::TcpListener;

    /// Device 0 of four, and the other ends of its connections. Nobody is behind them, so a test sees the bytes themselves.
    fn first() -> (Tcp, Vec<TcpStream>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut net = Tcp::new(0);
        let ends = (1..4).map(|d| {
            net.peers.insert(d, TcpStream::connect(l.local_addr().unwrap()).unwrap());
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
