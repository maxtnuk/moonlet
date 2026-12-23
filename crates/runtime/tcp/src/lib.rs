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

mod frame;
mod meet;

pub use meet::{join, Host, Run};

/// Runs the Rust example of the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

use frame::{Fault, Head, Kind};
use moonlet::InstrRef;
use moonlet_runtime::{Call, Format, Tensor, Transport};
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

    fn peer(&self, device: usize) -> Result<&TcpStream, String> {
        self.peers.get(&device).ok_or_else(|| format!("there is no connection to device {device}"))
    }

    fn give(&mut self, to: usize, id: &InstrRef, x: &Tensor, format: &Format) -> Result<(), String> {
        let message = frame::frame(Kind::Data, &id.to_string(), format.encode(x)?.into_iter());
        let stream = self.peer(to)?;
        // While this device writes here, the other one has nothing to say to it, unless it stops or is somewhere else
        let written = frame::write(stream, &message, || if incoming(stream) { Err(Fault::Late) } else { Ok(()) });
        if written.is_ok() {
            return Ok(());
        }
        // a device that stops says why before it closes the connection
        let h = self.next(to, Some(Instant::now() + GOODBYE))?;
        Err(out_of_order(to, &h, id))
    }

    fn take(&mut self, from: usize, id: &InstrRef, shape: &[usize], format: &Format) -> Result<Tensor, String> {
        let h = self.next(from, None)?;
        if h.kind != Kind::Data || h.label != id.to_string() {
            return Err(out_of_order(from, &h, id));
        }
        let size = format.size(shape);
        if h.body != size {
            return Err(format!("device {from} sent {} bytes instead of {size}", h.body));
        }
        let body = frame::bytes(self.peer(from)?, size, None).map_err(|f| gone(from, &f))?;
        Ok(format.decode(&body, shape)?)
    }

    /// The next message of a device. If the device has stopped, that is an error with its reason.
    fn next(&mut self, from: usize, deadline: Option<Instant>) -> Result<Head, String> {
        let stream = self.peer(from)?;
        let h = frame::head(stream, deadline).map_err(|f| gone(from, &f))?;
        if h.kind == Kind::Stop {
            let why = frame::text(stream, &h, deadline).map_err(|f| gone(from, &f))?;
            let e = format!("the run was stopped by {why}");
            self.heard = Some(why);
            return Err(e);
        }
        Ok(h)
    }
}

impl Transport for Tcp {
    fn send(&mut self, call: &Call, x: &Tensor) -> Result<(), String> {
        self.give(call.group[1], call.id, x, &call.format)
    }

    fn recv(&mut self, call: &Call, shape: &[usize]) -> Result<Tensor, String> {
        self.take(call.group[0], call.id, shape, &call.format)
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
    let _ = frame::write(stream, &frame::frame(Kind::Stop, "", why.bytes()), late);
    let _ = stream.shutdown(Shutdown::Write);
}

/// Whether there is something to read, or the connection was closed.
fn incoming(stream: &TcpStream) -> bool {
    stream.set_read_timeout(Some(Duration::from_millis(1))).is_ok() && stream.peek(&mut [0]).is_ok()
}

fn gone(device: usize, f: &Fault) -> String {
    match f {
        Fault::Closed => format!("device {device} closed its connection"),
        Fault::Late => format!("device {device} does not answer"),
        Fault::Wrong(e) => format!("device {device} sent something unexpected: {e}"),
    }
}

fn out_of_order(device: usize, h: &Head, here: &InstrRef) -> String {
    format!("device {device} sent its message for {} while this device is at {here}: the devices do not communicate in the same order", h.label)
}
