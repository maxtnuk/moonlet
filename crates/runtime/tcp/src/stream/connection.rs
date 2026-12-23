//! One connection.

use super::message::{Fault, Head, Kind, MAGIC, TEXT, VERSION};
use super::local;
use crate::TcpError;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

/// A connection over which messages go, in both directions.
pub struct Stream(TcpStream);

impl Stream {
    /// Small messages leave at once, and reading waits.
    pub(super) fn accepted(stream: TcpStream) -> std::io::Result<Stream> {
        stream.set_nonblocking(false).and_then(|_| stream.set_nodelay(true)).map(|_| Stream(stream))
    }

    /// Tries until somebody listens there. `None` at the deadline.
    pub fn connect(at: SocketAddr, deadline: Instant) -> Result<Option<Stream>, TcpError> {
        let at = local(at)?;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            // If nobody listens at a port, a connection to it can end up connected to itself; that is not the other device
            let real = |s: &TcpStream| matches!((s.local_addr(), s.peer_addr()), (Ok(a), Ok(b)) if a != b);
            if let Some(s) = TcpStream::connect_timeout(&at, left).ok().filter(real) {
                return Ok(s.set_nodelay(true).ok().map(|_| Stream(s)));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Without a deadline, waits as long as the other side is there.
    pub fn head(&self, deadline: Option<Instant>) -> Result<Head, Fault> {
        let h = self.bytes(20, deadline)?;
        if h[..3] != MAGIC {
            return Err(Fault::Wrong("it does not speak this protocol"));
        }
        if h[3] != VERSION {
            return Err(Fault::Wrong("it speaks another version of the protocol"));
        }
        let number = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().expect("4 bytes"));
        let kind = Kind::ALL.into_iter().find(|k| *k as u32 == number(4));
        let (Some(kind), label) = (kind, number(8) as usize) else { return Err(Fault::Wrong("unknown kind of message")) };
        if label > TEXT {
            return Err(Fault::Wrong("the label is too long"));
        }
        let label = String::from_utf8_lossy(&self.bytes(label, deadline)?).into_owned();
        let body = u64::from_le_bytes(h[12..20].try_into().expect("8 bytes"));
        Ok(Head { kind, label, body: usize::try_from(body).unwrap_or(usize::MAX) })
    }

    /// Reads the body of a message that is a text.
    pub fn text(&self, head: &Head, deadline: Option<Instant>) -> Result<String, Fault> {
        if head.body > TEXT {
            return Err(Fault::Wrong("the text is too long"));
        }
        Ok(String::from_utf8_lossy(&self.bytes(head.body, deadline)?).into_owned())
    }

    pub fn bytes(&self, n: usize, deadline: Option<Instant>) -> Result<Vec<u8>, Fault> {
        let (mut stream, mut b, mut have) = (&self.0, vec![0; n], 0);
        while have < n {
            let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            if left == Some(Duration::ZERO) {
                return Err(Fault::Late);
            }
            stream.set_read_timeout(left).map_err(|_| Fault::Closed)?;
            match stream.read(&mut b[have..]) {
                Ok(0) => return Err(Fault::Closed),
                Ok(k) => have += k,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
                Err(_) => return Err(Fault::Closed),
            }
        }
        Ok(b)
    }

    /// Writes all of `f`. Whenever the other side has not taken anything for a while, asks `blocked` whether to go on.
    pub fn write(&self, mut f: &[u8], mut blocked: impl FnMut() -> Result<(), Fault>) -> Result<(), Fault> {
        let mut stream = &self.0;
        stream.set_write_timeout(Some(Duration::from_millis(50))).map_err(|_| Fault::Closed)?;
        while !f.is_empty() {
            match stream.write(f) {
                Ok(0) => return Err(Fault::Closed),
                Ok(k) => f = &f[k..],
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => blocked()?,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => return Err(Fault::Closed),
            }
        }
        Ok(())
    }

    /// Writes a message with a text and without a label.
    pub fn say(&self, kind: Kind, text: &str, deadline: Instant) -> Result<(), Fault> {
        self.write(&kind.frame("", text.as_bytes()), || if Instant::now() < deadline { Ok(()) } else { Err(Fault::Late) })
    }

    /// Says that the run is over. Nothing can be done if that fails.
    pub fn refuse(&self, why: &str, deadline: Instant) {
        let _ = self.say(Kind::Stop, why, deadline);
        let _ = self.0.shutdown(Shutdown::Write);
    }

    /// Whether there is something to read, or the connection was closed.
    pub fn incoming(&self) -> bool {
        self.0.set_read_timeout(Some(Duration::from_millis(1))).is_ok() && self.0.peek(&mut [0]).is_ok()
    }

    /// Throws away what the others still send, until they close all these connections. To close one with unread data in it would throw away
    /// a message on its way to them.
    pub fn drain<'a>(all: impl IntoIterator<Item = &'a Stream>, deadline: Instant) {
        let mut open: Vec<&TcpStream> = all.into_iter().map(|s| &s.0).filter(|s| s.set_nonblocking(true).is_ok()).collect();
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

    /// The same connection for another thread.
    pub fn again(&self) -> Result<Stream, TcpError> {
        Ok(Stream(self.0.try_clone()?))
    }

    /// Ends the connection for both sides.
    pub fn close(&self) {
        // an error means that it is closed already
        let _ = self.0.shutdown(Shutdown::Both);
    }

    /// For tests that look at the bytes, or at who is at the other end.
    #[cfg(test)]
    pub fn raw(&self) -> &TcpStream {
        &self.0
    }
}
