//! One connection.

use super::message::{Fault, Head, Kind, MAGIC, TEXT, VERSION};
use super::local;
use crate::TcpError;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

/// A connection over which messages go, in both directions.
pub struct Stream {
    tcp: TcpStream,
    /// Is asked from time to time while this side waits.
    look: Option<Look>,
}

/// Whether to go on waiting.
type Look = Box<dyn Fn() -> Result<(), Fault> + Send + Sync>;

/// How often somebody who waits looks around.
const PATIENCE: Duration = Duration::from_millis(50);

impl Stream {
    fn of(tcp: TcpStream) -> Stream {
        Stream { tcp, look: None }
    }

    /// Whenever this side has waited for a while, `look` says whether to go on.
    pub fn looking(self, look: impl Fn() -> Result<(), Fault> + Send + Sync + 'static) -> Stream {
        Stream { look: Some(Box::new(look)), ..self }
    }

    fn look(&self) -> Result<(), Fault> {
        self.look.as_ref().map_or(Ok(()), |look| look())
    }

    /// The address of this side.
    pub fn here(&self) -> std::io::Result<IpAddr> {
        Ok(self.tcp.local_addr()?.ip())
    }

    /// Small messages leave at once, and reading waits.
    pub(super) fn accepted(stream: TcpStream) -> std::io::Result<Stream> {
        stream.set_nonblocking(false).and_then(|_| stream.set_nodelay(true)).map(|_| Stream::of(stream))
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
                return Ok(s.set_nodelay(true).ok().map(|_| Stream::of(s)));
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
        let (mut stream, mut b, mut have) = (&self.tcp, vec![0; n], 0);
        while have < n {
            let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            if left == Some(Duration::ZERO) {
                return Err(Fault::Late);
            }
            let left = if self.look.is_some() { Some(left.map_or(PATIENCE, |l| l.min(PATIENCE))) } else { left };
            stream.set_read_timeout(left).map_err(|_| Fault::Closed)?;
            match stream.read(&mut b[have..]) {
                Ok(0) => return Err(Fault::Closed),
                Ok(k) => have += k,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => self.look()?,
                Err(_) => return Err(Fault::Closed),
            }
        }
        Ok(b)
    }

    /// Writes all of `f`. Whenever the other side has not taken anything for a while, asks `blocked` whether to go on.
    pub fn write(&self, mut f: &[u8], mut blocked: impl FnMut() -> Result<(), Fault>) -> Result<(), Fault> {
        let mut stream = &self.tcp;
        stream.set_write_timeout(Some(PATIENCE)).map_err(|_| Fault::Closed)?;
        while !f.is_empty() {
            match stream.write(f) {
                Ok(0) => return Err(Fault::Closed),
                Ok(k) => f = &f[k..],
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => self.look().and_then(|()| blocked())?,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(_) => return Err(Fault::Closed),
            }
        }
        Ok(())
    }

    /// Writes a message with a text and without a label.
    pub fn say(&self, kind: Kind, text: &str, deadline: Instant) -> Result<(), Fault> {
        self.put(&kind.frame("", text.as_bytes()), deadline)
    }

    /// Writes a text with a label.
    pub fn tell(&self, label: &str, text: &str, deadline: Instant) -> Result<(), Fault> {
        self.put(&Kind::Say.frame(label, text.as_bytes()), deadline)
    }

    fn put(&self, message: &[u8], deadline: Instant) -> Result<(), Fault> {
        self.write(message, || if Instant::now() < deadline { Ok(()) } else { Err(Fault::Late) })
    }

    /// Says that the run is over. Nothing can be done if that fails.
    pub fn refuse(&self, why: &str, deadline: Instant) {
        let _ = self.say(Kind::Stop, why, deadline);
        let _ = self.tcp.shutdown(Shutdown::Write);
    }

    /// Whether there is something to read, or the connection was closed.
    pub fn incoming(&self) -> bool {
        self.tcp.set_read_timeout(Some(Duration::from_millis(1))).is_ok() && self.tcp.peek(&mut [0]).is_ok()
    }

    /// Whether the other side has closed the connection, and everything that it sent was read.
    pub fn ended(&self) -> bool {
        self.tcp.set_read_timeout(Some(Duration::from_millis(1))).is_ok() && matches!(self.tcp.peek(&mut [0]), Ok(0))
    }

    /// The reason of the other side, if the next message says that the run is over. Any other message stays unread.
    pub fn stopped(&self) -> Option<String> {
        let mut h = [0; 8];
        let stops = self.incoming() && self.tcp.peek(&mut h).is_ok_and(|n| n == 8) && h[..3] == MAGIC && h[4..] == (Kind::Stop as u32).to_le_bytes();
        let soon = Some(Instant::now() + Duration::from_secs(1));
        if stops { self.head(soon).and_then(|h| self.text(&h, soon)).ok() } else { None }
    }

    /// Throws away what the others still send, until they close all these connections. To close one with unread data in it would throw away
    /// a message on its way to them.
    pub fn drain<'a>(all: impl IntoIterator<Item = &'a Stream>, deadline: Instant) {
        let mut open: Vec<&TcpStream> = all.into_iter().map(|s| &s.tcp).filter(|s| s.set_nonblocking(true).is_ok()).collect();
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
        Ok(Stream::of(self.tcp.try_clone()?))
    }

    /// Ends the connection for both sides.
    pub fn close(&self) {
        // an error means that it is closed already
        let _ = self.tcp.shutdown(Shutdown::Both);
    }

    /// For tests that look at the bytes, or at who is at the other end.
    #[cfg(test)]
    pub fn raw(&self) -> &TcpStream {
        &self.tcp
    }
}
