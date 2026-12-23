//! What goes over a connection: a header, a label and a body.
//!
//! ```text
//! "MLT1"  kind u32  length of label u32  length of body u64  label  body        all numbers little-endian
//! ```

use std::convert::Infallible;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAGIC: [u8; 3] = *b"MLT";
const VERSION: u8 = b'1';
/// The longest label or text that is accepted, so that a wrong length does not ask for a lot of memory.
const TEXT: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// A device introduces itself.
    Hello = 1,
    /// Device 0 says where the others are.
    Table = 2,
    /// The label is the name of an instruction, the body a value.
    Data = 3,
    /// The sender cannot go on; the body says why.
    Stop = 4,
    /// Between a device and the program that started it: the label says what is asked for or answered.
    Say = 5,
}

/// Why reading or writing did not work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// The time limit passed.
    Late,
    /// The other side is gone.
    Closed,
    /// The other side sent something that does not belong here.
    Wrong(&'static str),
}

/// A header and its label. The body has to be read next.
pub struct Head {
    pub kind: Kind,
    pub label: String,
    pub body: usize,
}

pub fn frame(kind: Kind, label: &str, body: &[u8]) -> Vec<u8> {
    let Ok(f) = filled(kind, label, body.len(), |f| {
        f.extend_from_slice(body);
        Ok::<_, Infallible>(())
    });
    f
}

/// A message whose body is appended by `body`. It should have `size` bytes, so that the message is made in one piece of memory.
pub fn filled<E>(kind: Kind, label: &str, size: usize, body: impl FnOnce(&mut Vec<u8>) -> Result<(), E>) -> Result<Vec<u8>, E> {
    let mut f = Vec::with_capacity(20 + label.len() + size);
    f.extend(MAGIC);
    f.push(VERSION);
    f.extend((kind as u32).to_le_bytes());
    f.extend((label.len() as u32).to_le_bytes());
    f.extend([0; 8]);
    f.extend(label.bytes());
    let start = f.len();
    body(&mut f)?;
    let size = (f.len() - start) as u64;
    f[12..20].copy_from_slice(&size.to_le_bytes());
    Ok(f)
}

/// Without a deadline, waits as long as the other side is there.
pub fn head(stream: &TcpStream, deadline: Option<Instant>) -> Result<Head, Fault> {
    let h = bytes(stream, 20, deadline)?;
    if h[..3] != MAGIC {
        return Err(Fault::Wrong("it does not speak this protocol"));
    }
    if h[3] != VERSION {
        return Err(Fault::Wrong("it speaks another version of the protocol"));
    }
    let number = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().expect("4 bytes"));
    let kind = [Kind::Hello, Kind::Table, Kind::Data, Kind::Stop, Kind::Say].into_iter().find(|k| *k as u32 == number(4));
    let (Some(kind), label) = (kind, number(8) as usize) else { return Err(Fault::Wrong("unknown kind of message")) };
    if label > TEXT {
        return Err(Fault::Wrong("the label is too long"));
    }
    let label = String::from_utf8_lossy(&bytes(stream, label, deadline)?).into_owned();
    let body = u64::from_le_bytes(h[12..20].try_into().expect("8 bytes"));
    Ok(Head { kind, label, body: usize::try_from(body).unwrap_or(usize::MAX) })
}

/// Reads the body of a message that is a text.
pub fn text(stream: &TcpStream, head: &Head, deadline: Option<Instant>) -> Result<String, Fault> {
    if head.body > TEXT {
        return Err(Fault::Wrong("the text is too long"));
    }
    Ok(String::from_utf8_lossy(&bytes(stream, head.body, deadline)?).into_owned())
}

pub fn bytes(mut stream: &TcpStream, n: usize, deadline: Option<Instant>) -> Result<Vec<u8>, Fault> {
    let (mut b, mut have) = (vec![0; n], 0);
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
pub fn write(mut stream: &TcpStream, mut f: &[u8], mut blocked: impl FnMut() -> Result<(), Fault>) -> Result<(), Fault> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Devices with other versions of this program must be able to tell, so the bytes are fixed.
    #[test]
    fn the_bytes_of_a_message() {
        let mut want = b"MLT1".to_vec();
        want.extend([3, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        want.extend("é1".bytes()); // the length is that of the bytes
        want.extend([7, 8]);
        assert_eq!(frame(Kind::Data, "é1", &[7, 8]), want);
        assert_eq!(frame(Kind::Stop, "", &[]).len(), 20);
    }
}
