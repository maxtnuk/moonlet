//! What goes over a connection: a header, a label and a body.
//!
//! ```text
//! "MLT1"  kind u32  length of label u32  length of body u64  label  body        all numbers little-endian
//! ```

use crate::TcpError;
use moonlet::InstrRef;
use std::convert::Infallible;

pub(super) const MAGIC: [u8; 3] = *b"MLT";
pub(super) const VERSION: u8 = b'1';
/// The longest label or text that is accepted, so that a wrong length does not ask for a lot of memory.
pub(super) const TEXT: usize = 1 << 20;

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
    /// The run has ended somewhere else, for this reason.
    Over(String),
    /// The other side sent something that does not belong here.
    Wrong(&'static str),
}

impl Fault {
    /// The same, if the other side is this device.
    pub fn of(&self, device: usize) -> TcpError {
        match self {
            Fault::Closed => TcpError::Closed { device },
            Fault::Late => TcpError::Late { device },
            Fault::Over(reason) => TcpError::Stopped { reason: reason.clone() },
            Fault::Wrong(what) => TcpError::Unexpected { device, what },
        }
    }
}

/// A header and its label. The body has to be read next.
pub struct Head {
    pub kind: Kind,
    pub label: String,
    pub body: usize,
}

impl Head {
    /// The error if this comes from `device` while the instruction `here` waits for something else.
    pub fn out_of_order(&self, device: usize, here: &InstrRef) -> TcpError {
        TcpError::Order { device, theirs: self.label.clone(), here: here.clone().into() }
    }
}

impl Kind {
    pub(super) const ALL: [Kind; 5] = [Kind::Hello, Kind::Table, Kind::Data, Kind::Stop, Kind::Say];

    pub fn frame(self, label: &str, body: &[u8]) -> Vec<u8> {
        let Ok(f) = self.filled(label, body.len(), |f| {
            f.extend_from_slice(body);
            Ok::<_, Infallible>(())
        });
        f
    }

    /// A message whose body is appended by `body`. It should have `size` bytes, so that the message is made in one piece of memory.
    pub fn filled<E>(self, label: &str, size: usize, body: impl FnOnce(&mut Vec<u8>) -> Result<(), E>) -> Result<Vec<u8>, E> {
        let mut f = Vec::with_capacity(20 + label.len() + size);
        f.extend(MAGIC);
        f.push(VERSION);
        f.extend((self as u32).to_le_bytes());
        f.extend((label.len() as u32).to_le_bytes());
        f.extend([0; 8]);
        f.extend(label.bytes());
        let start = f.len();
        body(&mut f)?;
        let size = (f.len() - start) as u64;
        f[12..20].copy_from_slice(&size.to_le_bytes());
        Ok(f)
    }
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
        assert_eq!(Kind::Data.frame("é1", &[7, 8]), want);
        assert_eq!(Kind::Stop.frame("", &[]).len(), 20);
    }
}
