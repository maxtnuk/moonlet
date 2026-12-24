//! The files of a run folder: `split` makes them from the text of a system, and `join` checks that they give it again.

mod join;
mod split;

pub use join::{join, join_with};
pub use split::{split, split_with};

use crate::Error;
use std::collections::BTreeMap;
use std::fmt;

/// File name → text.
pub type Files = BTreeMap<String, String>;

/// Name of the copy of the original.
pub const SYSTEM: &str = "system.moonlet";
/// Name of the file that says which device runs which program.
pub const DEVICES: &str = "devices.txt";
/// Ending of the names of device programs.
pub const PROGRAM: &str = ".prog";

/// Fingerprint of the text of a system IR (64-bit FNV-1a), to notice files of different systems mixed by accident.
/// **It gives no security:** other texts with the same fingerprint are easy to make.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fingerprint(u64);

impl Fingerprint {
    /// The fingerprint of a text, or of other bytes.
    pub fn of(text: impl AsRef<[u8]>) -> Fingerprint {
        Fingerprint(text.as_ref().iter().fold(0xcbf29ce484222325, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3)))
    }
}

impl fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "fnv1a64:{:016x}", self.0)
    }
}

impl std::str::FromStr for Fingerprint {
    type Err = Error;
    fn from_str(s: &str) -> Result<Fingerprint, Error> {
        let hex = s.strip_prefix("fnv1a64:").and_then(|x| u64::from_str_radix(x, 16).ok());
        hex.map(Fingerprint).ok_or_else(|| Error::Fingerprint { text: s.to_string() })
    }
}
