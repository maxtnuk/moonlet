//! What a device shows to the program that started it.

use crate::TcpError;
use std::fmt::{self, Debug, Display, Formatter};
use std::fs::File;
use std::io::Read;
use std::str::FromStr;

const RANDOM: &str = "/dev/urandom";

/// A secret, so that no other program of this computer can take the place of a device. Do not put it on a command line, which everybody can read.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Key([u8; 16]);

impl Key {
    /// From the random numbers of the operating system. An error where there is no `/dev/urandom`: nothing in the standard library
    /// promises numbers that nobody can guess.
    pub fn random() -> Result<Key, TcpError> {
        let mut key = [0; 16];
        File::open(RANDOM).and_then(|mut f| f.read_exact(&mut key)).map_err(|error| TcpError::Random { error })?;
        Ok(Key(key))
    }

    /// Looks at all bytes, so that the time does not say how many are right.
    pub(super) fn is(&self, text: &str) -> bool {
        text.parse::<Key>().is_ok_and(|k| k.0.iter().zip(self.0).fold(0, |all, (a, b)| all | (a ^ b)) == 0)
    }
}

impl Display for Key {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// Does not show the key, which is a secret.
impl Debug for Key {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("Key(…)")
    }
}

impl FromStr for Key {
    type Err = TcpError;

    fn from_str(s: &str) -> Result<Key, TcpError> {
        if s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(TcpError::Key);
        }
        let mut key = [0; 16];
        for (k, b) in key.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * k..2 * k + 2], 16).map_err(|_| TcpError::Key)?;
        }
        Ok(Key(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test]
    fn keys() {
        let (a, b) = (Key::random().unwrap(), Key::random().unwrap());
        assert!(a != b && a.0[..8] != a.0[8..]);
        let text = a.to_string();
        assert!(a.is(&text) && !b.is(&text));
        assert_eq!(format!("{a:?}"), "Key(…)");
        // the last digit counts, and so does every one before
        let other = if text.ends_with('0') { "1" } else { "0" };
        assert!(!a.is(&format!("{}{other}", &text[..31])));
    }

    #[test_case(""; "nothing")]
    #[test_case("0123456789abcdef0123456789abcde"; "too short")]
    #[test_case("0123456789abcdef0123456789abcdeg"; "no digit")]
    #[test_case("éééééééééééééééé"; "32 bytes that are no digits")]
    fn no_key(text: &str) {
        assert!(matches!(text.parse::<Key>(), Err(TcpError::Key)));
    }
}
