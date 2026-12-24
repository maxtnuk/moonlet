//! The text of `devices.txt`, which says which device runs which program. **Provisional**, and read as strictly as that of a device program.

use super::lines::{form, Cursor};
use crate::Fingerprint;
use moonlet::{Coord, Digit, Name, ParseError};
use std::fmt::{self, Display};

const TITLE: &str = "moonlet devices (provisional)";

/// Which device runs which program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceList {
    pub source: Fingerprint,
    pub devices: Vec<DeviceLine>,
}

/// `device 5 node:1 chip:1 runs p0`, or `device 2 cpu cpu:0 runs p1` in a system with named programs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLine {
    pub device: usize,
    /// The kind of device. `None` if the programs of the system have no names, because then there is only one kind.
    pub kind: Option<Name>,
    /// Outermost level first.
    pub coords: Vec<Coord>,
    /// Name of the file without `.prog`.
    pub program: Name,
}

impl DeviceList {
    /// Reads the text of `devices.txt`. `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<DeviceList, ParseError> {
        Cursor::read(file, text, |c| {
            c.exact(TITLE)?;
            let source = c.fingerprint()?;
            let mut devices = vec![];
            while let Ok(line) = c.next() {
                devices.push(DeviceLine::read(line).ok_or_else(|| form("expected 'device <number> [<kind>] <level>:<number> … runs <program>'"))?);
            }
            Ok(DeviceList { source, devices })
        })
    }
}

impl Display for DeviceList {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{TITLE}\nsource {}\n", self.source)?;
        self.devices.iter().try_for_each(|d| writeln!(f, "{d}"))
    }
}

impl Display for DeviceLine {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "device {}", self.device)?;
        self.kind.iter().try_for_each(|k| write!(f, " {k}"))?;
        self.coords.iter().try_for_each(|c| write!(f, " {c}"))?;
        write!(f, " runs {}", self.program)
    }
}

impl DeviceLine {
    /// Reads what it is written as. `None` if it is not such a line.
    fn read(line: &str) -> Option<DeviceLine> {
        let (left, program) = line.strip_prefix("device ")?.split_once(" runs ")?;
        let mut left = left.split(' ').peekable();
        let device = left.next()?.parse().ok()?;
        let kind = left.next_if(|w| !w.contains(':')).map(Name::new);
        if kind == Some(None) {
            return None;
        }
        let coord = |c: &str| {
            let (level, index) = c.split_once(':')?;
            Some(Coord { digit: Digit { level: Name::new(level)?, part: None }, index: index.parse().ok()? })
        };
        Some(DeviceLine { device, kind: kind.flatten(), coords: left.map(coord).collect::<Option<_>>()?, program: Name::new(program)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("device 5 node:1 chip:1 runs p0" => true; "with coordinates")]
    #[test_case("device 2 cpu cpu:0 runs p1" => true; "with a kind")]
    #[test_case("device 0 runs p0" => true; "without either")]
    #[test_case("device x node:1 runs p0" => false; "the device is not a number")]
    #[test_case("device 5 node:x runs p0" => false; "a coordinate is not a number")]
    #[test_case("device 5 node:1 cpu runs p0" => false; "the kind is not the first")]
    #[test_case("device 5 (x) runs p0" => false; "the kind is not a name")]
    #[test_case("device 5 node:1" => false; "without a program")]
    fn lines(line: &str) -> bool {
        DeviceLine::read(line).inspect(|l| assert_eq!(l.to_string(), line)).is_some()
    }
}
