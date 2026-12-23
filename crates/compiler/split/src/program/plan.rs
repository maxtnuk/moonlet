//! The text of the run plan. **Provisional**, and read as strictly as that of a device program.

use super::lines::{form, Cursor};
use crate::Fingerprint;
use moonlet::{Coord, Digit, Name, ParseError};
use std::fmt::{self, Display};

const PLAN_TITLE: &str = "moonlet run plan (provisional)";

/// Which device runs which program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunPlan {
    pub source: Fingerprint,
    pub devices: Vec<PlanLine>,
}

/// `device 5 node:1 chip:1 runs p0`, or `device 2 cpu cpu:0 runs p1` in a system with named programs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanLine {
    pub device: usize,
    /// The kind of device. `None` if the programs of the system have no names, because then there is only one kind.
    pub kind: Option<Name>,
    /// Outermost level first.
    pub coords: Vec<Coord>,
    /// Name of the file without `.prog`.
    pub program: Name,
}

impl RunPlan {
    /// Reads the text of `run.plan`. `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<RunPlan, ParseError> {
        Cursor::read(file, text, |c| {
            c.exact(PLAN_TITLE)?;
            let source = c.fingerprint()?;
            let mut devices = vec![];
            while let Ok(line) = c.next() {
                devices.push(PlanLine::read(line).ok_or_else(|| form("expected 'device <number> [<kind>] <level>:<number> … runs <program>'"))?);
            }
            Ok(RunPlan { source, devices })
        })
    }
}

impl Display for RunPlan {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{PLAN_TITLE}\nsource {}\n", self.source)?;
        self.devices.iter().try_for_each(|d| writeln!(f, "{d}"))
    }
}

impl Display for PlanLine {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "device {}", self.device)?;
        self.kind.iter().try_for_each(|k| write!(f, " {k}"))?;
        self.coords.iter().try_for_each(|c| write!(f, " {c}"))?;
        write!(f, " runs {}", self.program)
    }
}

impl PlanLine {
    /// Reads what it is written as. `None` if it is not a line of a plan.
    fn read(line: &str) -> Option<PlanLine> {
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
        Some(PlanLine { device, kind: kind.flatten(), coords: left.map(coord).collect::<Option<_>>()?, program: Name::new(program)? })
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
        PlanLine::read(line).inspect(|l| assert_eq!(l.to_string(), line)).is_some()
    }
}
