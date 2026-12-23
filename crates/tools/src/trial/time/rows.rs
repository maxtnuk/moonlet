//! The times of every line over all runs, and how much of them is waiting.

use crate::error::Error;
use super::measure::{Lap, Times};
use moonlet_runtime::loads;
use moonlet_split::DeviceProgram;
use std::collections::{BTreeMap, HashMap};

/// How far the clocks of two devices may be apart, in nanoseconds, before the times are refused.
const SKEW: u64 = 20_000;

/// What a device does in a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Does {
    ReadsFile,
    Computes,
    /// Takes part in a collective.
    Combines,
    Sends,
    Receives,
}

impl Does {
    pub fn name(self) -> &'static str {
        match self {
            Does::ReadsFile => "read file",
            Does::Computes => "compute",
            Does::Combines => "collective",
            Does::Sends => "send",
            Does::Receives => "receive",
        }
    }
}

/// One line of one device: what does not change from run to run.
pub struct Timed {
    pub id: String,
    pub op: &'static str,
    pub does: Does,
    /// The devices that take part in the communication. Empty otherwise.
    pub group: Vec<usize>,
}

impl Lap {
    /// How long a device waited in a line of communication, and for whom it waited last.
    ///
    /// `began` are the times at which the devices that it needs came to the same instruction, by device. Until the last of them is
    /// there, the device waits; what is left of its time counts as moving data. A sender does not need the receiver if the message
    /// fits into the buffers on the way, so it waited only if it was still sending when the last receiver came.
    fn waits(self, does: Does, began: impl Iterator<Item = (usize, u64)>) -> Result<(u64, Option<usize>), Error> {
        let Some((device, last)) = began.max_by_key(|b| b.1) else { return Ok((0, None)) };
        if last > self.ended {
            if does == Does::Sends {
                return Ok((0, None));
            }
            if last - self.ended > SKEW {
                return Err(Error::Clocks { device, late: last - self.ended });
            }
        }
        let wait = last.min(self.ended).saturating_sub(self.began);
        Ok((wait, (wait > 0).then_some(device)))
    }
}

/// Median, quartiles and extremes of some times in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    pub median: f64,
    pub low: f64,
    pub high: f64,
    min: f64,
    max: f64,
}

impl Spread {
    /// `ns` is not empty.
    pub fn of(ns: impl IntoIterator<Item = u64>) -> Spread {
        let mut x: Vec<_> = ns.into_iter().map(|n| n as f64).collect();
        x.sort_by(f64::total_cmp);
        let at = |part: f64| {
            let k = part * (x.len() - 1) as f64;
            let (a, b) = (x[k.floor() as usize], x[k.ceil() as usize]);
            a + (b - a) * k.fract()
        };
        Spread { median: at(0.5), low: at(0.25), high: at(0.75), min: x[0], max: x[x.len() - 1] }
    }

    pub fn json(&self) -> String {
        let us = |ns| micros(ns, 3);
        format!("{{\"median\": {}, \"quartiles\": [{}, {}], \"min\": {}, \"max\": {}}}", us(self.median), us(self.low), us(self.high), us(self.min), us(self.max))
    }
}

/// Nanoseconds as a number of microseconds.
pub fn micros(ns: f64, digits: usize) -> String {
    format!("{:.digits$}", ns / 1000.0)
}

/// The times of one line over all runs.
pub struct TimeRow<'a> {
    pub device: usize,
    pub line: &'a Timed,
    pub time: Spread,
    pub wait: Spread,
    /// Without waiting: the work itself, or moving data.
    pub own: Spread,
    /// The device that came last most often, if this one waited in at least half of the runs.
    pub waits_for: Option<usize>,
}

impl Times {
    /// The lines of the program `p` on the device that wrote this.
    pub fn lines(&self, p: &DeviceProgram, device: usize) -> Result<Vec<Timed>, Error> {
        let files: Vec<_> = loads(p).into_iter().map(|l| l.0).collect();
        let values = p.values();
        let line = |(k, s): (usize, &moonlet_split::Step)| {
            let group = p.members_with(s, device, &values)?.unwrap_or_default();
            let made = self.watched.iter().all(|w| w.2[k].made);
            let does = match (group.is_empty(), files.contains(&k) && s.placed.instr.bodies.is_empty()) {
                (true, true) => Does::ReadsFile,
                (true, false) => Does::Computes,
                _ if s.receives => Does::Receives,
                _ if made => Does::Combines,
                _ => Does::Sends,
            };
            Ok(Timed { id: s.id().to_string(), op: s.placed.instr.op.mnemonic(), does, group })
        };
        p.steps.iter().enumerate().map(line).collect()
    }
}

impl<'a> TimeRow<'a> {
    /// `lines` and `times` per device.
    pub fn all(lines: &'a [Vec<Timed>], times: &[Times]) -> Result<Vec<TimeRow<'a>>, Error> {
        let place: Vec<HashMap<&str, usize>> = lines.iter().map(|l| l.iter().enumerate().map(|(k, l)| (l.id.as_str(), k)).collect()).collect();
        let mut rows = vec![];
        for (device, own) in lines.iter().enumerate() {
            for (k, line) in own.iter().enumerate() {
                let needs: &[usize] = match line.does {
                    Does::ReadsFile | Does::Computes => &[],
                    Does::Combines => &line.group,
                    Does::Sends => &line.group[1..],
                    Does::Receives => &line.group[..1],
                };
                let needs: Vec<_> = needs.iter().filter(|d| **d != device).map(|d| place[*d].get(line.id.as_str()).map(|at| (*d, *at)).ok_or_else(|| Error::NoLine { device: *d, line: line.id.to_string() })).collect::<Result<_, _>>()?;
                let (mut time, mut wait, mut late) = (vec![], vec![], BTreeMap::<usize, usize>::new());
                for (run, (_, _, laps)) in times[device].watched.iter().enumerate() {
                    let (w, last) = laps[k].waits(line.does, needs.iter().map(|(d, at)| (*d, times[*d].watched[run].2[*at].began))).map_err(|e| Error::Line { line: line.id.to_string(), error: e.into() })?;
                    time.push(laps[k].ended - laps[k].began);
                    wait.push(w);
                    last.iter().for_each(|d| *late.entry(*d).or_default() += 1);
                }
                let often = late.values().sum::<usize>() * 2 >= time.len();
                rows.push(TimeRow {
                    device,
                    line,
                    own: Spread::of(time.iter().zip(&wait).map(|(t, w)| t - w)),
                    time: Spread::of(time),
                    wait: Spread::of(wait),
                    waits_for: late.iter().max_by_key(|l| l.1).filter(|_| often).map(|l| *l.0),
                });
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_ends_when_the_last_device_comes() {
        let lap = |began, ended| Lap { began, ended, made: true };
        let w = |lap: Lap, does, began: &[(usize, u64)]| lap.waits(does, began.iter().copied()).unwrap();
        assert_eq!(w(lap(100, 900), Does::Combines, &[(1, 50), (2, 700)]), (600, Some(2)));
        assert_eq!(w(lap(100, 900), Does::Combines, &[(1, 50), (2, 80)]), (0, None));
        assert_eq!(w(lap(100, 900), Does::Receives, &[(1, 300)]), (200, Some(1)));
        // the message was taken by the buffers before the receiver came
        assert_eq!(w(lap(100, 200), Does::Sends, &[(1, 90_000)]), (0, None));
        assert_eq!(w(lap(100, 900), Does::Sends, &[(1, 700)]), (600, Some(1)));
        assert_eq!(w(lap(100, 900), Does::Computes, &[]), (0, None));
        // nobody can receive before the other one has begun to send, but for what the clocks are off
        assert_eq!(w(lap(100, 900), Does::Receives, &[(1, 950)]), (800, Some(1)));
        assert!(lap(100, 900).waits(Does::Receives, [(1, 90_000)].into_iter()).unwrap_err().to_string().contains("the clocks of the devices disagree"));
    }

    #[test]
    fn median_and_quartiles() {
        let s = Spread::of([5, 1, 3, 2, 4]);
        assert_eq!(s, Spread { median: 3.0, low: 2.0, high: 4.0, min: 1.0, max: 5.0 });
        assert_eq!(Spread::of([1, 2]).median, 1.5);
        assert_eq!(Spread::of([7]).high, 7.0);
    }
}
