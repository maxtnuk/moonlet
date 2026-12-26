//! The times of every line over all runs, and how much of them is waiting.

use crate::error::Error;
use super::measure::{Lap, Times};
use moonlet_split::DeviceProgram;
use std::collections::{BTreeMap, HashMap};

/// How far the clocks of two devices may be apart, in nanoseconds, before the times are refused.
const SKEW: u64 = 20_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Does {
    ReadsFile,
    Computes,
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

/// What is known of a line, and does not change from run to run.
pub struct Timed {
    pub id: String,
    pub op: &'static str,
    pub does: Does,
    /// The devices that take part in the communication. Empty otherwise.
    pub group: Vec<usize>,
}

impl Lap {
    /// How long the device waited in this line, and for whom last.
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

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Together {
    /// How long the device communicated, over one link or several, waiting included.
    pub talks: u64,
    /// Of [`Self::talks`], how long it also computed or read files.
    pub hidden: u64,
    /// By how much the times of all lines together are more than the time in which any line ran.
    pub twice: u64,
}

impl Together {
    /// `lines` and `laps` are those of one device.
    ///
    /// ```text
    /// time  0         10        20
    /// e1    ██████████                  talks 20: from 5 to 25, two lines at once count once
    /// ar1        ████████████████████   hidden 15: from 5 to 10, and from 12 to 22
    /// sd1           ████████████        twice 27: 10 + 20 + 12 + 10, of which 25 have passed
    /// e2                ██████████
    /// ```
    pub fn of(lines: &[Timed], laps: &[Lap]) -> Together {
        let covered = |which: &dyn Fn(&Timed) -> bool| {
            let mut all: Vec<_> = lines.iter().zip(laps).filter(|(l, _)| which(l)).map(|(_, lap)| (lap.began, lap.ended)).collect();
            all.sort_unstable();
            let (mut sum, mut end) = (0, 0);
            for (a, b) in all {
                sum += b.max(end) - a.max(end);
                end = b.max(end);
            }
            sum
        };
        let (talks, computes, any) = (covered(&|l| !l.group.is_empty()), covered(&|l| l.group.is_empty()), covered(&|_| true));
        Together { talks, hidden: talks + computes - any, twice: laps.iter().map(|l| l.ended - l.began).sum::<u64>() - any }
    }
}

/// How the times of all runs are spread, in nanoseconds.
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

pub fn micros(ns: f64, digits: usize) -> String {
    format!("{:.digits$}", ns / 1000.0)
}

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
    /// The lines of the program on the device that wrote `self`.
    pub fn lines(&self, p: &DeviceProgram, device: usize) -> Result<Vec<Timed>, Error> {
        let files: Vec<_> = p.loads().into_iter().map(|r| r.step).collect();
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
    /// `lines` and `times` have an entry for each device.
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
    use test_case::test_case;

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

    /// A line that computes, two over different links, and one that computes after them.
    #[test_case([(0, 10), (10, 30), (30, 40), (40, 50)] => (30, 0, 0); "line by line")]
    #[test_case([(0, 10), (5, 25), (8, 20), (12, 22)] => (20, 15, 27); "all at once")]
    #[test_case([(0, 10), (2, 4), (5, 9), (12, 22)] => (6, 6, 6); "a gap that nobody uses")]
    fn what_runs_at_the_same_time(laps: [(u64, u64); 4]) -> (u64, u64, u64) {
        let line = |group: &[usize]| Timed { id: String::new(), op: "", does: Does::Computes, group: group.to_vec() };
        let t = Together::of(&[line(&[]), line(&[0, 1]), line(&[0, 2]), line(&[])], &laps.map(|(began, ended)| Lap { began, ended, made: true }));
        (t.talks, t.hidden, t.twice)
    }

    #[test]
    fn median_and_quartiles() {
        let s = Spread::of([5, 1, 3, 2, 4]);
        assert_eq!(s, Spread { median: 3.0, low: 2.0, high: 4.0, min: 1.0, max: 5.0 });
        assert_eq!(Spread::of([1, 2]).median, 1.5);
        assert_eq!(Spread::of([7]).high, 7.0);
    }
}
