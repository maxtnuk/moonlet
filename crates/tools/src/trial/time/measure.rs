//! One device that measures, and the file that it writes.

use crate::error::Error;
use moonlet::{BinaryName, InstrId, InstrRef, Name, ReduceOp};
use moonlet_device::Tensor;
use moonlet_runtime::{Call, Format, Ready, Reason, Transport, Watch};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The option of a device that measures. After it comes the folder for the times.
pub const MEASURE: &str = "--measure";
/// The option for the number of runs, which people can give too.
pub const REPEAT: &str = "--repeat";
const TITLE: &str = "moonlet times (provisional)";

/// Turns the times of this process into nanoseconds since 1970, which mean the same in all processes of a computer.
pub struct Clock {
    pub wall: u64,
    at: Instant,
}

impl Clock {
    pub fn new() -> Clock {
        // the process can be interrupted between the two readings, so take the pair that was read fastest
        let pair = |_| {
            let (before, wall, after) = (Instant::now(), SystemTime::now(), Instant::now());
            (after - before, wall, before)
        };
        let (_, wall, at) = (0..32).map(pair).min_by_key(|p| p.0).expect("there are pairs");
        Clock { wall: wall.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64), at }
    }

    fn read(&self, t: Instant) -> u64 {
        self.wall + (t - self.at).as_nanos() as u64
    }
}

struct Laps {
    /// When every line began and ended, and whether it made a value on this device. Lines need not end in the order in which they began.
    laps: Vec<(Instant, Instant, bool)>,
}

impl Watch for Laps {
    fn before(&mut self, line: usize) {
        self.laps[line].0 = Instant::now();
    }

    fn after(&mut self, line: usize, made: &[Tensor]) -> Result<(), Reason> {
        let lap = &mut self.laps[line];
        (lap.1, lap.2) = (Instant::now(), !made.is_empty());
        Ok(())
    }
}

struct Run {
    watched: bool,
    began: Instant,
    ended: Instant,
    laps: Vec<(Instant, Instant, bool)>,
}

/// One run to warm up, then `repeat` times without and `repeat` times with a clock at every line, in turns. `lines` is the length of the
/// program, and whether it computes while it communicates. All devices begin every run together. The times go to `<times>/device<k>.txt`.
pub fn measure(ready: &Ready, net: &mut dyn Transport, (device, devices): (usize, usize), (lines, overlap): (usize, bool), repeat: usize, times: &Path) -> Result<Vec<Tensor>, Reason> {
    let clock = Clock::new();
    let met = Instant::now();
    let before = memory("VmRSS:");
    let start = InstrRef { section: None, binary: BinaryName::new("time").expect("a name"), id: InstrId { name: Name::new("start").expect("a name"), layer: None } };
    let all: Vec<_> = (0..devices).collect();
    let together = |net: &mut dyn Transport| {
        if devices > 1 {
            let call = Call { id: &start, group: &all, device, format: Format::f64() };
            net.all_reduce(&call, ReduceOp::Sum, &Tensor::full(vec![1], 0.0)).inspect_err(|why| net.stop(&why.to_string()))?;
        }
        Ok::<_, Reason>(Instant::now())
    };
    together(net)?;
    let lanes = if overlap { Some(ready.lanes(net)?) } else { None };
    let run = |net: &mut dyn Transport, laps: Option<&mut Laps>| match (&lanes, laps) {
        (None, None) => ready.run(net),
        (None, Some(laps)) => ready.watched(net, laps),
        (Some(lanes), None) => ready.overlapped(net, lanes, &mut ()),
        (Some(lanes), Some(laps)) => ready.overlapped(net, lanes, laps),
    };
    let mut results = run(net, None)?;
    let mut runs = vec![];
    for k in 0..2 * repeat {
        // plain, watched, watched, plain, …: so neither is always the first
        let watched = k % 4 == 1 || k % 4 == 2;
        results.clear();
        let mut laps = Laps { laps: vec![(Instant::now(), Instant::now(), false); if watched { lines } else { 0 }] };
        let began = together(net)?;
        results = run(net, watched.then_some(&mut laps))?;
        runs.push(Run { watched, began, ended: Instant::now(), laps: laps.laps });
    }
    let out = written(&clock, met, [before, memory("VmHWM:")], &runs);
    let write = std::fs::create_dir_all(times).and_then(|_| std::fs::write(file(times, device), out));
    write.map_err(Error::io(times))?;
    Ok(results)
}

/// The file with the times, as [`Times::parse`] reads it.
fn written(clock: &Clock, met: Instant, memory: [Option<u64>; 2], runs: &[Run]) -> String {
    let memory = memory.map(|m| m.map_or("-".to_string(), |b| b.to_string()));
    let mut out = format!("{TITLE}\nmet {}\nmemory {}\nread {}\n", clock.read(met), memory.join(" "), read_cost());
    for Run { watched, began, ended, laps } in runs {
        out += &format!("{} {} {}", if *watched { "watched" } else { "plain" }, clock.read(*began), clock.read(*ended));
        laps.iter().for_each(|(a, b, made)| out += &format!(" {}:{}:{}", clock.read(*a), clock.read(*b), if *made { "made" } else { "gave" }));
        out.push('\n');
    }
    out
}

pub fn file(times: &Path, device: usize) -> PathBuf {
    times.join(format!("device{device}.txt"))
}

/// The time for one reading of the clock, in nanoseconds, rounded up.
fn read_cost() -> u64 {
    let n = 1000;
    let start = Instant::now();
    for _ in 0..n {
        std::hint::black_box(Instant::now());
    }
    (start.elapsed().as_nanos() as u64).div_ceil(n)
}

/// The memory of this process in bytes, now (`VmRSS:`) or at most until now (`VmHWM:`). `None` where the system does not say so like Linux.
fn memory(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib: u64 = status.lines().find_map(|l| l.strip_prefix(field))?.trim().strip_suffix(" kB")?.parse().ok()?;
    Some(kib * 1024)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lap {
    pub began: u64,
    pub ended: u64,
    pub made: bool,
}

#[derive(Debug, Default)]
pub struct Times {
    pub met: u64,
    /// The bytes of the process before the first run, and the most that it had.
    pub memory: [Option<u64>; 2],
    pub read: u64,
    pub plain: Vec<(u64, u64)>,
    pub watched: Vec<(u64, u64, Vec<Lap>)>,
}

impl Times {
    pub fn parse(text: &str) -> Option<Times> {
        let mut lines = text.lines();
        let mut t = Times::default();
        if lines.next() != Some(TITLE) {
            return None;
        }
        for line in lines {
            let mut words = line.split(' ');
            let key = words.next()?;
            let mut number = || words.next()?.parse::<u64>().ok();
            match key {
                "met" => t.met = number()?,
                "read" => t.read = number()?,
                "memory" => t.memory = [number(), number()],
                "plain" => t.plain.push((number()?, number()?)),
                "watched" => {
                    let (began, ended) = (number()?, number()?);
                    let lap = |w: &str| {
                        let mut w = w.split(':');
                        Some(Lap { began: w.next()?.parse().ok()?, ended: w.next()?.parse().ok()?, made: w.next()? == "made" })
                    };
                    t.watched.push((began, ended, words.map(lap).collect::<Option<_>>()?));
                }
                _ => return None,
            }
        }
        Some(t)
    }
}
