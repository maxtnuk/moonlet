//! `moonlet time`: how long every instruction takes on every device.
//!
//! Every device repeats its program in one process ([`measure`]) and writes when each line began and ended. All devices are on
//! one computer, so these times can be compared, and [`waits`] uses that to tell waiting from moving.

use crate::compare::Inputs;
use crate::error::Error;
use crate::given::{folders, Given, Work};
use moonlet::ops::Kind;
use moonlet::{BinaryName, Instr, InstrId, InstrRef, Name, ReduceOp, Value};
use moonlet_cpu::Cpu;
use moonlet_device::{read_folder, Start, Tensor};
use moonlet_runtime::{last_uses, last_uses_inside, loads, Call, Format, Ready, Reason, Transport, Watch};
use moonlet_split::{carried, DeviceProgram, Machine};
use moonlet_utils::json::{list, or_null, text};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The options of a device that measures. Only this module gives them.
pub const TIMES: &str = "--times";
pub const REPEAT: &str = "--repeat";
/// How many runs are measured if nothing else is asked for.
pub const RUNS: usize = 10;

const TITLE: &str = "moonlet times (provisional)";
const WARNING: &str = "These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.";
/// How far the clocks of two devices may be apart, in nanoseconds, before the times are refused.
const SKEW: u64 = 20_000;

/// Turns the times of this process into nanoseconds since 1970, which mean the same in all processes of a computer.
struct Clock {
    wall: u64,
    at: Instant,
}

impl Clock {
    fn new() -> Clock {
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

/// When every line began and ended.
struct Laps {
    began: Instant,
    /// The line, and whether it made a value on this device.
    laps: Vec<(Instant, Instant, bool)>,
}

impl Watch for Laps {
    fn before(&mut self, _: usize) {
        self.began = Instant::now();
    }

    fn after(&mut self, _: usize, made: &[Tensor]) -> Result<(), Reason> {
        self.laps.push((self.began, Instant::now(), !made.is_empty()));
        Ok(())
    }
}

/// Is one device that runs its program once to warm up, then `repeat` times without and `repeat` times with a clock at every
/// line, in turns. `lines` is the length of the program. All devices begin every run together. Writes the times to `<times>/device<k>.txt`.
pub fn measure(ready: &Ready, net: &mut dyn Transport, (device, devices): (usize, usize), lines: usize, repeat: usize, times: &Path) -> Result<Vec<Tensor>, Reason> {
    let clock = Clock::new();
    let mut out = format!("{TITLE}\nmet {}\n", clock.read(Instant::now()));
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
    let mut results = ready.run(net)?;
    let mut runs = vec![];
    for k in 0..2 * repeat {
        // plain, watched, watched, plain, …: so neither is always the first
        let watched = k % 4 == 1 || k % 4 == 2;
        results.clear();
        let mut laps = Laps { began: Instant::now(), laps: Vec::with_capacity(if watched { lines } else { 0 }) };
        let began = together(net)?;
        results = if watched { ready.watched(net, &mut laps)? } else { ready.run(net)? };
        runs.push((watched, began, Instant::now(), laps.laps));
    }
    let memory = [before, memory("VmHWM:")].map(|m| m.map_or("-".to_string(), |b| b.to_string()));
    out += &format!("memory {}\nread {}\n", memory.join(" "), read_cost());
    for (watched, began, ended, laps) in runs {
        out += &format!("{} {} {}", if watched { "watched" } else { "plain" }, clock.read(began), clock.read(ended));
        laps.iter().for_each(|(a, b, made)| out += &format!(" {}:{}:{}", clock.read(*a), clock.read(*b), if *made { "made" } else { "gave" }));
        out.push('\n');
    }
    let write = std::fs::create_dir_all(times).and_then(|_| std::fs::write(file(times, device), out));
    write.map_err(Error::io(times))?;
    Ok(results)
}

fn file(times: &Path, device: usize) -> PathBuf {
    times.join(format!("device{device}.txt"))
}

/// Nanoseconds for one reading of the clock, rounded up.
fn read_cost() -> u64 {
    let n = 1000;
    let start = Instant::now();
    for _ in 0..n {
        std::hint::black_box(Instant::now());
    }
    (start.elapsed().as_nanos() as u64).div_ceil(n)
}

/// Memory of this process in bytes, now (`VmRSS:`) or at most until now (`VmHWM:`). `None` where the system does not say so like Linux.
fn memory(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib: u64 = status.lines().find_map(|l| l.strip_prefix(field))?.trim().strip_suffix(" kB")?.parse().ok()?;
    Some(kib * 1024)
}

/// One line in one run.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Lap {
    began: u64,
    ended: u64,
    made: bool,
}

/// What a device wrote.
#[derive(Debug, Default)]
struct Times {
    met: u64,
    /// Before the first run, and at most.
    memory: [Option<u64>; 2],
    read: u64,
    plain: Vec<(u64, u64)>,
    watched: Vec<(u64, u64, Vec<Lap>)>,
}

impl Times {
    fn parse(text: &str) -> Option<Times> {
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

/// What a device does in a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Does {
    ReadsFile,
    Computes,
    /// Takes part in a collective.
    Combines,
    Sends,
    Receives,
}

impl Does {
    fn name(self) -> &'static str {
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
struct Line {
    id: String,
    op: &'static str,
    does: Does,
    /// The devices that take part in the communication. Empty otherwise.
    group: Vec<usize>,
}

/// How long a device waited in a line of communication, and for whom it waited last.
///
/// `began` are the times at which the devices that it needs came to the same instruction, by device. Until the last of them is
/// there, the device waits; what is left of its time counts as moving data. A sender does not need the receiver if the message
/// fits into the buffers on the way, so it waited only if it was still sending when the last receiver came.
fn waits(lap: Lap, does: Does, began: impl Iterator<Item = (usize, u64)>) -> Result<(u64, Option<usize>), Error> {
    let Some((device, last)) = began.max_by_key(|b| b.1) else { return Ok((0, None)) };
    if last > lap.ended {
        if does == Does::Sends {
            return Ok((0, None));
        }
        if last - lap.ended > SKEW {
            return Err(Error::Clocks { device, late: last - lap.ended });
        }
    }
    let wait = last.min(lap.ended).saturating_sub(lap.began);
    Ok((wait, (wait > 0).then_some(device)))
}

/// Median, quartiles and extremes of some times in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Spread {
    median: f64,
    low: f64,
    high: f64,
    min: f64,
    max: f64,
}

impl Spread {
    /// `ns` is not empty.
    fn of(ns: impl IntoIterator<Item = u64>) -> Spread {
        let mut x: Vec<_> = ns.into_iter().map(|n| n as f64).collect();
        x.sort_by(f64::total_cmp);
        let at = |part: f64| {
            let k = part * (x.len() - 1) as f64;
            let (a, b) = (x[k.floor() as usize], x[k.ceil() as usize]);
            a + (b - a) * k.fract()
        };
        Spread { median: at(0.5), low: at(0.25), high: at(0.75), min: x[0], max: x[x.len() - 1] }
    }

    fn json(&self) -> String {
        let us = |ns| micros(ns, 3);
        format!("{{\"median\": {}, \"quartiles\": [{}, {}], \"min\": {}, \"max\": {}}}", us(self.median), us(self.low), us(self.high), us(self.min), us(self.max))
    }
}

/// Nanoseconds as a number of microseconds.
fn micros(ns: f64, digits: usize) -> String {
    format!("{:.digits$}", ns / 1000.0)
}

/// The times of one line over all runs.
struct Row<'a> {
    device: usize,
    line: &'a Line,
    time: Spread,
    wait: Spread,
    /// Without waiting: the work itself, or moving data.
    own: Spread,
    /// The device that came last most often, if this one waited in at least half of the runs.
    waits_for: Option<usize>,
}

fn lines(p: &DeviceProgram, device: usize, t: &Times) -> Result<Vec<Line>, Error> {
    let files: Vec<_> = loads(p).into_iter().map(|l| l.0).collect();
    let values = p.values();
    let line = |(k, s): (usize, &moonlet_split::Step)| {
        let group = p.members_with(s, device, &values)?.unwrap_or_default();
        let made = t.watched.iter().all(|w| w.2[k].made);
        let does = match (group.is_empty(), files.contains(&k) && s.placed.instr.bodies.is_empty()) {
            (true, true) => Does::ReadsFile,
            (true, false) => Does::Computes,
            _ if s.receives => Does::Receives,
            _ if made => Does::Combines,
            _ => Does::Sends,
        };
        Ok(Line { id: s.id().to_string(), op: s.placed.instr.op.mnemonic(), does, group })
    };
    p.steps.iter().enumerate().map(line).collect()
}

/// `lines` and `times` per device.
fn rows<'a>(lines: &'a [Vec<Line>], times: &[Times]) -> Result<Vec<Row<'a>>, Error> {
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
                let (w, last) = waits(laps[k], line.does, needs.iter().map(|(d, at)| (*d, times[*d].watched[run].2[*at].began))).map_err(|e| Error::Line { line: line.id.to_string(), error: e.into() })?;
                time.push(laps[k].ended - laps[k].began);
                wait.push(w);
                last.iter().for_each(|d| *late.entry(*d).or_default() += 1);
            }
            let often = late.values().sum::<usize>() * 2 >= time.len();
            rows.push(Row {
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

/// The most bytes of values that a device holds at once, and the line at which it does. Counted from the shapes: buffers for
/// messages and copies inside an instruction are not in it.
fn held(p: &DeviceProgram, device: usize) -> Result<(usize, String), Error> {
    let last = last_uses(p);
    let mut now = HashMap::new();
    let mut most = (0, String::new());
    for (k, s) in p.steps.iter().enumerate() {
        for out in s.placed.instr.outs() {
            if s.section != p.section || !p.machine.holds(&out.ty.owner, p.local(device)?)? {
                continue;
            }
            now.insert(&out.name, p.machine.local_shape(&out.ty)?.iter().product::<usize>() * 8);
        }
        let bytes = now.values().sum();
        if bytes > most.0 {
            most = (bytes, s.id().to_string());
        }
        let inside = held_inside(&s.placed.instr, &p.machine)?;
        if bytes + inside.0 > most.0 {
            most = (bytes + inside.0, inside.1);
        }
        now.retain(|v, _| last[v] > k);
    }
    Ok(most)
}

/// The most bytes that the values of one round of a loop have at once, and the line inside of it at which they do. They are the same in every round.
fn held_inside(i: &Instr, machine: &Machine) -> Result<(usize, String), Error> {
    let mut most = (0, String::new());
    let (Kind::Loop { rounds, .. }, Some(body)) = (i.op.kind(), i.bodies.first()) else { return Ok(most) };
    let (last, machine, carried) = (last_uses_inside(i), machine.in_round(&rounds.name, rounds.count, 0), carried(i));
    let bytes = |v: &Value| Ok::<_, Error>(machine.local_shape(&v.ty)?.iter().product::<usize>() * 8);
    let mut now = carried.iter().map(|v| Ok((&v.name, bytes(v)?))).collect::<Result<HashMap<_, _>, Error>>()?;
    for (k, p) in body.lines.iter().enumerate() {
        for out in p.instr.outs() {
            now.insert(&out.name, bytes(out)?);
        }
        let inner = held_inside(&p.instr, &machine)?;
        let sum = now.values().sum::<usize>() + inner.0;
        if sum > most.0 {
            most = (sum, if inner.0 > 0 { inner.1 } else { format!("{}:{}", p.binary, p.instr.id) });
        }
        now.retain(|v, _| last[v] > k);
    }
    Ok(most)
}

/// Measures a system and prints the times; the last line is JSON.
pub fn run(system: &str, inputs: &Inputs, repeat: usize) -> Result<(), Error> {
    let work = Work::new("time")?;
    let path = Path::new(system);
    let given = if path.is_dir() {
        Given::read(system, &read_folder(system)?, path)?
    } else {
        let text = std::fs::read_to_string(path).map_err(Error::io(system))?;
        Given::split(system, &text, &work.path("parts"))?
    };
    let folder = match inputs {
        Inputs::Folder(f) => f.clone(),
        Inputs::Seeds(s) => {
            given.random(s[0], &given.ids, &work.path("inputs"))?;
            work.path("inputs")
        }
    };
    let out = work.path("times");
    let more = [TIMES.to_string(), out.to_str().ok_or(Error::NotUnicode)?.to_string(), REPEAT.to_string(), repeat.to_string()];
    moonlet_device::output::say_imitated(&given.parts.devices);
    let start = Clock::new();
    given.parts.run_all_with(&given.dir, &folders(&folder, work.path("results")), &Cpu, |_| Start::Myself(more.to_vec()), |_| ())?;
    let devices = &given.parts.devices;
    let read = |device: usize| {
        let file = file(&out, device);
        let t = std::fs::read_to_string(&file).ok().and_then(|t| Times::parse(&t));
        let steps = devices[device].program.steps.len();
        t.filter(|t| t.plain.len() == repeat && t.watched.len() == repeat && t.watched.iter().all(|w| w.2.len() == steps)).ok_or(Error::NotComplete { file })
    };
    let times: Vec<_> = (0..devices.len()).map(read).collect::<Result<_, _>>()?;
    let lines: Vec<_> = devices.iter().enumerate().map(|(k, d)| lines(&d.program, k, &times[k])).collect::<Result<_, _>>()?;
    report(&given, &times, &rows(&lines, &times)?, start.wall, repeat)
}

fn report(given: &Given, times: &[Times], rows: &[Row], start: u64, repeat: usize) -> Result<(), Error> {
    // from the moment when the first device begins until the last one has finished
    let whole = |runs: &dyn Fn(&Times, usize) -> (u64, u64)| {
        Spread::of((0..repeat).map(|r| {
            let each = || times.iter().map(|t| runs(t, r));
            each().map(|x| x.1).max().unwrap_or(0) - each().map(|x| x.0).min().unwrap_or(0)
        }))
    };
    let (plain, watched) = (whole(&|t, r| t.plain[r]), whole(&|t, r| (t.watched[r].0, t.watched[r].1)));
    let met = times.iter().map(|t| t.met).max().unwrap_or(start).saturating_sub(start) as f64;
    println!("{WARNING}");
    println!("{} devices, {repeat} runs after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter", times.len());
    println!();
    let mut table = vec![["device", "instruction", "", "median", "middle half", "waiting", "own", "waits for"].map(str::to_string)];
    for r in rows {
        let half = format!("{}–{}", micros(r.time.low, 1), micros(r.time.high, 1));
        let late = r.waits_for.map_or(String::new(), |d| format!("device {d}"));
        let wait = if r.line.group.is_empty() { String::new() } else { micros(r.wait.median, 1) };
        let kind = if r.line.op == r.line.does.name() { r.line.op.to_string() } else { format!("{} ({})", r.line.op, r.line.does.name()) };
        table.push([r.device.to_string(), r.line.id.clone(), kind, micros(r.time.median, 1), half, wait, micros(r.own.median, 1), late]);
    }
    print(&table, 3);
    println!();

    let mut table = vec![["device", "all", "files", "compute", "waiting", "moving", "rest", "memory", "values"].map(str::to_string)];
    let mut per_device = vec![];
    for (device, t) in times.iter().enumerate() {
        let mine: Vec<_> = rows.iter().filter(|r| r.device == device).collect();
        let all = Spread::of(t.watched.iter().map(|w| w.1 - w.0));
        // medians of the lines, so the parts need not add up exactly
        let sum = |f: &dyn Fn(&Row) -> f64| mine.iter().map(|r| f(r)).sum::<f64>();
        let files = sum(&|r| if r.line.does == Does::ReadsFile { r.time.median } else { 0.0 });
        let compute = sum(&|r| if r.line.does == Does::Computes { r.time.median } else { 0.0 });
        let waiting = sum(&|r| r.wait.median);
        let moving = sum(&|r| if r.line.group.is_empty() { 0.0 } else { r.own.median });
        let rest = (all.median - files - compute - waiting - moving).max(0.0);
        let (bytes, at) = held(&given.parts.devices[device].program, device)?;
        let peak = t.memory[1].map_or("unknown".to_string(), size);
        let parts = [all.median, files, compute, waiting, moving, rest].map(|x| micros(x, 1));
        let [a, b, c, d, e, f] = parts;
        table.push([device.to_string(), a, b, c, d, e, f, peak, format!("{} at {at}", size(bytes as u64))]);
        let us = |x| micros(x, 3);
        per_device.push(format!(
            "{{\"device\": {device}, \"all_us\": {}, \"files_us\": {}, \"compute_us\": {}, \"waiting_us\": {}, \"moving_us\": {}, \"rest_us\": {}, \"process_bytes_before\": {}, \"process_bytes_peak\": {}, \"value_bytes_peak\": {bytes}, \"value_bytes_peak_at\": {}}}",
            all.json(), us(files), us(compute), us(waiting), us(moving), us(rest), or_null(t.memory[0]), or_null(t.memory[1]), text(&at)
        ));
    }
    print(&table, 1);
    println!("memory: the most that the process had, with the program itself; values: the most that the values of the program need at once");
    println!();

    let longest = rows.iter().filter(|r| r.line.does != Does::ReadsFile).max_by(|a, b| a.own.median.total_cmp(&b.own.median));
    if let Some(r) = longest {
        println!("longest without waiting and files: {} on device {}, {} µs", r.line.id, r.device, micros(r.own.median, 1));
    }
    let reads = times.iter().zip(&given.parts.devices).map(|(t, d)| t.read * 2 * d.program.steps.len() as u64).max().unwrap_or(0) as f64;
    println!("a whole run: {} µs ({}–{})", micros(watched.median, 1), micros(watched.low, 1), micros(watched.high, 1));
    println!(
        "  without clocks at the lines: {} µs ({}–{}); reading the clocks takes at most {} µs per device",
        micros(plain.median, 1), micros(plain.low, 1), micros(plain.high, 1), micros(reads, 1)
    );
    println!("not in it: {} µs to start the processes, to check the programs, and to connect", micros(met, 1));
    let row = |r: &Row| {
        format!(
            "{{\"device\": {}, \"instruction\": {}, \"op\": \"{}\", \"does\": \"{}\", \"time_us\": {}, \"waiting_us\": {}, \"own_us\": {}, \"waits_for\": {}}}",
            r.device, text(&r.line.id), r.line.op, r.line.does.name(), r.time.json(), r.wait.json(), r.own.json(), or_null(r.waits_for)
        )
    };
    println!(
        "{{\"warning\": {}, \"runs\": {repeat}, \"whole_us\": {}, \"whole_without_clocks_us\": {}, \"clock_reading_us\": {}, \"start_us\": {}, \"longest\": {}, \"devices\": {}, \"instructions\": {}}}",
        text(WARNING), watched.json(), plain.json(), micros(reads, 3), micros(met, 3),
        or_null(longest.map(|r| format!("{{\"device\": {}, \"instruction\": {}, \"own_us\": {}}}", r.device, text(&r.line.id), micros(r.own.median, 3)))),
        list(per_device), list(rows.iter().map(row))
    );
    Ok(())
}

/// Bytes for people: `2.0 KiB`.
fn size(bytes: u64) -> String {
    let (unit, name) = if bytes < 1 << 20 { (10, "KiB") } else { (20, "MiB") };
    format!("{:.1} {name}", bytes as f64 / (1u64 << unit) as f64)
}

/// Prints a table. The first `left` columns are aligned to the left, the others to the right, but for the last one.
fn print<const N: usize>(table: &[[String; N]], left: usize) {
    let width: Vec<_> = (0..N).map(|c| table.iter().map(|r| r[c].chars().count()).max().unwrap_or(0)).collect();
    for r in table {
        let cells: Vec<_> = r.iter().zip(&width).enumerate().map(|(c, (x, w))| if c < left || c + 1 == N { format!("{x:<w$}") } else { format!("{x:>w$}") }).collect();
        println!("{}", cells.join("  ").trim_end());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_ends_when_the_last_device_comes() {
        let lap = |began, ended| Lap { began, ended, made: true };
        let w = |lap, does, began: &[(usize, u64)]| waits(lap, does, began.iter().copied()).unwrap();
        assert_eq!(w(lap(100, 900), Does::Combines, &[(1, 50), (2, 700)]), (600, Some(2)));
        assert_eq!(w(lap(100, 900), Does::Combines, &[(1, 50), (2, 80)]), (0, None));
        assert_eq!(w(lap(100, 900), Does::Receives, &[(1, 300)]), (200, Some(1)));
        // the message was taken by the buffers before the receiver came
        assert_eq!(w(lap(100, 200), Does::Sends, &[(1, 90_000)]), (0, None));
        assert_eq!(w(lap(100, 900), Does::Sends, &[(1, 700)]), (600, Some(1)));
        assert_eq!(w(lap(100, 900), Does::Computes, &[]), (0, None));
        // nobody can receive before the other one has begun to send, but for what the clocks are off
        assert_eq!(w(lap(100, 900), Does::Receives, &[(1, 950)]), (800, Some(1)));
        assert!(waits(lap(100, 900), Does::Receives, [(1, 90_000)].into_iter()).unwrap_err().to_string().contains("the clocks of the devices disagree"));
    }

    #[test]
    fn both_results_of_a_line_take_memory() {
        let files = moonlet_split::split(include_str!("../../../examples/sort-top-k/systems/top-k-split-tok.system.moonlet")).unwrap();
        let program = DeviceProgram::parse("p0.prog", &files["p0.prog"]).unwrap();
        // the gathered values and the numbers, 8 × 2 each, and this device's 2 × 2 numbers
        assert_eq!(held(&program, 0).unwrap(), ((16 + 16 + 4) * 8, "nvswitch:ag2".to_string()));
    }

    #[test]
    fn median_and_quartiles() {
        let s = Spread::of([5, 1, 3, 2, 4]);
        assert_eq!(s, Spread { median: 3.0, low: 2.0, high: 4.0, min: 1.0, max: 5.0 });
        assert_eq!(Spread::of([1, 2]).median, 1.5);
        assert_eq!(Spread::of([7]).high, 7.0);
    }
}
