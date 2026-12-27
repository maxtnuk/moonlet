//! What `moonlet run --times` prints: a table of the lines, one of the devices, a few sums, or with `--json` all of it as JSON.

use super::held::held;
use super::measure::Times;
use super::rows::{micros, Does, Spread, TimeRow};
use crate::error::Error;
use crate::say::{say, Say};
use crate::trial::Given;
use moonlet::counted;
use moonlet_utils::json::{list, or_null, text};

const WARNING: &str = "These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.";

pub struct Report<'a> {
    pub given: &'a Given,
    pub times: &'a [Times],
    pub rows: &'a [TimeRow<'a>],
    /// For every device the medians of what [`Together`](super::rows::Together) says of a run, in the order of its fields.
    pub together: &'a [[f64; 3]],
    pub start: u64,
    pub repeat: usize,
    pub overlap: bool,
    pub say: Say,
}

/// The medians of the lines of a device, so the parts need not add up exactly to `all`.
struct Parts {
    all: Spread,
    files: f64,
    compute: f64,
    waiting: f64,
    moving: f64,
    rest: f64,
    values: (usize, String),
}

/// What is printed below the tables, all in nanoseconds.
struct Sums {
    watched: Spread,
    plain: Spread,
    reads: f64,
    met: f64,
}

impl Report<'_> {
    pub fn print(&self) -> Result<(), Error> {
        say!(self.say, "{WARNING}");
        say!(self.say, "{}, {} after one to warm up; all times in µs; middle half: the runs without the fastest and the slowest quarter", counted(self.times.len(), "device"), counted(self.repeat, "run"));
        say!(self.say);
        print(self.say, &self.lines(), 3);
        say!(self.say);
        let parts = (0..self.times.len()).map(|d| self.parts(d)).collect::<Result<Vec<_>, _>>()?;
        self.print_devices(&parts);
        say!(self.say);
        let longest = self.rows.iter().filter(|r| r.line.does != Does::ReadsFile).max_by(|a, b| a.own.median.total_cmp(&b.own.median));
        let sums = self.sums();
        sums.print(self.say, longest);
        self.say.json(|| self.json(&parts, longest, &sums));
        Ok(())
    }

    fn lines(&self) -> Vec<[String; 8]> {
        let row = |r: &TimeRow| {
            let half = format!("{}–{}", micros(r.time.low, 1), micros(r.time.high, 1));
            let late = r.waits_for.map_or(String::new(), |d| format!("device {d}"));
            let wait = if r.line.group.is_empty() { String::new() } else { micros(r.wait.median, 1) };
            let kind = if r.line.op == r.line.does.name() { r.line.op.to_string() } else { format!("{} ({})", r.line.op, r.line.does.name()) };
            [r.device.to_string(), r.line.id.clone(), kind, micros(r.time.median, 1), half, wait, micros(r.own.median, 1), late]
        };
        let head = ["device", "instruction", "", "median", "middle half", "waiting", "own", "waits for"].map(str::to_string);
        std::iter::once(head).chain(self.rows.iter().map(row)).collect()
    }

    fn parts(&self, device: usize) -> Result<Parts, Error> {
        let mine: Vec<_> = self.rows.iter().filter(|r| r.device == device).collect();
        let sum = |f: &dyn Fn(&TimeRow) -> f64| mine.iter().map(|r| f(r)).sum::<f64>();
        let all = Spread::of(self.times[device].watched.iter().map(|w| w.1 - w.0));
        let files = sum(&|r| if r.line.does == Does::ReadsFile { r.time.median } else { 0.0 });
        let compute = sum(&|r| if r.line.does == Does::Computes { r.time.median } else { 0.0 });
        let waiting = sum(&|r| r.wait.median);
        let moving = sum(&|r| if r.line.group.is_empty() { 0.0 } else { r.own.median });
        let [_, _, twice] = self.together[device];
        let rest = (all.median - files - compute - waiting - moving + twice).max(0.0);
        Ok(Parts { all, files, compute, waiting, moving, rest, values: held(&self.given.parts.devices[device].program, device)? })
    }

    fn print_devices(&self, parts: &[Parts]) {
        let row = |(device, p): (usize, &Parts)| {
            let peak = self.times[device].memory[1].map_or("unknown".to_string(), size);
            let [a, b, c, d, e, f] = [p.all.median, p.files, p.compute, p.waiting, p.moving, p.rest].map(|x| micros(x, 1));
            let (bytes, at) = &p.values;
            [device.to_string(), a, b, c, d, e, f, peak, format!("{} at {at}", size(*bytes as u64))]
        };
        let head = ["device", "all", "files", "compute", "waiting", "moving", "rest", "memory", "values"].map(str::to_string);
        print(self.say, &std::iter::once(head).chain(parts.iter().enumerate().map(row)).collect::<Vec<_>>(), 1);
        say!(self.say, "memory: the most that the process had, with the program itself; values: the most that the values of the program need at once{}", if self.overlap { ", line by line; they can need more here" } else { "" });
        if self.overlap {
            let each = self.together.iter().enumerate().map(|(d, [talks, hidden, _])| format!("device {d} {} of {}", micros(*hidden, 1), micros(*talks, 1)));
            say!(self.say, "hidden: so much of the time with communication a device also computed or read files: {}", each.collect::<Vec<_>>().join(", "));
        }
    }

    fn sums(&self) -> Sums {
        let steps = self.given.parts.devices.iter().map(|d| d.program.steps.len() as u64);
        Sums {
            watched: Spread::of((0..self.repeat).map(|r| self.whole(|t| (t.watched[r].0, t.watched[r].1)))),
            plain: Spread::of((0..self.repeat).map(|r| self.whole(|t| t.plain[r]))),
            reads: self.times.iter().zip(steps).map(|(t, n)| t.read * 2 * n).max().unwrap_or(0) as f64,
            met: self.times.iter().map(|t| t.met).max().unwrap_or(self.start).saturating_sub(self.start) as f64,
        }
    }

    /// From the moment when the first device begins until the last one has finished.
    fn whole(&self, run: impl Fn(&Times) -> (u64, u64)) -> u64 {
        self.times.iter().map(|t| run(t).1).max().unwrap_or(0) - self.times.iter().map(|t| run(t).0).min().unwrap_or(0)
    }

    fn json(&self, parts: &[Parts], longest: Option<&TimeRow>, sums: &Sums) -> String {
        format!(
            "{{\"warning\": {}, \"runs\": {}, \"whole_us\": {}, \"whole_without_clocks_us\": {}, \"clock_reading_us\": {}, \"start_us\": {}, \"longest\": {}, \"devices\": {}, \"instructions\": {}}}",
            text(WARNING), self.repeat, sums.watched.json(), sums.plain.json(), micros(sums.reads, 3), micros(sums.met, 3),
            or_null(longest.map(|r| format!("{{\"device\": {}, \"instruction\": {}, \"own_us\": {}}}", r.device, text(&r.line.id), micros(r.own.median, 3)))),
            list(parts.iter().enumerate().map(|(d, p)| self.device_json(d, p))), list(self.lines_json())
        )
    }

    fn device_json(&self, device: usize, p: &Parts) -> String {
        let us = |x| micros(x, 3);
        let ([talks, hidden, _], memory, (bytes, at)) = (self.together[device], self.times[device].memory, &p.values);
        format!(
            "{{\"device\": {device}, \"all_us\": {}, \"files_us\": {}, \"compute_us\": {}, \"waiting_us\": {}, \"moving_us\": {}, \"rest_us\": {}, \"communicating_us\": {}, \"hidden_us\": {}, \"process_bytes_before\": {}, \"process_bytes_peak\": {}, \"value_bytes_peak\": {bytes}, \"value_bytes_peak_at\": {}}}",
            p.all.json(), us(p.files), us(p.compute), us(p.waiting), us(p.moving), us(p.rest), us(talks), us(hidden), or_null(memory[0]), or_null(memory[1]), text(at)
        )
    }

    fn lines_json(&self) -> Vec<String> {
        // one run, so that its lines fit together: the one that took as long as the median
        let mut runs: Vec<usize> = (0..self.repeat).collect();
        runs.sort_by_key(|r| self.whole(|t| (t.watched[*r].0, t.watched[*r].1)));
        let middle = runs[(self.repeat - 1) / 2];
        let zero = self.times.iter().map(|t| t.watched[middle].0).min().unwrap_or(0);
        let since = |t: u64| micros(t.saturating_sub(zero) as f64, 3);
        let mut nth = vec![0; self.times.len()];
        self.rows.iter().map(|r| {
            let lap = &self.times[r.device].watched[middle].2[nth[r.device]];
            nth[r.device] += 1;
            format!(
                "{{\"device\": {}, \"instruction\": {}, \"op\": \"{}\", \"does\": \"{}\", \"time_us\": {}, \"waiting_us\": {}, \"own_us\": {}, \"waits_for\": {}, \"middle_run_us\": [{}, {}]}}",
                r.device, text(&r.line.id), r.line.op, r.line.does.name(), r.time.json(), r.wait.json(), r.own.json(), or_null(r.waits_for), since(lap.began), since(lap.ended)
            )
        }).collect()
    }
}

impl Sums {
    fn print(&self, say: Say, longest: Option<&TimeRow>) {
        if let Some(r) = longest {
            say!(say, "longest without waiting and files: {} on device {}, {} µs", r.line.id, r.device, micros(r.own.median, 1));
        }
        say!(say, "a whole run: {} µs ({}–{})", micros(self.watched.median, 1), micros(self.watched.low, 1), micros(self.watched.high, 1));
        say!(
            say,
            "  without clocks at the lines: {} µs ({}–{}); reading the clocks takes at most {} µs per device",
            micros(self.plain.median, 1), micros(self.plain.low, 1), micros(self.plain.high, 1), micros(self.reads, 1)
        );
        say!(say, "not in it: {} µs to start the processes, to check the programs, and to connect", micros(self.met, 1));
    }
}

/// As in `2.0 KiB`.
fn size(bytes: u64) -> String {
    let (unit, name) = if bytes < 1 << 20 { (10, "KiB") } else { (20, "MiB") };
    format!("{:.1} {name}", bytes as f64 / (1u64 << unit) as f64)
}

/// The first `left` columns are aligned to the left, the others to the right, but for the last one.
fn print<const N: usize>(say: Say, table: &[[String; N]], left: usize) {
    let width: Vec<_> = (0..N).map(|c| table.iter().map(|r| r[c].chars().count()).max().unwrap_or(0)).collect();
    for r in table {
        let cells: Vec<_> = r.iter().zip(&width).enumerate().map(|(c, (x, w))| if c < left || c + 1 == N { format!("{x:<w$}") } else { format!("{x:>w$}") }).collect();
        say!(say, "{}", cells.join("  ").trim_end());
    }
}
