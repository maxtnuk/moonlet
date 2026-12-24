//! `moonlet run --times`: how long every instruction takes on every device.
//!
//! Every device repeats its program in one process ([`measure()`]) and writes when each line began and ended. All devices are on one computer,
//! so these times can be compared, and [`rows`] uses that to tell waiting from moving.

use crate::error::Error;
use crate::trial::{Given, Inputs, Work};
use held::held;
use measure::{file, Clock, Times};
use moonlet_cpu::Cpu;
use crate::model::Programs;
use moonlet_device::Start;
use moonlet_utils::json::{list, or_null, text};
use rows::{micros, Does, Spread, TimeRow, Together};
use std::path::Path;

mod held;
mod measure;
mod rows;

pub use measure::{measure, MEASURE, REPEAT};

/// How many runs are measured if nothing else is asked for.
pub const RUNS: usize = 10;

const WARNING: &str = "These are times of this computer: its CPU and its loopback network. They are not the times of the hardware in the topology.";

/// Measures a system and prints the times; the last line is JSON. `overlap` is the option for devices that compute while they communicate. The results go to the new folder `results`, if there is one.
pub fn run(programs: &Programs, inputs: &Inputs, repeat: usize, overlap: Option<&str>, results: Option<&Path>) -> Result<(), Error> {
    let work = Work::new("time")?;
    let disk = programs.on_disk()?;
    let given = Given::read(&programs.name, &programs.files, Path::new(&disk.dir))?;
    let folder = match inputs {
        Inputs::Folder(f) => f.clone(),
        Inputs::Seeds(s) => {
            given.random(s[0], &given.ids, &work.path("inputs"))?;
            work.path("inputs")
        }
    };
    let out = work.path("times");
    let mut more = vec![MEASURE.to_string(), out.to_str().ok_or(Error::NotUnicode)?.to_string(), REPEAT.to_string(), repeat.to_string()];
    more.extend(overlap.map(String::from));
    moonlet_device::Planned::say_imitated(&given.parts.devices);
    let start = Clock::new();
    let mut folders = work.folders(&folder, "results");
    if let Some(results) = results {
        folders.results = results.to_path_buf();
    }
    given.parts.run_all_with(&given.dir, &folders, &Cpu, |_| Start::Myself(more.clone()), |_| ())?;
    let devices = &given.parts.devices;
    let read = |device: usize| {
        let file = file(&out, device);
        let t = std::fs::read_to_string(&file).ok().and_then(|t| Times::parse(&t));
        let steps = devices[device].program.steps.len();
        t.filter(|t| t.plain.len() == repeat && t.watched.len() == repeat && t.watched.iter().all(|w| w.2.len() == steps)).ok_or(Error::NotComplete { file })
    };
    let times: Vec<_> = (0..devices.len()).map(read).collect::<Result<_, _>>()?;
    let lines: Vec<_> = devices.iter().enumerate().map(|(k, d)| times[k].lines(&d.program, k)).collect::<Result<_, _>>()?;
    // what each device did at the same time, in the median of the runs
    let together: Vec<_> = lines.iter().zip(&times).map(|(lines, t)| {
        let runs: Vec<_> = t.watched.iter().map(|w| Together::of(lines, &w.2)).collect();
        [|t: &Together| t.talks, |t: &Together| t.hidden, |t: &Together| t.twice].map(|f| Spread::of(runs.iter().map(f)).median)
    }).collect();
    report(&given, &times, (&TimeRow::all(&lines, &times)?, &together), start.wall, (repeat, overlap.is_some()))
}

fn report(given: &Given, times: &[Times], (rows, together): (&[TimeRow], &[[f64; 3]]), start: u64, (repeat, overlap): (usize, bool)) -> Result<(), Error> {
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
        let sum = |f: &dyn Fn(&TimeRow) -> f64| mine.iter().map(|r| f(r)).sum::<f64>();
        let files = sum(&|r| if r.line.does == Does::ReadsFile { r.time.median } else { 0.0 });
        let compute = sum(&|r| if r.line.does == Does::Computes { r.time.median } else { 0.0 });
        let waiting = sum(&|r| r.wait.median);
        let moving = sum(&|r| if r.line.group.is_empty() { 0.0 } else { r.own.median });
        let [talks, hidden, twice] = together[device];
        let rest = (all.median - files - compute - waiting - moving + twice).max(0.0);
        let (bytes, at) = held(&given.parts.devices[device].program, device)?;
        let peak = t.memory[1].map_or("unknown".to_string(), size);
        let parts = [all.median, files, compute, waiting, moving, rest].map(|x| micros(x, 1));
        let [a, b, c, d, e, f] = parts;
        table.push([device.to_string(), a, b, c, d, e, f, peak, format!("{} at {at}", size(bytes as u64))]);
        let us = |x| micros(x, 3);
        per_device.push(format!(
            "{{\"device\": {device}, \"all_us\": {}, \"files_us\": {}, \"compute_us\": {}, \"waiting_us\": {}, \"moving_us\": {}, \"rest_us\": {}, \"communicating_us\": {}, \"hidden_us\": {}, \"process_bytes_before\": {}, \"process_bytes_peak\": {}, \"value_bytes_peak\": {bytes}, \"value_bytes_peak_at\": {}}}",
            all.json(), us(files), us(compute), us(waiting), us(moving), us(rest), us(talks), us(hidden), or_null(t.memory[0]), or_null(t.memory[1]), text(&at)
        ));
    }
    print(&table, 1);
    println!("memory: the most that the process had, with the program itself; values: the most that the values of the program need at once{}", if overlap { ", line by line; they can need more here" } else { "" });
    if overlap {
        let each = together.iter().enumerate().map(|(d, [talks, hidden, _])| format!("device {d} {} of {}", micros(*hidden, 1), micros(*talks, 1)));
        println!("hidden: so much of the time with communication a device also computed or read files: {}", each.collect::<Vec<_>>().join(", "));
    }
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
    // one run, so that its lines fit together: the one that took as long as the median
    let took = |r: usize| times.iter().map(|t| t.watched[r].1).max().unwrap_or(0) - times.iter().map(|t| t.watched[r].0).min().unwrap_or(0);
    let mut runs: Vec<usize> = (0..repeat).collect();
    runs.sort_by_key(|r| took(*r));
    let middle = runs[(repeat - 1) / 2];
    let zero = times.iter().map(|t| t.watched[middle].0).min().unwrap_or(0);
    let mut nth = vec![0; times.len()];
    let mut row = |r: &TimeRow| {
        let lap = &times[r.device].watched[middle].2[nth[r.device]];
        nth[r.device] += 1;
        let since = |t: u64| micros(t.saturating_sub(zero) as f64, 3);
        format!(
            "{{\"device\": {}, \"instruction\": {}, \"op\": \"{}\", \"does\": \"{}\", \"time_us\": {}, \"waiting_us\": {}, \"own_us\": {}, \"waits_for\": {}, \"middle_run_us\": [{}, {}]}}",
            r.device, text(&r.line.id), r.line.op, r.line.does.name(), r.time.json(), r.wait.json(), r.own.json(), or_null(r.waits_for), since(lap.began), since(lap.ended)
        )
    };
    println!(
        "{{\"warning\": {}, \"runs\": {repeat}, \"whole_us\": {}, \"whole_without_clocks_us\": {}, \"clock_reading_us\": {}, \"start_us\": {}, \"longest\": {}, \"devices\": {}, \"instructions\": {}}}",
        text(WARNING), watched.json(), plain.json(), micros(reads, 3), micros(met, 3),
        or_null(longest.map(|r| format!("{{\"device\": {}, \"instruction\": {}, \"own_us\": {}}}", r.device, text(&r.line.id), micros(r.own.median, 3)))),
        list(per_device), list(rows.iter().map(&mut row))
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
