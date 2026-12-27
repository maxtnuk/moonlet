//! `moonlet run --times`: how long every instruction takes on every device.
//!
//! Every device repeats its program in one process ([`measure()`]) and writes when each line began and ended. All devices are on one computer,
//! so these times can be compared, and [`rows`] uses that to tell waiting from moving.

use crate::error::Error;
use crate::trial::{Given, Inputs, Work};
use measure::{file, Clock, Times};
use moonlet_cpu::Cpu;
use crate::model::Programs;
use moonlet_device::Start;
use crate::say::Say;
use report::Report;
use rows::{Spread, TimeRow, Together};
use std::path::Path;

mod held;
mod measure;
mod report;
mod rows;

pub use measure::{measure, MEASURE, REPEAT};

pub const RUNS: usize = 10;

/// `overlap` is the option for devices that compute while they communicate. `results` is a new folder.
pub fn run(programs: &Programs, inputs: &Inputs, repeat: usize, overlap: Option<&str>, results: Option<&Path>, say: Say) -> Result<(), Error> {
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
    let rows = TimeRow::all(&lines, &times)?;
    Report { given: &given, times: &times, rows: &rows, together: &together, start: start.wall, repeat, overlap: overlap.is_some(), say }.print()
}
