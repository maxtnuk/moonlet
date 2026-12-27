use crate::or_print;
use crate::bundle::compiled_first;
use crate::error::Error;
use crate::model::Programs;
use crate::say::{self, Say, JSON};
use crate::trial::{compare, time, Inputs};
use super::args::{Args, Opt};
use super::kind::Kind;
use super::Command;
use moonlet::Name;
use moonlet_cpu::Cpu;
use moonlet_device::{Folders, Others, Parts, Planned, Start};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub struct Run;

impl Command for Run {
    fn name(&self) -> &'static str {
        "run"
    }
    fn about(&self) -> &'static str {
        "a plan on this computer, with one process for each device; with --times, how long each line takes"
    }
    fn usage(&self) -> &'static [&'static str] {
        &[
            "<plan or folder> --inputs <folder> --results <new folder> [--overlap] [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]",
            "<plan or folder> --times (--inputs <folder> | --random <seed>) [--overlap] [--repeat <number>] [--results <new folder>] [--json]",
            "<plan or folder> --inputs <folder> --results <folder> --device <number> --join <address> [--overlap] [--record <folder>] [--timeout <seconds>]",
            "<plan or folder> --inputs <folder> --results <folder> --device <number> --replay <recording> [--overlap]",
        ]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--inputs", "folder", "the whole inputs, as .npy files"),
            Opt::value("--results", "new folder", "where the results go"),
            Opt::flag(OVERLAP, "every device computes while it communicates, in the order that the plan has for each binary"),
            Opt::value("--built", "folder", "the devices are the executables of moonlet build"),
            Opt::value("--device-program", "kind>=<file", "another program for the devices of one kind").many(),
            Opt::value("--record", "new folder", "also writes what every device received"),
            Opt::value("--timeout", "seconds", "how long the devices may take to meet, 30 if this is left out"),
            Opt::flag(TIMES, "how long every line takes on every device"),
            Opt::value("--random", "seed", "random inputs, for --times"),
            Opt::value(time::REPEAT, "number", "so many runs for --times, 10 if this is left out"),
            Opt { about: "for --times: the answer as JSON on standard output, and the text for people on standard error", ..say::OPTION },
            Opt::value("--device", "number", "be only this device"),
            Opt::value("--join", "address", "where device 0 listens"),
            Opt::value("--replay", "recording", "take what the others send from a recording of moonlet run"),
            Opt::hidden(compare::VALUES),
            Opt::hidden(time::MEASURE),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
A folder is one that moonlet split wrote. A plan is split into a temporary folder.
Without --device it starts all devices, and puts the results together."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [system] = a.files(["plan or folder"])?;
        let ready = if a.has(TIMES) { a.given("--inputs") || a.given("--random") } else { a.given("--inputs") && a.given("--results") };
        compiled_first(self.name(), a, system, ready)?;
        if a.has(TIMES) {
            return times(system, a);
        }
        let measured = a.given(time::MEASURE);
        if let Some(o) = ["--random", time::REPEAT, JSON].into_iter().find(|o| a.given(o) && !measured) {
            return Err(Error::Usage { why: format!("`{o}` is only for `{TIMES}`") });
        }
        a.need("--inputs")?;
        a.need("--results")?;
        let overlap = a.has(OVERLAP);
        if overlap && (a.given("--built") || a.given("--device-program")) {
            return Err(Error::Usage { why: format!("`{OVERLAP}` is only for the devices of `moonlet run` itself, so `--built` and `--device-program` do not go with it") });
        }
        let watched = measured || a.given(compare::VALUES);
        let others = device_programs(a.all("--device-program"))?;
        let o = moonlet_device::Options::read(&a.named, &super::usage(self))?;
        Kind::system(system)?;
        if o.device.is_none() {
            o.folders.are_new()?;
        }
        let parts = |p: &Programs| -> Result<Parts, Error> { Ok(Parts::read(system, &p.files)?) };
        let done = match (o.device, a.get("--built")) {
            (None, built) if !watched => Programs::read(system).and_then(|programs| {
                let p = parts(&programs)?;
                // what the other programs do with memories is for them to say
                Planned::say_imitated(p.devices.iter().filter(|d| !others.contains_key(&d.kind)));
                all(&programs.on_disk()?.dir, &p, &o.folders, built.map(Path::new), &others, overlap)
            }),
            (Some((device, from)), None) if others.is_empty() => Programs::read(system).and_then(|programs| device_run(&parts(&programs)?, device, &from, &o.folders, a)).map_err(Error::device(device)),
            // one device with another program is started as that program, and only the commands that need values or times ask for them
            _ => return Err(Error::Usage { why: "these options do not go together".to_string() }),
        };
        Ok(or_print(done).is_some())
    }
}

fn device_programs(given: &[String]) -> Result<DevicePrograms, Error> {
    let mut others = DevicePrograms::new();
    for p in given {
        let (kind, file) = p.split_once('=').and_then(|(k, f)| Some((Name::new(k)?, f))).ok_or_else(|| Error::DeviceProgram { given: p.clone() })?;
        if others.insert(kind, file.into()).is_some() {
            return Err(Error::KindTwice { given: p.clone() });
        }
    }
    Ok(others)
}

const TIMES: &str = "--times";
const OVERLAP: &str = "--overlap";

fn times(system: &str, a: &Args) -> Result<bool, Error> {
    if let Some(o) = a.options().find(|o| ![TIMES, OVERLAP, "--inputs", "--random", time::REPEAT, "--results", JSON].contains(o)) {
        return Err(Error::Usage { why: format!("`{o}` does not go with `{TIMES}`") });
    }
    let repeat = a.get(time::REPEAT).map_or(Ok(time::RUNS), |n| n.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::Repeat { given: n.to_string() }))?;
    let inputs = a.inputs()?;
    if matches!(&inputs, Inputs::Seeds(s) if s.len() != 1) {
        return Err(Error::OneSeed);
    }
    Kind::system(system)?;
    let results = a.get("--results").map(Path::new);
    if let Some(there) = results.filter(|r| r.exists()) {
        return Err(moonlet_device::OptionsError::Exists { path: there.into() }.into());
    }
    let done = Programs::read(system).and_then(|p| time::run(&p, &inputs, repeat, a.has(OVERLAP).then_some(OVERLAP), results, Say { json: a.has(JSON) }));
    Ok(or_print(done).is_some())
}

/// What one device does. `moonlet same` and `moonlet run --times` start it with an option of their own, which says what else to write.
fn device_run(p: &Parts, device: usize, from: &Others, folders: &Folders, a: &Args) -> Result<(), Error> {
    let (named, overlap) = (&a.named, a.has(OVERLAP));
    let program = || p.devices.get(device).map(|d| &d.program).ok_or(Error::NoDevice { devices: p.devices.len() });
    if let Some(values) = named.get(compare::VALUES) {
        let mut keep = compare::Keep::new(program()?, Path::new(values), device)?;
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| Ok(ready.watched(net, &mut keep)?))?);
    }
    if let Some(times) = named.get(time::MEASURE) {
        let repeat = named.get(time::REPEAT).and_then(|n| n.parse().ok()).ok_or(Error::Together { option: time::MEASURE, other: time::REPEAT })?;
        let (devices, lines) = (p.devices.len(), program()?.steps.len());
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| time::measure(ready, net, (device, devices), (lines, overlap), repeat, Path::new(times)))?);
    }
    if overlap {
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| {
            let lanes = ready.lanes(net)?;
            Ok(ready.overlapped(net, &lanes, &mut ())?)
        })?);
    }
    Ok(p.run(device, from, folders, &Cpu)?)
}

pub type DevicePrograms = BTreeMap<Name, PathBuf>;

/// Starts every device: as the program for its kind in `others`, or else the executable in the folder `built`, or else this program, which computes
/// while it communicates if `overlap` says so.
pub fn all(dir: &str, parts: &Parts, folders: &Folders, built: Option<&Path>, others: &DevicePrograms, overlap: bool) -> Result<(), Error> {
    parts.has_kinds(others.keys().map(Name::as_str))?;
    let start = |d: &Planned| match (others.get(&d.kind), built) {
        (Some(file), _) => Start::Program(file.clone()),
        (None, Some(folder)) => Start::Built(folder.to_path_buf()),
        (None, None) => Start::Myself(overlap.then(|| OVERLAP.to_string()).into_iter().collect()),
    };
    // a folder that no device needs is still one that was asked for
    if let Some(b) = built.filter(|_| parts.devices.iter().all(|d| others.contains_key(&d.kind))) {
        b.canonicalize().map_err(Error::io(b))?;
    }
    Ok(parts.run_all_and_print(dir, folders, &Cpu, start)?)
}
