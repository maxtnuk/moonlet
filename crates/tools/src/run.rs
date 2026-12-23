//! `moonlet run` for all devices of a folder on this computer.

use crate::given::format;
use moonlet::*;
use moonlet_cpu::Cpu;
use moonlet_device::{piece, Folders, Parts, Planned, Tensor, LISTENS, SOURCE, STOP_ON_EOF};
use moonlet_runtime::{assemble, npy, prepare, Backend, Compute, Reason};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// How long the other devices may take to stop by themselves after one has failed, so that they can say what they saw.
const GRACE: Duration = Duration::from_secs(2);

/// The file to start for a device, by kind of device.
pub type DevicePrograms = BTreeMap<Name, PathBuf>;

/// What to start for a device.
enum Start {
    /// This program, or another one that takes the same arguments: it reads the folder of the programs.
    Interpreter(PathBuf),
    /// Made by `moonlet build`. Whether it was built from this system, it checks itself when it starts.
    Executable(PathBuf),
}

/// What to start for every device: the program for its kind in `others`, or else the executable of its program in the folder
/// `built`, or else this program.
fn starts(parts: &Parts, built: Option<&Path>, others: &DevicePrograms) -> Result<Vec<Start>, String> {
    let me = std::env::current_exe().map_err(|e| format!("cannot find this program: {e}"))?;
    // the folder is made absolute, so that a name without a slash is not searched for elsewhere
    let built = built.map(|b| b.canonicalize().map_err(|e| format!("{}: {e}", b.display()))).transpose()?;
    let start = |d: &Planned| match (others.get(&d.kind), &built) {
        (Some(file), _) => Ok(Start::Interpreter(file.clone())),
        (None, None) => Ok(Start::Interpreter(me.clone())),
        (None, Some(built)) => {
            let file = built.join(format!("{}{}", d.name, std::env::consts::EXE_SUFFIX));
            if file.is_file() { Ok(Start::Executable(file)) } else { Err(format!("{} is missing; moonlet build writes it", file.display())) }
        }
    };
    parts.devices.iter().map(start).collect()
}

/// Stands for executables, which contain all that they compute.
struct Built;

impl Backend for Built {
    fn name(&self) -> &str {
        "built"
    }
    fn supports(&self, _: &Compute) -> Result<(), Reason> {
        Ok(())
    }
    fn run(&self, _: &Compute, _: &[&Tensor]) -> Result<Tensor, Reason> {
        Err("executables compute by themselves".into())
    }
}

/// Starts every device as a process of its own, waits for them, and puts the result together. If one fails, stops the others.
pub fn all(dir: &str, parts: &Parts, folders: &Folders, built: Option<&Path>, others: &DevicePrograms) -> Result<(), String> {
    if let Some(kind) = others.keys().find(|k| parts.devices.iter().all(|d| d.kind != **k)) {
        return Err(format!("no device of this run is a {kind}"));
    }
    // Mistakes that every device would find by itself are reported once, before anything starts. Only the other device programs
    // know what their backends can do, so they find their mistakes themselves, before they meet the rest
    for (device, d) in parts.devices.iter().enumerate().filter(|(_, d)| !others.contains_key(&d.kind)) {
        let backend: &dyn Backend = if built.is_some() { &Built } else { &Cpu };
        prepare(&d.program, device, backend, &folders.inputs).map_err(|e| format!("device {device}: {e}"))?;
    }
    let starts = starts(parts, built, others)?;
    let new: Vec<_> = [Some(&folders.results), folders.record.as_ref()].into_iter().flatten().collect();
    if let Some(p) = new.iter().find(|p| p.exists()) {
        return Err(format!("{} already exists, not written", p.display()));
    }
    let whole = processes(dir, parts, folders, &starts, &[], true).and_then(|_| {
        let whole = result(parts, &folders.results)?;
        let file = folders.results.join(format!("{}.npy", parts.returns.name));
        npy::write(&file, &whole, &format(&parts.returns.ty)?).map_err(|e| e.to_string())?;
        println!("{} : {} → {}", parts.returns.name, parts.returns.ty, file.display());
        Ok(())
    });
    whole.inspect_err(|_| {
        // both were made by this run, and half of a result or recording is of no use
        new.iter().for_each(|p| drop(std::fs::remove_dir_all(p)));
    })
}

/// Every device as this program, for the commands that run a system themselves. Nothing is printed. `more` are further options
/// for every device. Returns the whole result.
pub fn quietly(dir: &str, parts: &Parts, folders: &Folders, more: &[String]) -> Result<Tensor, String> {
    for (device, d) in parts.devices.iter().enumerate() {
        prepare(&d.program, device, &Cpu, &folders.inputs).map_err(|e| format!("device {device}: {e}"))?;
    }
    processes(dir, parts, folders, &starts(parts, None, &DevicePrograms::new())?, more, false)?;
    result(parts, &folders.results)
}

/// Puts the pieces of the devices together.
fn result(parts: &Parts, results: &Path) -> Result<Tensor, String> {
    let returning = || parts.devices.iter().enumerate().filter(|(_, d)| d.program.returns.is_some());
    let first = &returning().next().ok_or("no device returns a value")?.1.program;
    let mut pieces: Vec<(usize, Tensor)> = vec![];
    for (device, Planned { program: p, .. }) in returning() {
        let shape = p.machine.local_shape(&parts.returns.ty).map_err(|e| e.to_string())?;
        pieces.push((p.local(device).map_err(|e| e.to_string())?, npy::read(&piece(results, &parts.returns.name, device), &shape, &format(&parts.returns.ty)?).map_err(|e| e.to_string())?));
    }
    let whole = assemble(&first.machine, &parts.returns.ty, &pieces);
    whole.map_err(|e| first.section.as_ref().map_or(e.to_string(), |name| format!("{e} (devices counted within {name})")))
}

/// The processes that were started. Dropping this ends them.
struct Started(Vec<(usize, Child)>);

impl Drop for Started {
    fn drop(&mut self) {
        for (_, c) in &mut self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn processes(dir: &str, parts: &Parts, folders: &Folders, starts: &[Start], more: &[String], say: bool) -> Result<(), String> {
    let start = |device: usize, at: &str, out: Stdio| {
        let source = parts.source.to_string();
        let (file, first) = match &starts[device] {
            Start::Interpreter(file) => (file, ["run", dir]),
            Start::Executable(file) => (file, [SOURCE, &source]),
        };
        let mut c = Command::new(file);
        c.args(first).args(["--device", &device.to_string(), "--join", at, "--timeout", &folders.limit.as_secs().to_string()]);
        c.arg("--inputs").arg(&folders.inputs).arg("--results").arg(&folders.results).args(more);
        if let Some(r) = &folders.record {
            c.arg("--record").arg(r);
        }
        // errors go straight to the standard error of this process; every device puts its number in front
        let child = c.env(STOP_ON_EOF, "1").stdin(Stdio::piped()).stdout(out).spawn();
        child.map(|c| (device, c)).map_err(|e| format!("cannot start device {device} ({}): {e}", file.display()))
    };
    // Device 0 takes a free port and says which one, so that no other program can take it in between
    let mut started = Started(vec![start(0, "127.0.0.1:0", Stdio::piped())?]);
    let mut out = BufReader::new(started.0[0].1.stdout.take().ok_or("device 0 has no output")?);
    let mut line = String::new();
    out.read_line(&mut line).map_err(|e| e.to_string())?;
    if let Some(at) = line.trim_end().strip_prefix(LISTENS) {
        for device in 1..starts.len() {
            started.0.push(start(device, at, Stdio::null())?);
        }
        let ids: Vec<_> = started.0.iter().map(|(_, c)| c.id().to_string()).collect();
        if say {
            println!("{} devices, one process each: {}", ids.len(), ids.join(" "));
        }
    }
    let failed = wait(&mut started)?;
    if failed.is_empty() {
        return Ok(());
    }
    let list: Vec<_> = failed.iter().map(|(d, s)| format!("device {d} ({s})")).collect();
    Err(format!("the run failed: {}", list.join(", ")))
}

/// Waits until all have ended, or until [`GRACE`] after the first failure. Returns the failures, first one first.
fn wait(started: &mut Started) -> Result<Vec<(usize, ExitStatus)>, String> {
    let (mut failed, mut since) = (vec![], None);
    while !started.0.is_empty() && since.is_none_or(|t: Instant| t.elapsed() < GRACE) {
        let mut k = 0;
        while k < started.0.len() {
            let (device, child) = &mut started.0[k];
            let Some(status) = child.try_wait().map_err(|e| format!("device {device}: {e}"))? else {
                k += 1;
                continue;
            };
            if !status.success() {
                failed.push((*device, status));
                since.get_or_insert_with(Instant::now);
            }
            started.0.remove(k);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    Ok(failed)
}
