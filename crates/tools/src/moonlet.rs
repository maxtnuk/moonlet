//! Checks Moonlet system IR files, and splits them into device programs.
//!
//! ```text
//! moonlet check <system file> …
//! moonlet topo <.topo.moonlet file> …
//! moonlet logical [--format] <logical file>
//! moonlet compile <placement> [-o <new system file>] [--print-after <pass>|all] … [--stop-after <pass>] [--times] [--threads <number>]
//! moonlet compile --check <placement>
//! moonlet compile --list-passes
//! moonlet split <system file> -o <new folder>
//! moonlet join <folder>
//! moonlet build <folder> -o <new folder> [--moonlet <folder>]
//! moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
//! moonlet run <folder> --inputs <folder> --results <folder> --device <number> (--join <address> | --replay <recording>) …
//! moonlet compare <reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
//! moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]
//! ```
//!
//! check: tests that the text prints back unchanged, and applies the rules of `SPEC.md`. The last line is JSON.
//! topo: prints the canonical form, the levels and the binaries of each `.topo` file.
//! logical: checks a logical file and prints it with one computation per line; with `--format`, prints it in canonical form.
//! compile: makes a system file from a placement and the logical file and topology that it names.
//! With `--check`, it only prints how every axis is divided. `--print-after` shows the program on the way, on standard error;
//! `--stop-after` gives it as the result.
//! split: writes one program per device, equal ones once, with a copy of the system file and a plan of who runs what.
//! join: checks such a folder and prints the system text put together from the programs.
//! build: turns each program of such a folder into Rust source and builds an executable from it. Needs cargo and the source of Moonlet.
//! run: starts one process per device of such a folder on this computer; with `--device`, is one of these processes.
//! With `--built`, the processes are the executables of `moonlet build`; these take the same options as `moonlet run --device`.
//! `--device-program` names another program to start for the devices of one kind; see [`moonlet_device::interpret`].
//! compare: runs two systems with the same inputs and compares the results. Exit code 0 only if they are the same. The last line is JSON.
//! time: runs a system several times and says how long every instruction takes on every device. The last line is JSON.
//!
//! Exit code 1 if a rule is broken or a text cannot be read; 2 for wrong usage or file errors. It is the same if the reader of the
//! output closes it early, as `head -1` does.

// in all modules, output that nobody reads any more is no error; see `moonlet_device::output`
#[macro_use(print, println, eprintln)]
extern crate moonlet_device;

mod compare;
mod compile;
mod given;
mod logical;
mod run;
mod time;

use std::collections::BTreeMap;
use std::path::Path;
use moonlet::verify::{verify_file, Rule, SystemFinding};
use moonlet::*;
use moonlet_cpu::Cpu;
use moonlet_device::{read_folder, Folders, Others, Parts};

const USAGE: &str = "usage:
  moonlet check <system file> …
  moonlet topo <.topo.moonlet file> …
  moonlet logical [--format] <logical file>
  moonlet compile <placement> [-o <new system file>] [--print-after <pass>|all] … [--stop-after <pass>] [--times] [--threads <number>]
  moonlet compile --check <placement>
  moonlet compile --list-passes
  moonlet split <system file> -o <new folder>
  moonlet join <folder>
  moonlet build <folder> -o <new folder> [--moonlet <folder>]
  moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
  moonlet run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
  moonlet run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>
  moonlet compare <reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
  moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]";

/// Named arguments, and the rest.
struct Args {
    named: BTreeMap<String, String>,
    /// The values of `--device-program`, which can be given several times.
    programs: Vec<String>,
    rest: Vec<String>,
}

fn args(allowed: &[&str]) -> Result<Args, String> {
    let mut a = Args { named: BTreeMap::new(), programs: vec![], rest: vec![] };
    let mut it = std::env::args().skip(2);
    while let Some(x) = it.next() {
        if !x.starts_with('-') {
            a.rest.push(x);
        } else if !allowed.contains(&x.as_str()) {
            return Err(USAGE.to_string());
        } else {
            let v = it.next().ok_or(USAGE)?;
            if x == "--device-program" {
                a.programs.push(v);
            } else {
                a.named.insert(x, v);
            }
        }
    }
    Ok(a)
}

fn read(p: &Path) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn topology(p: &str) -> Result<Topology, String> {
    Topology::parse(p, &read(Path::new(p))?).map_err(|e| e.to_string())
}

/// A mistake in the content is printed and gives exit code 1.
fn or_print<T>(r: Result<T, String>) -> Option<T> {
    r.map_err(|e| eprintln!("{e}")).ok()
}

fn split() -> Result<bool, String> {
    let a = args(&["-o"])?;
    let ([file], Some(out)) = (&a.rest[..], a.named.get("-o")) else { return Err(USAGE.to_string()) };
    let out = Path::new(out);
    if out.exists() {
        return Err(format!("{} already exists, not written", out.display()));
    }
    let Some(files) = or_print(moonlet_split::split(&read(Path::new(file))?).map_err(|e| format!("{file}: {e}"))) else { return Ok(false) };
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for (name, text) in &files {
        std::fs::write(out.join(name), text).map_err(|e| format!("{name}: {e}"))?;
    }
    let names: Vec<_> = files.keys().map(|n| n.as_str()).collect();
    println!("{}: {}", out.display(), names.join(" "));
    Ok(true)
}

fn join() -> Result<bool, String> {
    let a = args(&[])?;
    let [dir] = &a.rest[..] else { return Err(USAGE.to_string()) };
    let files = read_folder(dir).map_err(|e| e.to_string())?;
    let joined = or_print(moonlet_split::join(&files).map_err(|e| format!("{dir}: {e}")));
    joined.iter().for_each(|text| print!("{text}"));
    Ok(joined.is_some())
}

fn run() -> Result<bool, String> {
    let a = args(&[&moonlet_device::DEVICE[..], &["--built", "--device-program", compare::VALUES, time::TIMES, time::REPEAT]].concat())?;
    let [dir] = &a.rest[..] else { return Err(USAGE.to_string()) };
    let watched = [compare::VALUES, time::TIMES, time::REPEAT].iter().any(|o| a.named.contains_key(*o));
    let mut others = run::DevicePrograms::new();
    for p in &a.programs {
        let (kind, file) = p.split_once('=').and_then(|(k, f)| Some((Name::new(k)?, f))).ok_or_else(|| format!("--device-program needs <kind>=<file>: {p}"))?;
        if others.insert(kind, file.into()).is_some() {
            return Err(format!("--device-program names the same kind twice: {p}"));
        }
    }
    let o = moonlet_device::options(&a.named, USAGE).map_err(|e| e.to_string())?;
    let parts = || read_folder(dir).and_then(|f| Parts::read(dir, &f)).map_err(|e| e.to_string());
    let done = match (o.device, a.named.get("--built")) {
        (None, built) if !watched => parts().and_then(|p| run::all(dir, &p, &o.folders, built.map(Path::new), &others)),
        (Some((device, from)), None) if others.is_empty() => parts().and_then(|p| device_run(&p, device, &from, &o.folders, &a.named)).map_err(|e| format!("device {device}: {e}")),
        // one device with another program is started as that program, and only the commands that need values or times ask for them
        _ => return Err(USAGE.to_string()),
    };
    Ok(or_print(done).is_some())
}

/// Is one device. `moonlet compare` and `moonlet time` start it with an option of their own, which says what else to write.
fn device_run(p: &Parts, device: usize, from: &Others, folders: &Folders, named: &BTreeMap<String, String>) -> Result<(), String> {
    let program = || p.devices.get(device).map(|d| &d.program).ok_or_else(|| format!("there is no such device; there are {}", p.devices.len()));
    if let Some(values) = named.get(compare::VALUES) {
        let mut keep = compare::Keep::new(program()?, Path::new(values), device)?;
        return p.run_with(device, from, folders, &Cpu, |ready, net| Ok(ready.watched(net, &mut keep)?)).map_err(|e| e.to_string());
    }
    if let Some(times) = named.get(time::TIMES) {
        let repeat = named.get(time::REPEAT).and_then(|n| n.parse().ok()).ok_or_else(|| format!("{} needs {}", time::TIMES, time::REPEAT))?;
        let (devices, lines) = (p.devices.len(), program()?.steps.len());
        return p.run_with(device, from, folders, &Cpu, |ready, net| time::measure(ready, net, (device, devices), lines, repeat, Path::new(times))).map_err(|e| e.to_string());
    }
    p.run(device, from, folders, &Cpu).map_err(|e| e.to_string())
}

/// The seeds of `--random 1,2,3`.
fn seeds(text: &str) -> Result<Vec<u64>, String> {
    let seeds = text.split(',').map(|s| s.parse()).collect::<Result<Vec<u64>, _>>().map_err(|_| format!("--random needs numbers, such as 1 or 1,2,3: {text}"))?;
    if seeds.iter().enumerate().any(|(k, s)| seeds[..k].contains(s)) {
        return Err(format!("--random has a seed twice: {text}"));
    }
    Ok(seeds)
}

fn inputs(named: &BTreeMap<String, String>) -> Result<compare::Inputs, String> {
    match (named.get("--inputs"), named.get("--random")) {
        (Some(folder), None) => Ok(compare::Inputs::Folder(folder.into())),
        (None, Some(s)) => seeds(s).map(compare::Inputs::Seeds),
        _ => Err(USAGE.to_string()),
    }
}

fn compare() -> Result<bool, String> {
    let a = args(&["--inputs", "--random", "--tolerance"])?;
    let [reference, changed] = &a.rest[..] else { return Err(USAGE.to_string()) };
    let read = |t: &String| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| format!("--tolerance needs a number from 0 to less than 1: {t}"));
    let tolerance = a.named.get("--tolerance").map(read).transpose()?;
    compare::run([reference, changed], &inputs(&a.named)?, tolerance)
}

fn time() -> Result<bool, String> {
    let a = args(&["--inputs", "--random", "--repeat"])?;
    let [system] = &a.rest[..] else { return Err(USAGE.to_string()) };
    let repeat = a.named.get("--repeat").map_or(Ok(time::RUNS), |n| {
        n.parse().ok().filter(|n| *n > 0).ok_or_else(|| format!("--repeat needs a number of runs: {n}"))
    })?;
    let inputs = inputs(&a.named)?;
    if matches!(&inputs, compare::Inputs::Seeds(s) if s.len() != 1) {
        return Err("moonlet time takes one seed".to_string());
    }
    Ok(or_print(time::run(system, &inputs, repeat)).is_some())
}

fn build() -> Result<bool, String> {
    let a = args(&["-o", "--moonlet"])?;
    let ([dir], Some(out)) = (&a.rest[..], a.named.get("-o")) else { return Err(USAGE.to_string()) };
    let out = Path::new(out);
    if out.exists() {
        return Err(format!("{} already exists, not written", out.display()));
    }
    let library = moonlet_codegen::Library::find(a.named.get("--moonlet").map(Path::new)).map_err(|e| e.to_string())?;
    let Some(sources) = or_print(moonlet_codegen::sources(&read_folder(dir).map_err(|e| e.to_string())?).map_err(|e| format!("{dir}: {e}"))) else { return Ok(false) };
    let built = or_print(moonlet_codegen::build(&sources, &library, out).map_err(|e| e.to_string()));
    built.iter().for_each(|names| println!("{}: {}", out.display(), names.join(" ")));
    Ok(built.is_some())
}

fn json(m: &BTreeMap<Rule, usize>) -> String {
    let each: Vec<_> = m.iter().map(|(r, n)| format!("\"{r}\": {n}")).collect();
    format!("{{\"n\": {}, \"rules\": {{{}}}}}", m.values().sum::<usize>(), each.join(", "))
}

fn check() -> Result<bool, String> {
    let a = args(&[])?;
    if a.rest.is_empty() {
        return Err(USAGE.to_string());
    }
    let (mut instrs, mut differ, mut errors, mut bad, mut notes) = (0, 0, 0, BTreeMap::new(), BTreeMap::new());
    let count = |to: &mut BTreeMap<Rule, usize>, found: &[SystemFinding]| found.iter().for_each(|f| *to.entry(f.rule).or_default() += 1);
    for file in &a.rest {
        let text = read(Path::new(file))?;
        let s = match SystemFile::parse(file, &text) {
            Ok(s) => s,
            Err(e) => {
                errors += 1;
                *bad.entry(e.rule.unwrap_or(Rule::F1)).or_default() += 1;
                println!("cannot be read, so the other rules were not checked\n  violation {:<4} {e}", e.rule.unwrap_or(Rule::F1));
                continue;
            }
        };
        let printed = s.to_string();
        if printed != text {
            differ += 1;
            match text.lines().zip(printed.lines()).enumerate().find(|(_, (a, b))| a != b) {
                Some((k, (_, want))) => println!("{file}:{}: prints back differently: the canonical form of this line is '{want}'", k + 1),
                None => println!("{file}: prints back differently"),
            }
        }
        let r = verify_file(&s).map_err(|e| e.to_string())?;
        let n = s.sections.iter().map(|s| s.program.instrs.len()).sum::<usize>();
        instrs += n;
        println!("{file}: {n} instructions, {} violations, {} notes", r.violations.len(), r.notes.len());
        for h in s.sections.iter().filter_map(|s| s.head.as_ref()) {
            let sent: Vec<_> = s.sent(&h.name).iter().map(|(v, by)| format!("{v} (by {by})")).collect();
            println!("  program {h} sends {}", if sent.is_empty() { "nothing".to_string() } else { sent.join(", ") });
        }
        r.violations.iter().for_each(|f| println!("  violation {f}"));
        r.notes.iter().for_each(|f| println!("  note {f}"));
        count(&mut bad, &r.violations);
        count(&mut notes, &r.notes);
    }
    println!(
        "{{\"files\": {}, \"instrs\": {instrs}, \"parse_errors\": {errors}, \"differ\": {differ}, \"violations\": {}, \"notes\": {}}}",
        a.rest.len(),
        json(&bad),
        json(&notes)
    );
    Ok(bad.is_empty() && differ == 0)
}

fn topo() -> Result<bool, String> {
    let a = args(&[])?;
    if a.rest.is_empty() {
        return Err(USAGE.to_string());
    }
    let mut ok = true;
    for file in &a.rest {
        match topology(file) {
            Err(e) => {
                ok = false;
                println!("cannot be read: {e}");
            }
            Ok(t) => {
                let g = t.graph().map_err(|e| e.to_string())?;
                // the levels of the graph are in the same order, and have the shape
                let shapes = g.levels.iter().map(|l| l.shape.word().map_or(String::new(), |w| format!(" {w}")));
                let levels: Vec<_> = t.levels().map_err(|e| e.to_string())?.levels.iter().zip(shapes).map(|(l, s)| format!("{} {} {}{s}", l.name, l.count, l.link)).collect();
                let bins: Vec<_> = g.binaries().iter().map(|b| b.to_string()).collect();
                println!("{file}: {} elements, {} links, levels: {}; binaries: {}", g.elements.len(), g.edges.len(), levels.join(", "), bins.join(" "));
                print!("{t}");
            }
        }
    }
    Ok(ok)
}

fn main() {
    let r = match std::env::args().nth(1).as_deref() {
        Some("compile") => compile::run(),
        Some("split") => split(),
        Some("join") => join(),
        Some("build") => build(),
        Some("run") => run(),
        Some("compare") => compare(),
        Some("time") => time(),
        Some("check") => check(),
        Some("topo") => topo(),
        Some("logical") => logical::run(),
        _ => Err(USAGE.to_string()),
    };
    match r {
        Ok(clean) => std::process::exit(!clean as i32),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
