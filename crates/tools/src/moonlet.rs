//! Checks Moonlet system IR files, and splits them into device programs.
//!
//! ```text
//! moonlet check [--memory] <system file> …
//! moonlet show <folder or system file> [--device <number>] [--width <columns>]
//! moonlet why <system file> <instruction> [--place <placement>] [--width <columns>]
//! moonlet topo <.topo.moonlet file> …
//! moonlet logical [--format] <logical file>
//! moonlet compile <placement> [-o <new system file>] [--print-after <pass>|all] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]
//! moonlet compile --check <placement>
//! moonlet compile --list-passes
//! moonlet same <placement> <system file> [--assume <instruction>] …
//! moonlet follow <system file> <folder with logs> [--inputs <folder>]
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
//! show: prints what every device does: shapes, bytes, memory, and with whom it communicates; with `--device`, step by step for one.
//! why: says of one line of communication, such as `bus:ar1`, what the value is like before it, what made it so, and who needs it to be different.
//! With `--place`, also in which line of the placement the split was asked for.
//! topo: prints the canonical form, the levels and the binaries of each `.topo` file.
//! logical: checks a logical file and prints it with one computation per line; with `--format`, prints it in canonical form.
//! compile: makes a system file from a placement and the logical file and topology that it names.
//! With `--check`, it only prints how every axis is divided. `--print-after` shows the program on the way, on standard error;
//! `--stop-after` gives it as the result. The system is compared with the model as `moonlet same` does: if it computes something
//! else, it is not written, and if that cannot be told, there is a warning. `--no-same` leaves this out.
//! same: says without running anything whether a system file computes what the model of a placement says: `same`, `different` or
//! `unclear`, with the reason. Exit code 0 only if it is the same. `--assume` takes the result of an instruction that the model does not
//! have for the value of the model with the same name, and prints what the instruction must compute for that.
//! follow: says whether a run in PyTorch did what a system file says: `matches`, `different` or `unclear`, and which rank does something
//! else at which line of its source. The logs are written by `moonlet.torch` of the Python package. Exit code 0 only if it matches.
//! --inputs: also compares the cells of the inputs with the files of the whole inputs.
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
mod error;
mod follow;
mod given;
mod json;
mod logical;
mod run;
mod same;
mod show;
mod sources;
mod time;
mod why;

use error::Error;
use sources::Sources;
use std::collections::BTreeMap;
use std::path::Path;
use moonlet::verify::{verify_file, Peak, Rule, SystemFinding};
use moonlet::{Name, SystemFile, Topology};
use moonlet_cpu::Cpu;
use moonlet_device::{read_folder, write_folder, Folders, Others, Parts};

const USAGE: &str = "usage:
  moonlet check <system file> …
  moonlet show <folder or system file> [--device <number>] [--width <columns>]
  moonlet why <system file> <instruction> [--place <placement>] [--width <columns>]
  moonlet topo <.topo.moonlet file> …
  moonlet logical [--format] <logical file>
  moonlet compile <placement> [-o <new system file>] [--print-after <pass>|all] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]
  moonlet compile --check <placement>
  moonlet compile --list-passes
  moonlet same <placement> <system file> [--assume <instruction>] …
  moonlet follow <system file> <folder with logs> [--inputs <folder>]
  moonlet split <system file> -o <new folder>
  moonlet join <folder>
  moonlet build <folder> -o <new folder> [--moonlet <folder>]
  moonlet run <folder> --inputs <folder> --results <new folder> [--built <folder>] [--device-program <kind>=<file>] … [--record <new folder>] [--timeout <seconds>]
  moonlet run <folder> --inputs <folder> --results <folder> --device <number> --join <address> [--record <folder>] [--timeout <seconds>]
  moonlet run <folder> --inputs <folder> --results <folder> --device <number> --replay <recording>
  moonlet compare <reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]
  moonlet time <folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]";

/// A command has at most one of these.
const REPEATED: [&str; 2] = ["--device-program", "--assume"];

/// Named arguments, and the rest.
struct Args {
    named: BTreeMap<String, String>,
    /// The values of an option that can be given several times.
    repeated: Vec<String>,
    rest: Vec<String>,
}

fn args(allowed: &[&str]) -> Result<Args, Error> {
    let mut a = Args { named: BTreeMap::new(), repeated: vec![], rest: vec![] };
    let mut it = std::env::args().skip(2);
    while let Some(x) = it.next() {
        if !x.starts_with('-') {
            a.rest.push(x);
        } else if !allowed.contains(&x.as_str()) {
            return Err(Error::Usage);
        } else {
            let v = it.next().ok_or(Error::Usage)?;
            if REPEATED.contains(&x.as_str()) {
                a.repeated.push(v);
            } else {
                a.named.insert(x, v);
            }
        }
    }
    Ok(a)
}

fn read(p: &Path) -> Result<String, Error> {
    std::fs::read_to_string(p).map_err(Error::io(p))
}

fn topology(p: &str) -> Result<Topology, Error> {
    Ok(Topology::parse(p, &read(Path::new(p))?)?)
}

/// A mistake in the content is printed and gives exit code 1.
fn or_print<T>(r: Result<T, Error>) -> Option<T> {
    r.map_err(|e| eprintln!("{e}")).ok()
}

fn split() -> Result<bool, Error> {
    let a = args(&["-o"])?;
    let ([file], Some(out)) = (&a.rest[..], a.named.get("-o")) else { return Err(Error::Usage) };
    let out = Path::new(out);
    if out.exists() {
        return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
    }
    let Some(files) = or_print(moonlet_split::split(&read(Path::new(file))?).map_err(Error::file(file))) else { return Ok(false) };
    write_folder(out, &files)?;
    let names: Vec<_> = files.keys().map(|n| n.as_str()).collect();
    println!("{}: {}", out.display(), names.join(" "));
    Ok(true)
}

fn join() -> Result<bool, Error> {
    let a = args(&[])?;
    let [dir] = &a.rest[..] else { return Err(Error::Usage) };
    let files = read_folder(dir)?;
    let joined = or_print(moonlet_split::join(&files).map_err(Error::file(dir)));
    joined.iter().for_each(|text| print!("{text}"));
    Ok(joined.is_some())
}

fn run() -> Result<bool, Error> {
    let a = args(&[&moonlet_device::DEVICE[..], &["--built", "--device-program", compare::VALUES, time::TIMES, time::REPEAT]].concat())?;
    let [dir] = &a.rest[..] else { return Err(Error::Usage) };
    let watched = [compare::VALUES, time::TIMES, time::REPEAT].iter().any(|o| a.named.contains_key(*o));
    let mut others = run::DevicePrograms::new();
    for p in &a.repeated {
        let (kind, file) = p.split_once('=').and_then(|(k, f)| Some((Name::new(k)?, f))).ok_or_else(|| Error::DeviceProgram { given: p.clone() })?;
        if others.insert(kind, file.into()).is_some() {
            return Err(Error::KindTwice { given: p.clone() });
        }
    }
    let o = moonlet_device::options(&a.named, USAGE)?;
    let parts = || -> Result<Parts, Error> { Ok(Parts::read(dir, &read_folder(dir)?)?) };
    let done = match (o.device, a.named.get("--built")) {
        (None, built) if !watched => parts().and_then(|p| {
            // what the other programs do with memories is for them to say
            moonlet_device::output::say_imitated(p.devices.iter().filter(|d| !others.contains_key(&d.kind)));
            run::all(dir, &p, &o.folders, built.map(Path::new), &others)
        }),
        (Some((device, from)), None) if others.is_empty() => parts().and_then(|p| device_run(&p, device, &from, &o.folders, &a.named)).map_err(Error::device(device)),
        // one device with another program is started as that program, and only the commands that need values or times ask for them
        _ => return Err(Error::Usage),
    };
    Ok(or_print(done).is_some())
}

/// Is one device. `moonlet compare` and `moonlet time` start it with an option of their own, which says what else to write.
fn device_run(p: &Parts, device: usize, from: &Others, folders: &Folders, named: &BTreeMap<String, String>) -> Result<(), Error> {
    let program = || p.devices.get(device).map(|d| &d.program).ok_or(Error::NoDevice { devices: p.devices.len() });
    if let Some(values) = named.get(compare::VALUES) {
        let mut keep = compare::Keep::new(program()?, Path::new(values), device)?;
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| Ok(ready.watched(net, &mut keep)?))?);
    }
    if let Some(times) = named.get(time::TIMES) {
        let repeat = named.get(time::REPEAT).and_then(|n| n.parse().ok()).ok_or(Error::Together { option: time::TIMES, other: time::REPEAT })?;
        let (devices, lines) = (p.devices.len(), program()?.steps.len());
        return Ok(p.run_with(device, from, folders, &Cpu, |ready, net| time::measure(ready, net, (device, devices), lines, repeat, Path::new(times)))?);
    }
    Ok(p.run(device, from, folders, &Cpu)?)
}

/// The seeds of `--random 1,2,3`.
fn seeds(text: &str) -> Result<Vec<u64>, Error> {
    let seeds = text.split(',').map(|s| s.parse()).collect::<Result<Vec<u64>, _>>().map_err(|_| Error::Random { given: text.to_string() })?;
    if seeds.iter().enumerate().any(|(k, s)| seeds[..k].contains(s)) {
        return Err(Error::SeedTwice { given: text.to_string() });
    }
    Ok(seeds)
}

fn inputs(named: &BTreeMap<String, String>) -> Result<compare::Inputs, Error> {
    match (named.get("--inputs"), named.get("--random")) {
        (Some(folder), None) => Ok(compare::Inputs::Folder(folder.into())),
        (None, Some(s)) => seeds(s).map(compare::Inputs::Seeds),
        _ => Err(Error::Usage),
    }
}

fn compare() -> Result<bool, Error> {
    let a = args(&["--inputs", "--random", "--tolerance"])?;
    let [reference, changed] = &a.rest[..] else { return Err(Error::Usage) };
    let read = |t: &String| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| Error::Tolerance { given: t.clone() });
    let tolerance = a.named.get("--tolerance").map(read).transpose()?;
    compare::run([reference, changed], &inputs(&a.named)?, tolerance)
}

fn time() -> Result<bool, Error> {
    let a = args(&["--inputs", "--random", "--repeat"])?;
    let [system] = &a.rest[..] else { return Err(Error::Usage) };
    let repeat = a.named.get("--repeat").map_or(Ok(time::RUNS), |n| {
        n.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::Repeat { given: n.clone() })
    })?;
    let inputs = inputs(&a.named)?;
    if matches!(&inputs, compare::Inputs::Seeds(s) if s.len() != 1) {
        return Err(Error::OneSeed);
    }
    Ok(or_print(time::run(system, &inputs, repeat)).is_some())
}

fn build() -> Result<bool, Error> {
    let a = args(&["-o", "--moonlet"])?;
    let ([dir], Some(out)) = (&a.rest[..], a.named.get("-o")) else { return Err(Error::Usage) };
    let out = Path::new(out);
    if out.exists() {
        return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
    }
    let library = moonlet_codegen::Library::find(a.named.get("--moonlet").map(Path::new))?;
    let files = read_folder(dir)?;
    let Some(sources) = or_print(moonlet_codegen::sources(&files).map_err(Error::file(dir))) else { return Ok(false) };
    moonlet_device::output::say_imitated(&Parts::read(dir, &files)?.devices);
    let built = or_print(moonlet_codegen::build(&sources, &library, out).map_err(Error::from));
    built.iter().for_each(|names| println!("{}: {}", out.display(), names.join(" ")));
    Ok(built.is_some())
}

fn json(m: &BTreeMap<Rule, usize>) -> String {
    let each: Vec<_> = m.iter().map(|(r, n)| format!("\"{r}\": {n}")).collect();
    format!("{{\"n\": {}, \"rules\": {{{}}}}}", m.values().sum::<usize>(), each.join(", "))
}

fn check() -> Result<bool, Error> {
    let (options, files): (Vec<String>, Vec<String>) = std::env::args().skip(2).partition(|a| a.starts_with('-'));
    let memory = !options.is_empty();
    if files.is_empty() || options.iter().any(|o| o != "--memory") {
        return Err(Error::Usage);
    }
    let (mut instrs, mut differ, mut errors, mut bad, mut notes) = (0, 0, 0, BTreeMap::new(), BTreeMap::new());
    let count = |to: &mut BTreeMap<Rule, usize>, found: &[SystemFinding]| found.iter().for_each(|f| *to.entry(f.rule).or_default() += 1);
    for file in &files {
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
        let mut r = verify_file(&s)?;
        if memory {
            r.notes.append(&mut r.uneven);
        }
        let n = s.sections.iter().map(|s| s.program.every().len()).sum::<usize>();
        instrs += n;
        println!("{file}: {n} instructions, {} violations, {} notes", r.violations.len(), r.notes.len());
        for h in s.sections.iter().filter_map(|s| s.head.as_ref()) {
            let sent: Vec<_> = s.sent(&h.name).iter().map(|(v, by)| format!("{v} (by {by})")).collect();
            println!("  program {h} sends {}", if sent.is_empty() { "nothing".to_string() } else { sent.join(", ") });
        }
        r.violations.iter().for_each(|f| println!("  violation {f}"));
        r.notes.iter().for_each(|f| println!("  note {f}"));
        r.peaks.iter().filter(|_| memory).for_each(|p| println!("  memory {}", used(p)));
        if memory && r.peaks.is_empty() {
            let why = if s.topology.memories.is_empty() { "the topology has no memory lines" } else { "the program has violations or no instructions" };
            println!("  memory is not counted: {why}");
        }
        count(&mut bad, &r.violations);
        count(&mut notes, &r.notes);
    }
    println!(
        "{{\"files\": {}, \"instrs\": {instrs}, \"parse_errors\": {errors}, \"differ\": {differ}, \"violations\": {}, \"notes\": {}}}",
        files.len(),
        json(&bad),
        json(&notes)
    );
    Ok(bad.is_empty() && differ == 0)
}

/// `scratch: 589824 of 524288 bytes at core:m1 (line 13): product.s 262144, W.s 262144, x.s 65536`
fn used(p: &Peak) -> String {
    let of: String = p.of.iter().map(|c| format!(" {c}")).collect();
    let values = p.values.iter().map(|v| {
        let part = if v.cut { "part of " } else { "" };
        format!("{part}{} {}", v.value, if v.devices > 1 { format!("{} × {}", v.devices, v.each) } else { v.each.to_string() })
    });
    format!("{}{of}: {} of {} bytes at {} (line {}): {}", p.memory, p.bytes, p.size, p.round, p.line, values.collect::<Vec<_>>().join(", "))
}

fn show() -> Result<bool, Error> {
    let a = args(&["--device", "--width"])?;
    let [system] = &a.rest[..] else { return Err(Error::Usage) };
    let device = a.named.get("--device").map(|n| n.parse().map_err(|_| Error::DeviceNumber { given: n.clone() })).transpose()?;
    let shown = or_print(show::run(system, device, width(&a)?));
    shown.iter().for_each(|text| print!("{text}"));
    Ok(shown.is_some())
}

fn why() -> Result<bool, Error> {
    let a = args(&["--place", "--width"])?;
    let [system, id] = &a.rest[..] else { return Err(Error::Usage) };
    let w = width(&a)?;
    let placement = match a.named.get("--place") {
        Some(file) => match Sources::read(file)? {
            None => return Ok(false),
            read => read,
        },
        None => None,
    };
    let said = or_print(why::run(system, id, w, placement.as_ref()));
    said.iter().for_each(|text| print!("{text}"));
    Ok(said.is_some())
}

/// How wide a text for people may be.
fn width(a: &Args) -> Result<usize, Error> {
    a.named.get("--width").map_or(Ok(show::WIDTH), |n| n.parse().map_err(|_| Error::Width { given: n.clone() }))
}

fn topo() -> Result<bool, Error> {
    let a = args(&[])?;
    if a.rest.is_empty() {
        return Err(Error::Usage);
    }
    let mut ok = true;
    for file in &a.rest {
        match topology(file) {
            Err(e) => {
                ok = false;
                println!("cannot be read: {e}");
            }
            Ok(t) => {
                let g = t.graph()?;
                // the levels of the graph are in the same order, and have the shape
                let shapes = g.levels.iter().map(|l| l.shape.word().map_or(String::new(), |w| format!(" {w}")));
                let levels: Vec<_> = t.levels()?.levels.iter().zip(shapes).map(|(l, s)| format!("{} {} {}{s}", l.name, l.count, l.link)).collect();
                let bins: Vec<_> = g.binaries().iter().map(|b| b.to_string()).collect();
                println!("{file}: {} elements, {} links, levels: {}; binaries: {}", g.elements.len(), g.edges.len(), levels.join(", "), bins.join(" "));
                print!("{t}");
            }
        }
    }
    Ok(ok)
}

fn main() -> std::process::ExitCode {
    // a program that keeps its devices gives them their inputs itself, and nothing is written
    if std::env::args().nth(1).as_deref() == Some("run") && std::env::args().any(|a| a == moonlet_device::CALLER) {
        return moonlet_device::interpret(&Cpu);
    }
    let r = match std::env::args().nth(1).as_deref() {
        Some("compile") => compile::run(),
        Some("same") => same::run(),
        Some("follow") => follow::run(),
        Some("split") => split(),
        Some("join") => join(),
        Some("build") => build(),
        Some("run") => run(),
        Some("compare") => compare(),
        Some("time") => time(),
        Some("check") => check(),
        Some("show") => show(),
        Some("why") => why(),
        Some("topo") => topo(),
        Some("logical") => logical::run(),
        _ => Err(Error::Usage),
    };
    match r {
        Ok(clean) => std::process::exit(!clean as i32),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
