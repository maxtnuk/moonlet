//! `moonlet compile`.

use crate::error::Error;
use crate::logical::{mistakes, show, show_all};
use crate::or_print;
use crate::sources::Sources;
use moonlet::Topology;
use moonlet_compile::{bind, check_sizes, Context, Failure, Ir, Mistake, Pipeline};
use std::path::Path;

/// Reading the logical file and calling its functions, before any pass. It can be named like a pass.
const FLATTEN: &str = "flatten";

#[derive(Default)]
struct Asked {
    file: Option<String>,
    check: bool,
    loops: bool,
    list: bool,
    times: bool,
    out: Option<String>,
    print_after: Vec<String>,
    stop_after: Option<String>,
    threads: Option<usize>,
}

impl Asked {
    fn parse() -> Option<Asked> {
        let mut a = Asked::default();
        let mut it = std::env::args().skip(2);
        while let Some(x) = it.next() {
            match x.as_str() {
                "--check" => a.check = true,
                "--list-passes" => a.list = true,
                "--loops" => a.loops = true,
                "--times" => a.times = true,
                "--print-after" => a.print_after.push(it.next()?),
                "--stop-after" if a.stop_after.is_none() => a.stop_after = Some(it.next()?),
                "--threads" if a.threads.is_none() => a.threads = Some(it.next()?.parse().ok().filter(|n| *n > 0)?),
                "-o" if a.out.is_none() => a.out = Some(it.next()?),
                _ if x.starts_with('-') || a.file.is_some() => return None,
                _ => a.file = Some(x),
            }
        }
        let compiles = a.out.is_some() || a.loops || a.times || !a.print_after.is_empty() || a.stop_after.is_some() || a.threads.is_some();
        let fits = if a.list { a.file.is_none() && !a.check && !compiles } else { a.file.is_some() && !(a.check && compiles) };
        fits.then_some(a)
    }
}

pub fn run() -> Result<bool, Error> {
    let asked = Asked::parse().ok_or(Error::Usage)?;
    let pipeline = Pipeline::standard();
    if asked.list {
        println!("{FLATTEN}: logical file → logical IR");
        pipeline.passes().iter().for_each(|p| println!("{}: {} → {}", p.name, p.from, p.to));
        return Ok(true);
    }
    let names: Vec<String> = [FLATTEN.to_string()].into_iter().chain(pipeline.passes().into_iter().map(|p| p.name)).collect();
    let known = |n: &&String| names.contains(n) || *n == "all" && asked.stop_after.as_ref() != Some(*n);
    if let Some(n) = asked.print_after.iter().chain(&asked.stop_after).find(|n| !known(n)) {
        return Err(Error::Pass { name: n.clone(), known: names });
    }
    let prints = |n: &str| asked.print_after.iter().any(|p| p == n || p == "all");

    let Some(sources) = Sources::read(&asked.file.ok_or(Error::Usage)?)? else { return Ok(false) };

    // mistakes in both files are shown, before the placement is compared with them
    let start = std::time::Instant::now();
    let flat = sources.flat();
    let flattened = start.elapsed();
    let Sources { placement, file, text, logical, logical_text, topology, topology_text } = &sources;
    let topology = Topology::parse(topology, topology_text).map_err(Error::from);
    let (Some((flat, warnings)), Some(topology)) = (or_print(flat), or_print(topology)) else { return Ok(false) };
    let in_files = |all: &[Mistake]| Error::Mistakes { shown: show_all(all, |m| m.show((file, text), (logical, logical_text))) };
    // before the warnings, which would say it again
    if asked.stop_after.as_deref() != Some(FLATTEN) && or_print(check_sizes(placement, &flat).map_err(|all| in_files(&all))).is_none() {
        return Ok(false);
    }
    if !warnings.is_empty() {
        eprintln!("{}", show(&warnings, logical, logical_text));
    }
    if asked.check {
        let Some((plan, warnings)) = or_print(bind(placement, &flat, &topology).map_err(|all| mistakes(&all, file, text))) else { return Ok(false) };
        if !warnings.is_empty() {
            eprintln!("{}", show(&warnings, file, text));
        }
        print!("{plan}");
        return Ok(true);
    }

    // the result goes to standard output, everything on the way to standard error
    let print = |name: &str, ir: &dyn std::fmt::Display| {
        if prints(name) {
            eprintln!("# after {name}\n{}\n", ir.to_string().trim_end());
        }
    };
    print(FLATTEN, &flat);
    let mut times = vec![(FLATTEN.to_string(), flattened)];
    let ir = if asked.stop_after.as_deref() == Some(FLATTEN) {
        Ir::Logical(flat)
    } else {
        let cx = Context { threads: asked.threads.unwrap_or(1), loops: asked.loops, ..Context::new(placement.clone(), topology) };
        let done = pipeline.watch(&cx, flat, asked.stop_after.as_deref(), &mut |name, ir| print(name, ir));
        let done = done.map_err(|e| match e {
            Failure::Problems { problems, .. } => in_files(&problems),
            other => Error::file(file)(other),
        });
        let Some(done) = or_print(done) else { return Ok(false) };
        if !done.warnings.is_empty() {
            eprintln!("{}", show(&done.warnings, file, text));
        }
        times.extend(done.times);
        done.ir
    };
    if asked.times {
        times.iter().for_each(|(n, t)| eprintln!("{n}: {:.3} ms", t.as_secs_f64() * 1e3));
    }
    match &asked.out {
        Some(out) if Path::new(out).exists() => return Err(moonlet_device::Error::NotWritten { path: out.into() }.into()),
        Some(out) => std::fs::write(out, ir.to_string()).map_err(Error::io(out))?,
        None => print!("{ir}"),
    }
    Ok(true)
}
