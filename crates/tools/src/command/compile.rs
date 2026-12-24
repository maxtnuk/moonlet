//! `moonlet compile`.

use crate::error::Error;
use crate::or_print;
use crate::model::{show_all, Sources};
use moonlet::System;
use moonlet_compile::{Context, Failure, Ir, Pipeline};
use moonlet_logical::flat::Compute;
use moonlet_logical::Flat;
use moonlet_same::Answer;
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
    /// Whether the result is compared with the model.
    no_same: bool,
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
                "--no-same" => a.no_same = true,
                "--print-after" => a.print_after.push(it.next()?),
                "--stop-after" if a.stop_after.is_none() => a.stop_after = Some(it.next()?),
                "--threads" if a.threads.is_none() => a.threads = Some(it.next()?.parse().ok().filter(|n| *n > 0)?),
                "-o" if a.out.is_none() => a.out = Some(it.next()?),
                _ if x.starts_with('-') || a.file.is_some() => return None,
                _ => a.file = Some(x),
            }
        }
        let compiles = a.out.is_some() || a.loops || a.times || !a.print_after.is_empty() || a.stop_after.is_some() || a.threads.is_some() || a.no_same;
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
    let flat = sources.flat(asked.loops);
    let flattened = start.elapsed();
    let Sources { placement, file, logical, .. } = &sources;
    let (Some((flat, warnings)), Some(topology)) = (or_print(flat), or_print(sources.topology())) else { return Ok(false) };
    // before the warnings, which would say it again
    if asked.stop_after.as_deref() != Some(FLATTEN) && or_print(sources.check_sizes(&flat)).is_none() {
        return Ok(false);
    }
    if !warnings.is_empty() {
        eprintln!("{}", logical.show(&warnings));
    }
    if asked.check {
        let Some((plan, warnings)) = or_print(sources.plan(&flat, &topology)) else { return Ok(false) };
        if !warnings.is_empty() {
            eprintln!("{}", file.show(&warnings));
        }
        print!("{plan}");
        return Ok(true);
    }

    // the result goes to standard output, everything on the way to standard error
    let print = |shown: &mut Vec<String>, name: &str, ir: &dyn std::fmt::Display| {
        if prints(name) {
            shown.push(format!("# after {name}\n{}\n", ir.to_string().trim_end()));
        }
    };
    let mut times = vec![(FLATTEN.to_string(), flattened)];
    let ir = if asked.stop_after.as_deref() == Some(FLATTEN) {
        let mut shown = vec![];
        print(&mut shown, FLATTEN, &flat);
        shown.iter().for_each(|text| eprintln!("{text}"));
        Ir::Logical(flat)
    } else {
        let cx = Context { threads: asked.threads.unwrap_or(1), loops: asked.loops, ..Context::new(placement.clone(), topology) };
        let compile = |flat: &Flat| {
            let mut shown = vec![];
            print(&mut shown, FLATTEN, flat);
            let done = pipeline.watch(&cx, flat.clone(), asked.stop_after.as_deref(), &mut |name, ir| print(&mut shown, name, ir));
            (done, shown)
        };
        let (mut done, mut shown) = compile(&flat);
        let mut model = Ok(flat);
        if model.as_ref().is_ok_and(has_loops) {
            // the model as every other command reads it: with these layers written out
            model = sources.flat(false).map(|(flat, _)| flat);
            if let (Err(Failure::Problems { problems, .. }), Ok(written_out)) = (&done, &model) {
                let why = problems.first().map_or(String::new(), |m| m.problem.message.clone());
                (done, shown) = compile(written_out);
                if done.is_ok() {
                    eprintln!("{}: warning: layers are written one by one and not as a loop: {why}", file.name);
                }
            }
        }
        shown.iter().for_each(|text| eprintln!("{text}"));
        let done = done.map_err(|e| match e {
            Failure::Problems { problems, .. } => sources.mistakes(&problems),
            other => Error::file(&file.name)(other),
        });
        let Some(done) = or_print(done) else { return Ok(false) };
        if !done.warnings.is_empty() {
            eprintln!("{}", file.show(&done.warnings));
        }
        if !done.gathers.is_empty() {
            eprintln!("{}", show_all(&done.gathers, |g| g.show(&logical.name, &logical.text)));
        }
        times.extend(done.times);
        if let (Ir::System(system), false) = (&done.ir, asked.no_same) {
            let start = std::time::Instant::now();
            let fits = match &model {
                Ok(model) => or_print(sources.fits(model, system)),
                Err(e) => Some(Some(format!("the result was not compared with the model, which cannot be written out: {e}"))),
            };
            times.push(("same".to_string(), start.elapsed()));
            match fits {
                Some(None) => {}
                Some(Some(why)) => eprintln!("{}: warning: {why}", file.name),
                None => return Ok(false),
            }
        }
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

/// Whether layers are written as a loop because the model was read with [`moonlet_logical::Options::loops`].
fn has_loops(flat: &Flat) -> bool {
    flat.functions.iter().flat_map(|f| &f.steps).any(|s| matches!(s.compute, Compute::Loop { .. }))
}

impl Sources {
    /// Compares what the compiler made with the model. An error if it computes something else, and a text if that cannot be told.
    fn fits(&self, flat: &Flat, system: &System) -> Result<Option<String>, Error> {
        match self.same(flat, system, &[]) {
            Ok(Answer::Same(_)) => Ok(None),
            Ok(Answer::Different(d)) => Err(Error::Miscompiled { shown: d.problem.show(&self.logical.name, &self.logical.text).trim_end().to_string() }),
            Err(why) if why.is_broken() => Err(Error::Miscompiled { shown: why.to_string() }),
            Err(why) => Ok(Some(format!("the result was not compared with the model: {why}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    /// The compiler makes none of these from the model, so the texts are written by hand.
    #[test_case("two-products" => String::new(); "the same")]
    #[test_case("two-products-in-one" => "Ok: the result was not compared with the model: chip:c1: nothing says what chain computes. The model does not have it"; "not known")]
    #[test_case("two-products-wrong" => "Err: the result does not compute what the model says, which is a mistake of the compiler and not of the input. It is not written; --no-same writes it"; "different")]
    fn the_model_and_the_result(name: &str) -> String {
        let at = |file: &str| format!("{}/../../examples/{file}", env!("CARGO_MANIFEST_DIR"));
        let sources = Sources::read(&at("two-products.place.moonlet")).unwrap().unwrap();
        let system = System::parse(name, &std::fs::read_to_string(at(&format!("{name}.system.moonlet"))).unwrap()).unwrap();
        match sources.fits(&sources.flat(false).unwrap().0, &system) {
            Ok(why) => why.map_or(String::new(), |w| format!("Ok: {w}")),
            Err(e) => format!("Err: {}", e.to_string().lines().next().unwrap()),
        }
    }
}
