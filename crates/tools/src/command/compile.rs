use crate::bundle::{Call, Target, PLACE, TOPO};
use crate::error::Error;
use crate::or_print;
use super::args::{Args, Opt};
use super::Command;
use crate::model::{show_all, Sources};
use moonlet::System;
use moonlet_compile::pass::Done;
use moonlet_compile::{Context, Failure, Ir, Pipeline};
use moonlet_logical::flat::Compute;
use moonlet_logical::Flat;
use moonlet_same::{Answer, Unclear};
use std::fmt::Display;
use std::path::Path;
use std::time::{Duration, Instant};

/// What makes the logical IR, before any pass. The options take its name like that of a pass.
const FLATTEN: &str = "flatten";

struct Asked<'a> {
    sources: Vec<&'a str>,
    loops: bool,
    list: bool,
    times: bool,
    out: Option<&'a str>,
    print_after: &'a [String],
    stop_after: Option<&'a str>,
    threads: Option<usize>,
    /// The result is not compared with the model.
    no_same: bool,
}

impl Asked<'_> {
    fn of(a: &Args) -> Result<Asked<'_>, Error> {
        let list = a.has("--list-passes");
        if list && let Some(o) = a.options().find(|o| *o != "--list-passes") {
            return Err(Error::Usage { why: format!("`--list-passes` and `{o}` do not go together") });
        }
        let sources = if list { a.files([]).map(|[]| vec![])? } else { a.some("folder")?.iter().map(|f| f.as_str()).collect() };
        let threads = a.get("--threads").map(|n| n.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::Threads { given: n.to_string() })).transpose()?;
        Ok(Asked {
            sources, list, threads,
            loops: a.has("--loops"), times: a.has("--times"), no_same: a.has("--no-same"),
            out: a.get("-o"), print_after: a.all("--print-after"), stop_after: a.get("--stop-after"),
        })
    }

    fn names_are_known(&self, pipeline: &Pipeline) -> Result<(), Error> {
        let names: Vec<String> = [FLATTEN.to_string()].into_iter().chain(pipeline.passes().into_iter().map(|p| p.name)).collect();
        let known = |n: &str| names.iter().any(|k| k == n) || n == "all" && self.stop_after != Some("all");
        match self.print_after.iter().map(|n| n.as_str()).chain(self.stop_after).find(|n| !known(n)) {
            Some(n) => Err(Error::Pass { name: n.to_string(), known: names }),
            None => Ok(()),
        }
    }

    /// `None` if nobody asked for the program after this pass.
    fn shown(&self, name: &str, ir: &dyn Display) -> Option<String> {
        self.print_after.iter().any(|p| p == name || p == "all").then(|| format!("# after {name}\n{}\n", ir.to_string().trim_end()))
    }

    fn write(&self, ir: &Ir, target: Option<Target>, call: &Call) -> Result<(), Error> {
        match (self.out, target) {
            (Some("-"), _) => print!("{ir}"),
            (Some(out), _) if Path::new(out).exists() => return Err(moonlet_device::Error::NotWritten { path: out.into() }.into()),
            (Some(out), _) => std::fs::write(out, ir.to_string()).map_err(Error::io(out))?,
            // what a pass before the last one gives is no plan, and only somebody who looks at it wants it
            (None, Some(target)) if matches!(ir, Ir::System(_)) => {
                target.write(&ir.to_string()).map_err(|e| call.not_written(e))?;
                println!("{}", target.path());
            }
            (None, _) => print!("{ir}"),
        }
        Ok(())
    }
}

pub struct Compile;

impl Command for Compile {
    fn name(&self) -> &'static str {
        "compile"
    }
    fn about(&self) -> &'static str {
        "a plan from a model, a topology and a placement"
    }
    fn usage(&self) -> &'static [&'static str] {
        &[
            "<folder> [--topo <name>] [--place <name>] [-o <new plan>] [--print-after <pass>] … [--stop-after <pass>] [--loops] [--times] [--threads <number>] [--no-same]",
            "<model> <topology> <placement> …",
            "--list-passes",
        ]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            TOPO,
            PLACE,
            Opt::value("-o", "new plan", "where it goes, or - to print it; for a folder, output/<placement>.system.moonlet in it if this is left out"),
            Opt::value("--print-after", "pass", "also print the program after this pass, or after all").many(),
            Opt::value("--stop-after", "pass", "give the program after this pass"),
            Opt::flag("--loops", "keep layers that are alike as a loop"),
            Opt::flag("--times", "how long every pass takes"),
            Opt::value("--threads", "number", "for compiling; the result does not depend on it"),
            Opt::flag("--no-same", "do not compare the result with the model"),
            Opt::flag("--list-passes", "the names of the passes"),
        ] }
    }
    fn more(&self) -> &'static str {
        r#"A folder has one model, and topologies and placements for it. The ends of the names say what each file is:
  <name>.logical.moonlet  the model: what is computed
  <name>.topo.moonlet     a topology: which devices there are. If there are several, --topo <name> says which
  <name>.place.moonlet    a placement: what is divided over which devices. If there are several, --place <name> says which
Files in folders below are not read. The three files can also be given themselves, in any order.

The result is compared with the model as moonlet same does. If it computes something else it is not written, and if that cannot be told there is a warning.
What happens on the way goes to the standard error.

The plan of a folder goes into the folder output in it, as <placement>.system.moonlet, or as <placement>.<topology>.system.moonlet if there are several
topologies and this one has another name. The name of the file is printed. It is replaced when it is compiled again, but not if somebody changed it.
The plan of three files is printed."#
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let asked = Asked::of(a)?;
        let pipeline = Pipeline::standard();
        if asked.list {
            println!("{FLATTEN}: logical file → logical IR");
            pipeline.passes().iter().for_each(|p| println!("{}: {} → {}", p.name, p.from, p.to));
            return Ok(true);
        }
        asked.names_are_known(&pipeline)?;
        let call = Call { command: self.name(), args: a, paths: asked.sources.clone() };
        let (sources, target) = call.sources_and_target()?;

        // mistakes in both files are shown, before the placement is compared with them
        let start = Instant::now();
        let flat = sources.flat(asked.loops);
        let flattened = start.elapsed();
        let (Some((flat, warnings)), Some(topology)) = (or_print(flat), or_print(sources.topology())) else { return Ok(false) };
        // before the warnings, which would say it again
        if asked.stop_after != Some(FLATTEN) && or_print(sources.check_sizes(&flat)).is_none() {
            return Ok(false);
        }
        if !warnings.is_empty() {
            eprintln!("{}", sources.logical.show(&warnings));
        }
        let mut times = vec![(FLATTEN.to_string(), flattened)];
        let ir = if asked.stop_after == Some(FLATTEN) {
            asked.shown(FLATTEN, &flat).iter().for_each(|text| eprintln!("{text}"));
            Ir::Logical(flat)
        } else {
            let cx = Context { threads: asked.threads.unwrap_or(1), loops: asked.loops, ..Context::new(sources.placement.clone(), topology) };
            let Some(ir) = (Passes { asked: &asked, pipeline: &pipeline, sources: &sources, cx }).compile(flat, &mut times) else { return Ok(false) };
            ir
        };
        if asked.times {
            times.iter().for_each(|(n, t)| eprintln!("{n}: {:.3} ms", t.as_secs_f64() * 1e3));
        }
        asked.write(&ir, target, &call)?;
        Ok(true)
    }
}

/// The result goes to the standard output, and everything on the way to the standard error.
struct Passes<'a> {
    asked: &'a Asked<'a>,
    pipeline: &'a Pipeline,
    sources: &'a Sources,
    cx: Context,
}

impl Passes<'_> {
    /// `None` for a mistake, which is printed.
    fn compile(&self, flat: Flat, times: &mut Vec<(String, Duration)>) -> Option<Ir> {
        let (done, shown, model) = self.run_with_loops(flat);
        shown.iter().for_each(|text| eprintln!("{text}"));
        let Sources { file, logical, .. } = self.sources;
        let done = or_print(done.map_err(|e| self.sources.failed(e)))?;
        if !done.warnings.is_empty() {
            eprintln!("{}", file.show(&done.warnings));
        }
        if !done.gathers.is_empty() {
            eprintln!("{}", show_all(&done.gathers, |g| g.show(&logical.name, &logical.text)));
        }
        times.extend(done.times);
        if let Ir::System(system) = &done.ir && !self.asked.no_same {
            let start = Instant::now();
            let unclear = match &model {
                Ok(model) => or_print(self.sources.fits(model, system))?,
                Err(e) => Some(format!("the result was not compared with the model, which cannot be written out: {e}")),
            };
            times.push(("same".to_string(), start.elapsed()));
            unclear.iter().for_each(|why| eprintln!("{}: warning: {why}", file.name));
        }
        Some(done.ir)
    }

    /// Layers that cannot stay a loop are written one by one. The third result is the model as every other command reads it: with all layers
    /// written out.
    fn run_with_loops(&self, flat: Flat) -> (Result<Done, Failure>, Vec<String>, Result<Flat, Error>) {
        let (done, shown) = self.run(&flat);
        if !has_loops(&flat) {
            return (done, shown, Ok(flat));
        }
        let model = self.sources.flat(false).map(|(flat, _)| flat);
        if let (Err(Failure::Problems { problems, .. }), Ok(written_out)) = (&done, &model) {
            let why = problems.first().map_or(String::new(), |m| m.problem.message.clone());
            let (done, shown) = self.run(written_out);
            if done.is_ok() {
                eprintln!("{}: warning: layers are written one by one and not as a loop: {why}", self.sources.file.name);
            }
            return (done, shown, model);
        }
        (done, shown, model)
    }

    /// Also returns what `--print-after` asks for.
    fn run(&self, flat: &Flat) -> (Result<Done, Failure>, Vec<String>) {
        let mut shown: Vec<String> = self.asked.shown(FLATTEN, flat).into_iter().collect();
        let done = self.pipeline.watch(&self.cx, flat.clone(), self.asked.stop_after, &mut |name, ir| shown.extend(self.asked.shown(name, ir)));
        (done, shown)
    }
}

/// Whether layers are written as a loop because the model was read with [`moonlet_logical::Options::loops`].
fn has_loops(flat: &Flat) -> bool {
    flat.functions.iter().flat_map(|f| &f.steps).any(|s| matches!(s.compute, Compute::Loop { .. }))
}

impl Sources {
    /// As `moonlet compile` makes it: compared with the model. Warnings go to the standard error.
    pub fn system(&self) -> Result<System, Error> {
        let (flat, warnings) = self.flat(false)?;
        self.check_sizes(&flat)?;
        let done = Pipeline::standard().run(&Context::new(self.placement.clone(), self.topology()?), flat.clone(), None).map_err(|e| self.failed(e))?;
        let Ir::System(system) = done.ir else { unreachable!("the last pass makes a plan") };
        if !warnings.is_empty() {
            eprintln!("{}", self.logical.show(&warnings));
        }
        if !done.warnings.is_empty() {
            eprintln!("{}", self.file.show(&done.warnings));
        }
        self.fits(&flat, &system)?.iter().for_each(|why| eprintln!("{}: warning: {why}", self.file.name));
        Ok(system)
    }

    fn failed(&self, e: Failure) -> Error {
        match e {
            Failure::Problems { problems, .. } => self.mistakes(&problems),
            other => Error::file(&self.file.name)(other),
        }
    }

    /// An error if the system computes something else than the model, and a text if that cannot be told.
    fn fits(&self, flat: &Flat, system: &System) -> Result<Option<String>, Error> {
        match self.same(flat, system, &[]) {
            Ok(Answer::Same(_)) => Ok(None),
            Ok(Answer::Different(d)) => Err(Error::Miscompiled { shown: d.problem.show(&self.logical.name, &self.logical.text).trim_end().to_string() }),
            // without pieces, the compiler writes the lines of the model, so there is no other way that could be right too
            Err(Unclear::Unproven(d)) if self.placement.time().is_none() => Err(Error::Miscompiled { shown: d.problem.show(&self.logical.name, &self.logical.text).trim_end().to_string() }),
            Err(why) if why.is_broken() => Err(Error::Miscompiled { shown: why.to_string() }),
            Err(why) => Ok(Some(format!("the result was not compared with the model: {why}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::Folder;
    use test_case::test_case;

    /// The compiler makes none of these from the model, so the texts are written by hand.
    #[test_case("two-products", false => String::new(); "the same")]
    #[test_case("two-products-in-one", false => "Ok: the result was not compared with the model: chip:c1: nothing says what `chain` computes. The model does not have it"; "not known")]
    #[test_case("two-products-wrong", false => "Err: the result does not compute what the model says, which is a mistake of the compiler and not of the input. It is not written; `--no-same` writes it"; "different")]
    #[test_case("two-products", true => "Err: the result does not compute what the model says, which is a mistake of the compiler and not of the input. It is not written; `--no-same` writes it"; "a line that the model does not have, although it changes nothing")]
    fn the_model_and_the_result(name: &str, longer: bool) -> String {
        let at = |file: &str| format!("{}/../../examples/{file}", env!("CARGO_MANIFEST_DIR"));
        let sources = Sources::of(&Folder::read(&at("two-products")).unwrap().pool.fits()[0]).unwrap();
        let mut text = std::fs::read_to_string(at(&format!("{name}.system.moonlet"))).unwrap();
        if longer {
            text = text.replace("  return y", "  chip:e1: scale y[tok, c] by=1 → z : {tok:8, c:5} f64 ^  after(chip:m3)\n  return z");
        }
        let system = System::parse(name, &text).unwrap();
        match sources.fits(&sources.flat(false).unwrap().0, &system) {
            Ok(why) => why.map_or(String::new(), |w| format!("Ok: {w}")),
            Err(e) => format!("Err: {}", e.to_string().lines().next().unwrap()),
        }
    }
}
