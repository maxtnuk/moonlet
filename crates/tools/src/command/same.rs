//! `moonlet same`: a system next to a model, which nothing has to be run for, or next to another system.

use crate::error::Error;
use crate::model::Sources;
use super::args::{Args, Opt};
use super::kind::Kind;
use super::{sound, Command};
use crate::trial::compare;
use crate::{or_print, read};
use moonlet::System;
use moonlet_same::{Answer, Trusted, Unclear};

pub struct Same;

impl Command for Same {
    fn name(&self) -> &'static str {
        "same"
    }
    fn about(&self) -> &'static str {
        "whether a system computes what a model says, or what another system does"
    }
    fn usage(&self) -> &'static [&'static str] {
        &[
            "<placement> <system file> [--assume <instruction>] …",
            "<reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]",
        ]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--assume", "instruction", "take the result of an instruction that the model does not have for the value of the model with that name").many(),
            Opt::value("--inputs", "folder", "the whole inputs, as .npy files"),
            Opt::value("--random", "seed", "random inputs, or several sets of them: 1,2,3"),
            Opt::value("--tolerance", "number", "how far a cell may be off, for a largest cell of 1"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
With a placement: compared with its model, without running anything. The answer is same, different or unclear, with the reason. The exit code is 0 only for same.
With --assume it also prints what these instructions must compute for that.
With two systems: both are run, so equal results are no proof. The answer is looks equal, different, nothing proven or not compared. The exit code is 0 only for looks equal. The last line is JSON."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [first, file] = a.files(["placement or reference system file", "system file"])?;
        let (kind, second) = (Kind::of(first)?, Kind::of(file)?);
        let wrong = |why: String| Err(Error::Usage { why });
        // what the other way takes
        let (what, others): (_, &[&str]) = match kind {
            Kind::Placement => ("a placement", &["--inputs", "--random", "--tolerance"]),
            Kind::System => ("two systems", &["--assume"]),
            _ => return wrong(format!("{first} is {}. A placement or a system file comes first, and then the system file to compare with it", kind.name())),
        };
        if second != Kind::System {
            return wrong(format!("{file} is {}, and not a system file. The system file to compare comes last", second.name()));
        }
        if let Some(o) = others.iter().find(|o| a.given(o)) {
            return wrong(format!("{o} does not go with {what}: {}", if kind == Kind::Placement { "nothing is run" } else { "there is no model" }));
        }
        if kind == Kind::Placement {
            return with_model(first, file, a.all("--assume"));
        }
        if !a.given("--inputs") && !a.given("--random") {
            return wrong("two systems are compared by running both. Say with which inputs: --random 1, or --inputs <folder>".to_string());
        }
        let read = |t: &str| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| Error::Tolerance { given: t.to_string() });
        let tolerance = a.get("--tolerance").map(read).transpose()?;
        compare::run([first, file], &a.inputs()?, tolerance)
    }
}

/// Whether a system computes what the model of a placement says.
fn with_model(placement: &str, file: &str, assumed: &[String]) -> Result<bool, Error> {
    let sources = Sources::read(placement)?;
    let text = read(file)?;
    // of the placement, only the model and its function are used: the system can be divided in another way
    let (flat, system) = (or_print(sources.flat(false)), or_print(System::parse(file, &text).map_err(Error::from)));
    let (Some((flat, _)), Some(system)) = (flat, system) else { return Ok(false) };
    if !sound(file, &system)? {
        return Ok(false);
    }
    let trust: Vec<&str> = assumed.iter().map(|s| s.as_str()).collect();
    let answer = sources.same(&flat, &system, &trust);
    match &answer {
        Ok(Answer::Same(same)) => {
            print!("same{}", if_so(&same.trusted));
            same.divided.iter().for_each(|(v, ty)| println!("  the result {v} is in pieces, which together are the value of the model: {ty}"));
        }
        Ok(Answer::Different(d)) => print!("different\n{}", d.problem.show(&sources.logical.name, &sources.logical.text)),
        Err(e) => {
            println!("unclear\n{file}: {e}");
            if let Unclear::Op { op, .. } = e {
                println!("  help: if its result has the name of a value of the model, --assume {op} takes it for that value and compares the rest");
            }
        }
    }
    Ok(matches!(answer, Ok(Answer::Same(_))))
}

/// What the answer rests on.
fn if_so(trusted: &[Trusted]) -> String {
    let mut s = String::from(if trusted.is_empty() { "\n" } else { ", if this is what these instructions compute, which was not checked:\n" });
    for t in trusted {
        let lines = if t.lines == 1 { String::new() } else { format!(" and {} more", t.lines - 1) };
        s += &format!("\n{} at {}{lines}\n", t.op, t.first);
        t.function.lines().for_each(|l| s += &format!("  {l}\n"));
    }
    s
}
