//! `moonlet same`: a system next to a model, which nothing has to be run for, or next to another system.

use crate::bundle::{quoted, Call, PLACE, PLACEMENT, TOPO, TOPOLOGY};
use crate::error::Error;
use super::args::{Args, Opt};
use super::kind::Kind;
use super::{sound, Command};
use crate::say::{self, Say, JSON};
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
        "whether a plan computes what a model says, or what another plan does"
    }
    fn usage(&self) -> &'static [&'static str] {
        &[
            "<folder> <plan> [--topo <name>] [--place <name>] [--assume <instruction>] …",
            "<model> <topology> <placement> <plan> [--assume <instruction>] …",
            "<reference plan> <changed plan> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>] [--json]",
        ]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            TOPO,
            PLACE,
            Opt::value("--assume", "instruction", "take the result of an instruction that the model does not have for the value of the model with that name").many(),
            Opt::value("--inputs", "folder", "the whole inputs, as .npy files"),
            Opt::value("--random", "seed", "random inputs, or several sets of them: 1,2,3"),
            Opt::value("--tolerance", "number", "how far a cell may be off, for a largest cell of 1"),
            say::OPTION,
        ] }
    }
    fn more(&self) -> &'static str {
        "\
With a folder that has a model, or with the files that moonlet compile takes: the plan is compared with the model, without running anything. The answer is same, different or unclear, with the reason. The exit code is 0 only for same.
With --assume it also prints what these instructions must compute for that.
With two plans: both are run, so equal results are no proof. The answer is looks equal, different, nothing proven or not compared. The exit code is 0 only for looks equal."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let files = a.some("folder or reference plan")?;
        let kinds = files.iter().map(|f| Kind::of(f)).collect::<Result<Vec<_>, _>>()?;
        if let Some((file, kind)) = files.iter().zip(&kinds).find(|(_, k)| **k == Kind::Run) {
            return Err(Error::OtherKind { file: file.clone(), kind: kind.name(), wanted: "a model or a plan. moonlet follow compares it with a plan" });
        }
        let wrong = |why: String| Err(Error::Usage { why });
        // the options that only the other way of calling takes
        let model = kinds.iter().any(|k| *k != Kind::System);
        let (what, others): (_, &[&str]) = if model { ("a model", &["--inputs", "--random", "--tolerance", JSON]) } else { ("two plans", &["--assume", TOPOLOGY, PLACEMENT]) };
        if let Some(o) = others.iter().find(|o| a.given(o)) {
            let why = if *o == JSON { "the answer is only text" } else if model { "nothing is run" } else { "there is no model" };
            return wrong(format!("`{o}` does not go with {what}: {why}"));
        }
        if model {
            let (plans, sources): (Vec<_>, Vec<_>) = files.iter().map(|f| f.as_str()).zip(&kinds).partition(|(_, k)| **k == Kind::System);
            let [(plan, _)] = plans[..] else {
                return wrong(if plans.is_empty() { "`<plan>` is missing".to_string() } else { format!("a model is compared with one plan, and there are {}", plans.len()) });
            };
            let call = Call { command: self.name(), args: a, paths: sources.into_iter().map(|s| s.0).collect() };
            return with_model(&call, plan, a.all("--assume"));
        }
        let [first, file] = a.files(["reference plan", "plan"])?;
        if !a.given("--inputs") && !a.given("--random") {
            return wrong("two plans are compared by running both. Say with which inputs: `--random 1`, or `--inputs <folder>`".to_string());
        }
        let read = |t: &str| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| Error::Tolerance { given: t.to_string() });
        let tolerance = a.get("--tolerance").map(read).transpose()?;
        compare::run([first, file], &a.inputs()?, tolerance, Say { json: a.has(JSON) })
    }
}

/// The name, in the help, of a plan that a person compiles from the model to run it next to the other one.
const MADE: &str = "of-the-model.system.moonlet";

fn with_model(call: &Call, file: &str, assumed: &[String]) -> Result<bool, Error> {
    let sources = call.sources()?;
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
        Err(Unclear::Unproven(d)) => {
            let mut problem = d.problem.clone();
            problem.help.push("nothing proves that the result is another one: it can be computed in another way".into());
            problem.help.push(format!("running both can tell, also with smaller sizes: `{} && moonlet same {MADE} {} --random 1,2,3`", call.compile(MADE), quoted(file)).into());
            print!("unclear\n{}", problem.show(&sources.logical.name, &sources.logical.text));
        }
        Err(e) => {
            println!("unclear\n{file}: {e}");
            if let Unclear::Op { op, .. } = e {
                println!("  help: if its result has the name of a value of the model, --assume {op} takes it for that value and compares the rest");
            }
        }
    }
    Ok(matches!(answer, Ok(Answer::Same(_))))
}

/// The instructions that were trusted, on which the answer `same` rests.
fn if_so(trusted: &[Trusted]) -> String {
    let mut s = String::from(if trusted.is_empty() { "\n" } else { ", if this is what these instructions compute, which was not checked:\n" });
    for t in trusted {
        let lines = if t.lines == 1 { String::new() } else { format!(" and {} more", t.lines - 1) };
        s += &format!("\n{} at {}{lines}\n", t.op, t.first);
        t.function.lines().for_each(|l| s += &format!("  {l}\n"));
    }
    s
}
