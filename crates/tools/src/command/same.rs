//! `moonlet same`.

use crate::error::Error;
use crate::model::Sources;
use super::args::{Args, Opt};
use super::{sound, Command};
use crate::{or_print, read};
use moonlet::System;
use moonlet_same::{Answer, Trusted, Unclear};

pub struct Same;

impl Command for Same {
    fn name(&self) -> &'static str {
        "same"
    }
    fn about(&self) -> &'static str {
        "whether a system file computes what a model says, without running it"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<placement> <system file> [--assume <instruction>] …"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::value("--assume", "instruction", "take the result of an instruction that the model does not have for the value of the model with that name").many()] }
    }
    fn more(&self) -> &'static str {
        "\
The answer is same, different or unclear, with the reason. The exit code is 0 only for same.
With --assume it also prints what these instructions must compute for that."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [placement, file] = a.files(["placement", "system file"])?;
        let Some(sources) = Sources::read(placement)? else { return Ok(false) };
        let text = read(file)?;
        // of the placement, only the model and its function are used: the system can be divided in another way
        let (flat, system) = (or_print(sources.flat(false)), or_print(System::parse(file, &text).map_err(Error::from)));
        let (Some((flat, _)), Some(system)) = (flat, system) else { return Ok(false) };
        if !sound(file, &system)? {
            return Ok(false);
        }
        let trust: Vec<&str> = a.all("--assume").iter().map(|s| s.as_str()).collect();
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
