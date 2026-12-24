//! `moonlet compare` and `moonlet time`: systems that are run to see what they compute, or how fast.

use crate::or_print;
use crate::error::Error;
use crate::trial::{compare, time, Inputs};
use super::args::{Args, Opt};
use super::Command;

pub struct Compare;

impl Command for Compare {
    fn name(&self) -> &'static str {
        "compare"
    }
    fn about(&self) -> &'static str {
        "whether two systems give the same results, by running both"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<reference system file> <changed system file> (--inputs <folder> | --random <seed>[,<seed>…]) [--tolerance <number>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--inputs", "folder", "the whole inputs, as .npy files"),
            Opt::value("--random", "seed", "random inputs, or several sets of them: 1,2,3"),
            Opt::value("--tolerance", "number", "how far a cell may be off, for a largest cell of 1"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
The exit code is 0 only if they are the same. The last line is JSON."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [reference, changed] = a.files(["reference system file", "changed system file"])?;
        let read = |t: &str| t.parse().ok().filter(|t| (0.0..1.0).contains(t)).ok_or_else(|| Error::Tolerance { given: t.to_string() });
        let tolerance = a.get("--tolerance").map(read).transpose()?;
        compare::run([reference, changed], &a.inputs()?, tolerance)
    }
}

pub struct Time;

impl Command for Time {
    fn name(&self) -> &'static str {
        "time"
    }
    fn about(&self) -> &'static str {
        "how long every instruction takes on every device, on this computer"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<folder or system file> (--inputs <folder> | --random <seed>) [--repeat <number>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--inputs", "folder", "the whole inputs, as .npy files"),
            Opt::value("--random", "seed", "random inputs"),
            Opt::value("--repeat", "number", "so many runs, 10 if this is left out"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
The last line is JSON."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [system] = a.files(["folder or system file"])?;
        let repeat = a.get("--repeat").map_or(Ok(time::RUNS), |n| {
            n.parse().ok().filter(|n| *n > 0).ok_or_else(|| Error::Repeat { given: n.to_string() })
        })?;
        let inputs = a.inputs()?;
        if matches!(&inputs, Inputs::Seeds(s) if s.len() != 1) {
            return Err(Error::OneSeed);
        }
        Ok(or_print(time::run(system, &inputs, repeat)).is_some())
    }
}
