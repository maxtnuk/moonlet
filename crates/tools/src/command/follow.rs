use crate::bundle::compiled_first;
use crate::error::Error;
use super::args::{Args, Opt};
use super::{sound, Command};
use crate::{or_print, read};
use moonlet::System;
use moonlet_follow::folder::{compare, Given, Kind};
use std::path::Path;

const INPUTS: &str = "--inputs";

pub struct Follow;

impl Command for Follow {
    fn name(&self) -> &'static str {
        "follow"
    }
    fn about(&self) -> &'static str {
        "whether a run in PyTorch did what a plan says"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<plan> <recording> [--inputs <folder>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::value(INPUTS, "folder", "the whole inputs, as .npy files: also compares the cells")] }
    }
    fn more(&self) -> &'static str {
        "\
The answer is matches, different, looks equal or unclear, and which rank does something else at which line of its source.
A recording is a folder that moonlet.torch.Recorder of the Python package writes. The exit code is 0 only for matches without a condition, which needs --inputs."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [file, folder] = a.files(["plan", "recording"])?;
        compiled_first(self.name(), a, file, true)?;
        let text = read(file)?;
        let Some(system) = or_print(System::parse(file, &text).map_err(Error::from)) else { return Ok(false) };
        if !sound(file, &system)? {
            return Ok(false);
        }
        let compared = compare(&system, Path::new(folder), a.get(INPUTS).map(|f| Given::Folder(Path::new(f))), INPUTS)?;
        println!("{compared}");
        Ok(compared.kind == Kind::Matches)
    }
}
