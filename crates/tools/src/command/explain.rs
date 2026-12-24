//! `moonlet show` and `moonlet why`: a system as text for people.

use crate::{or_print, show, why};
use crate::error::Error;
use crate::model::Sources;
use super::args::{Args, Opt, WIDTH};
use super::Command;

pub struct Show;

impl Command for Show {
    fn name(&self) -> &'static str {
        "show"
    }
    fn about(&self) -> &'static str {
        "what every device does: shapes, bytes, memory, and with whom it communicates"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<folder or system file> [--device <number>] [--width <columns>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--device", "number", "one device, step by step"),
            WIDTH,
        ] }
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [system] = a.files(["folder or system file"])?;
        let device = a.get("--device").map(|n| n.parse().map_err(|_| Error::DeviceNumber { given: n.to_string() })).transpose()?;
        let shown = or_print(show::run(system, device, a.width()?));
        shown.iter().for_each(|text| print!("{text}"));
        Ok(shown.is_some())
    }
}

pub struct Why;

impl Command for Why {
    fn name(&self) -> &'static str {
        "why"
    }
    fn about(&self) -> &'static str {
        "why a line communicates, such as bus:ar1"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<system file> <instruction> [--place <placement>] [--width <columns>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--place", "placement", "also in which line of it the split was asked for"),
            WIDTH,
        ] }
    }
    fn more(&self) -> &'static str {
        "\
It says what the value is like before the line, what made it so, and who needs it to be different."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [system, id] = a.files(["system file", "instruction"])?;
        let w = a.width()?;
        let placement = match a.get("--place") {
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
}
