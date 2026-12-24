//! `moonlet split`, `moonlet join` and `moonlet build`: folders of device programs.

use crate::{or_print, read};
use crate::error::Error;
use super::args::{Args, Opt};
use super::Command;
use moonlet_device::{read_folder, write_folder, Parts};
use std::path::Path;

pub struct Split;

impl Command for Split {
    fn name(&self) -> &'static str {
        "split"
    }
    fn about(&self) -> &'static str {
        "one program for each device"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<system file> -o <new folder>"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::value("-o", "new folder", "where the programs go, with a copy of the system file and a plan of who runs what")] }
    }
    fn more(&self) -> &'static str {
        "\
Devices that do the same share one program."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let ([file], out) = (a.files(["system file"])?, Path::new(a.need("-o")?));
        if out.exists() {
            return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
        }
        let Some(files) = or_print(moonlet_split::split(&read(file)?).map_err(Error::file(file))) else { return Ok(false) };
        write_folder(out, &files)?;
        let names: Vec<_> = files.keys().map(|n| n.as_str()).collect();
        println!("{}: {}", out.display(), names.join(" "));
        Ok(true)
    }
}

pub struct Join;

impl Command for Join {
    fn name(&self) -> &'static str {
        "join"
    }
    fn about(&self) -> &'static str {
        "the system file that a folder of split makes"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<folder>"]
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [dir] = a.files(["folder"])?;
        let files = read_folder(dir)?;
        let joined = or_print(moonlet_split::join(&files).map_err(Error::file(dir)));
        joined.iter().for_each(|text| print!("{text}"));
        Ok(joined.is_some())
    }
}

pub struct Build;

impl Command for Build {
    fn name(&self) -> &'static str {
        "build"
    }
    fn about(&self) -> &'static str {
        "an executable from each program of a folder of split"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<folder> -o <new folder> [--moonlet <folder>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("-o", "new folder", "where the executables go, with their source"),
            Opt::value("--moonlet", "folder", "the source of Moonlet, if it is not where this program was built from"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
It needs cargo and the source of Moonlet."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let ([dir], out) = (a.files(["folder"])?, Path::new(a.need("-o")?));
        if out.exists() {
            return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
        }
        let library = moonlet_codegen::Library::find(a.get("--moonlet").map(Path::new))?;
        let files = read_folder(dir)?;
        let Some(sources) = or_print(moonlet_codegen::Sources::of(&files).map_err(Error::file(dir))) else { return Ok(false) };
        moonlet_device::Planned::say_imitated(&Parts::read(dir, &files)?.devices);
        let built = or_print(sources.build(&library, out).map_err(Error::from));
        built.iter().for_each(|names| println!("{}: {}", out.display(), names.join(" ")));
        Ok(built.is_some())
    }
}
