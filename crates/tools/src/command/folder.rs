//! `moonlet split` and `moonlet build`: folders of device programs.

use crate::{or_print, read};
use crate::bundle::compiled_first;
use crate::error::Error;
use super::args::{Args, Opt};
use super::Command;
use super::kind::Kind;
use crate::model::Programs;
use moonlet_device::{write_folder, Parts};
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
        &["<plan> -o <new folder>"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::value("-o", "new folder", "where the programs go, with a copy of the plan, and run.plan, which says who runs what")] }
    }
    fn more(&self) -> &'static str {
        "\
Devices that do the same share one program."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [file] = a.files(["plan"])?;
        compiled_first(self.name(), a, file, a.given("-o"))?;
        let out = Path::new(a.need("-o")?);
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

pub struct Build;

impl Command for Build {
    fn name(&self) -> &'static str {
        "build"
    }
    fn about(&self) -> &'static str {
        "an executable for each device; those that do the same share one"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<plan or folder> -o <new folder> [--moonlet <folder>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("-o", "new folder", "where the executables go, with their source"),
            Opt::value("--moonlet", "folder", "the source of Moonlet, if it is not where this program was built from"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
It needs cargo and the source of Moonlet. moonlet run --built starts the executables."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [system] = a.files(["plan or folder"])?;
        compiled_first(self.name(), a, system, a.given("-o"))?;
        let out = Path::new(a.need("-o")?);
        if out.exists() {
            return Err(moonlet_device::Error::NotWritten { path: out.into() }.into());
        }
        let library = moonlet_codegen::Library::find(a.get("--moonlet").map(Path::new))?;
        Kind::system(system)?;
        let Some(programs) = or_print(Programs::read(system)) else { return Ok(false) };
        let Some(sources) = or_print(moonlet_codegen::Sources::of(&programs.files).map_err(Error::file(system))) else { return Ok(false) };
        moonlet_device::Planned::say_imitated(&Parts::read(system, &programs.files)?.devices);
        let built = or_print(sources.build(&library, out).map_err(Error::from));
        built.iter().for_each(|names| println!("{}: {}", out.display(), names.join(" ")));
        Ok(built.is_some())
    }
}
