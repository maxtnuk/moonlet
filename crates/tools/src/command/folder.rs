//! `moonlet split` and `moonlet build`: folders of device programs.

use crate::{or_print, read};
use crate::bundle::{compiled_first, Call, Target, BUILT, PARTS};
use crate::error::Error;
use super::args::{Args, Opt};
use super::Command;
use super::kind::Kind;
use crate::model::Programs;
use moonlet_device::{write_folder, Parts};
use std::path::Path;

/// Where the command writes: the new folder after `-o`, or one in `output`, which can be there from the last time.
struct Goes<'a> {
    call: Call<'a>,
    new: Option<&'a str>,
    target: Target,
}

impl<'a> Goes<'a> {
    fn of(command: &'static str, args: &'a Args, system: &'a str, end: &str) -> Result<Goes<'a>, Error> {
        let new = args.get("-o");
        if let Some(path) = new.filter(|p| Path::new(p).exists()) {
            return Err(moonlet_device::Error::NotWritten { path: path.into() }.into());
        }
        Ok(Goes { call: Call { command, args, paths: vec![system] }, new, target: Target::made_from(system, command, end) })
    }

    /// `make` gives what is said about the folder.
    fn write(&self, make: impl FnOnce(&Path) -> Result<Vec<String>, Error>) -> Result<(), Error> {
        let names = match self.new {
            Some(path) => make(Path::new(path))?,
            None => self.target.fill(make).map_err(|e| if let Error::Output(e) = e { self.call.not_written(e) } else { e })?,
        };
        println!("{}: {}", self.new.map_or(self.target.path(), String::from), names.join(" "));
        Ok(())
    }
}

/// `$name` is the end of the name of the folder, as in `.parts`.
macro_rules! goes {
    ($name:literal) => {
        concat!("Without -o, the folder is output/<name of the plan>", $name, " next to the plan. It is replaced when it is made again, but not if somebody changed it.")
    };
}

pub struct Split;

impl Command for Split {
    fn name(&self) -> &'static str {
        "split"
    }
    fn about(&self) -> &'static str {
        "one program for each device"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<plan> [-o <new folder>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::value("-o", "new folder", "where the programs go, with a copy of the plan, and devices.txt, which says which device runs which")] }
    }
    fn more(&self) -> &'static str {
        concat!("Devices that do the same share one program.\n", goes!(".parts"))
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [file] = a.files(["plan"])?;
        compiled_first(self.name(), a, file, true)?;
        let goes = Goes::of(self.name(), a, file, PARTS)?;
        let Some(files) = or_print(moonlet_split::split(&read(file)?).map_err(Error::file(file))) else { return Ok(false) };
        goes.write(|out| {
            write_folder(out, &files)?;
            Ok(files.keys().cloned().collect())
        })?;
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
        &["<plan or folder of split> [-o <new folder>] [--moonlet <folder>]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("-o", "new folder", "where the executables go, with their source"),
            Opt::value("--moonlet", "folder", "the source of Moonlet, if it is not where this program was built from"),
        ] }
    }
    fn more(&self) -> &'static str {
        concat!("It needs cargo and the source of Moonlet. moonlet run --built starts the executables.\n", goes!(".built"))
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let [system] = a.files(["plan or folder"])?;
        compiled_first(self.name(), a, system, true)?;
        let goes = Goes::of(self.name(), a, system, BUILT)?;
        let library = moonlet_codegen::Library::find(a.get("--moonlet").map(Path::new))?;
        Kind::system(system)?;
        let Some(programs) = or_print(Programs::read(system)) else { return Ok(false) };
        let Some(sources) = or_print(moonlet_codegen::Sources::of(&programs.files).map_err(Error::file(system))) else { return Ok(false) };
        moonlet_device::Planned::say_imitated(&Parts::read(system, &programs.files)?.devices);
        match goes.write(|out| Ok(sources.build(&library, out)?)) {
            // an error of cargo is about the content of the plan, so the exit code is 1
            Err(e @ Error::Build(_)) => Ok(or_print::<()>(Err(e)).is_some()),
            other => other.map(|_| true),
        }
    }
}
