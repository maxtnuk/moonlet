//! `moonlet show`: a file or a folder of `split` as text for people, or as its canonical text.

use super::args::{Args, Opt};
use super::kind::Kind;
use super::Command;
use crate::error::Error;
use crate::model::{Found, Sources, TextFile};
use crate::{or_print, read, show, why};
use moonlet::{SystemFile, Topology};
use moonlet_compile::Placement;
use moonlet_device::read_folder;
use moonlet_logical::File;

pub struct Show;

impl Command for Show {
    fn name(&self) -> &'static str {
        "show"
    }
    fn about(&self) -> &'static str {
        "what every device does, why a line communicates, or what a model, topology or placement says"
    }
    fn usage(&self) -> &'static [&'static str] {
        &[
            "<system file or folder> [--device <number>] [--width <columns>]",
            "<system file or folder> <instruction> [--place <placement>] [--width <columns>]",
            "<model, topology or placement>",
            "<file or folder> --text",
        ]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--device", "number", "one device, step by step"),
            Opt::value("--place", "placement", "also in which line of it the split was asked for"),
            Opt::value("--width", "columns", "how wide the text may be, 80 if this is left out"),
            Opt::flag("--text", "only the text of the file in canonical form; for a folder, the system file that its programs make"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
A system file or a folder of split: what every device does, with shapes, bytes, memory, and with whom it communicates.
With the name of a line, such as bus:ar1: what the value is like before it, what made it so, and who needs it to be different.
A model: one computation in each line. A topology: its levels, binaries and text. A placement: how every axis is divided."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let (file, id) = a.file_and("file or folder", "instruction")?;
        let kind = Kind::of(file)?;
        let system = matches!(kind, Kind::System | Kind::Folder);
        let (what, fits): (&str, &[&str]) = match id {
            Some(_) if !system => return Err(Error::Usage { why: format!("{file} is {}; only a system file or a folder of split has lines to ask about", kind.name()) }),
            _ if a.has("--text") => ("--text", &["--text"]),
            Some(_) => ("one line", &["--place", "--width"]),
            None if system => ("a whole system", &["--device", "--width"]),
            None => (kind.name(), &[]),
        };
        if let Some(o) = a.options().find(|o| !fits.contains(o)).or(id.filter(|_| a.has("--text"))) {
            return Err(Error::Usage { why: format!("{o} does not go with {what}") });
        }
        let shown = match (kind, id) {
            _ if a.has("--text") => or_print(canonical(kind, file)?),
            (Kind::Model, _) => found(|f| f.flat(file))?,
            (Kind::Placement, _) => found(|f| f.plan(file))?,
            (Kind::Topology, _) => or_print(topology(file, &read(file)?)),
            (Kind::System | Kind::Folder, Some(id)) => {
                let w = a.width()?;
                let placement = a.get("--place").map(Sources::read).transpose()?;
                or_print(system_text(kind, file)?.and_then(|text| why::run(file, &text, id, w, placement.as_ref())))
            }
            (Kind::System | Kind::Folder, None) => {
                let device = a.get("--device").map(|n| n.parse().map_err(|_| Error::DeviceNumber { given: n.to_string() })).transpose()?;
                let w = a.width()?;
                let files = if kind == Kind::Folder {
                    let files = read_folder(file)?;
                    moonlet_split::join(&files).map(|_| files)
                } else {
                    moonlet_split::split(&read(file)?)
                };
                or_print(files.map_err(Error::file(file)).and_then(|files| show::run(file, &files, device, w)))
            }
        };
        shown.iter().for_each(|text| print!("{text}"));
        Ok(shown.is_some())
    }
}

/// What `make` gives as text. What it finds goes to the standard error.
fn found<T: ToString>(make: impl FnOnce(&mut Found) -> Result<Option<T>, Error>) -> Result<Option<String>, Error> {
    let mut f = Found::default();
    let made = make(&mut f)?;
    f.shown.iter().for_each(|text| eprintln!("{text}"));
    Ok(made.map(|x| x.to_string()))
}

/// The text of a system. The programs of a folder are checked against each other and against the system file, and put together. The outer
/// error is a file that cannot be opened.
fn system_text(kind: Kind, file: &str) -> Result<Result<String, Error>, Error> {
    Ok(if kind == Kind::Folder { moonlet_split::join(&read_folder(file)?).map_err(Error::file(file)) } else { Ok(read(file)?) })
}

/// The text as Moonlet prints it. The errors are as in [`system_text`].
fn canonical(kind: Kind, name: &str) -> Result<Result<String, Error>, Error> {
    if kind == Kind::Folder {
        return system_text(kind, name);
    }
    let file = TextFile::read(name.to_string())?;
    Ok(match kind {
        Kind::Model => File::parse(&file.text).map(|f| f.to_string()).map_err(|all| file.mistakes(&all)),
        Kind::Placement => Placement::parse(&file.text).map(|p| p.to_string()).map_err(|all| file.mistakes(&all)),
        Kind::Topology => Topology::parse(name, &file.text).map(|t| t.to_string()).map_err(Error::from),
        Kind::System | Kind::Folder => SystemFile::parse(name, &file.text).map(|s| s.to_string()).map_err(Error::from),
    })
}

/// A line about the levels and binaries, and the text.
fn topology(file: &str, text: &str) -> Result<String, Error> {
    let t = Topology::parse(file, text)?;
    let g = t.graph()?;
    // the levels of the graph are in the same order, and have the shape
    let shapes = g.levels.iter().map(|l| l.shape.word().map_or(String::new(), |w| format!(" {w}")));
    let levels: Vec<_> = t.levels()?.levels.iter().zip(shapes).map(|(l, s)| format!("{} {} {}{s}", l.name, l.count, l.link)).collect();
    let bins: Vec<_> = g.binaries().iter().map(|b| b.to_string()).collect();
    Ok(format!("{file}: {} elements, {} links, levels: {}; binaries: {}\n{t}", g.elements.len(), g.edges.len(), levels.join(", "), bins.join(" ")))
}
