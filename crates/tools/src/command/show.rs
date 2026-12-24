//! `moonlet show`: a file or a folder of `split` as text for people, or as its canonical text.

use super::args::{Args, Opt};
use super::kind::Kind;
use super::Command;
use crate::bundle::{Call, Folder, FROM, PLACE, PLACEMENT, TOPO, TOPOLOGY};
use crate::error::Error;
use crate::model::{Found, Programs, TextFile};
use crate::{or_print, read, show, why};
use moonlet::{System, SystemFile, Topology};
use moonlet_compile::Placement;
use moonlet_cost::models::Basic;
use moonlet_cost::Loaded;
use moonlet_view::Page;
use moonlet_device::read_folder;
use moonlet_logical::File;
use std::path::Path;

pub struct Show;

const HTML: &str = "--html";
const CONSTANTS: &str = "--constants";
const TIMES: &str = "--times";

/// How wide the reasons for a communication are on a page.
const PAGE_WIDTH: usize = 58;

impl Command for Show {
    fn name(&self) -> &'static str {
        "show"
    }
    fn about(&self) -> &'static str {
        "what every device does, why a line communicates, or what a model, topology or placement says"
    }
    fn usage(&self) -> &'static [&'static str] {
        &[
            "<plan or folder of split> [--device <number>] [--width <columns>]",
            "<plan or folder of split> <instruction> [--from <folder> [--topo <name>] [--place <name>]] [--width <columns>]",
            "<plan or folder of split> --html <file> [--constants <file>] [--times <file>] [--from <folder> [--topo <name>] [--place <name>]]",
            "<folder> [--topo <name>] [--place <name>]",
            "<model or topology>",
            "<model> <topology> <placement>",
            "<file or folder of split> --text",
        ]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[
            Opt::value("--device", "number", "one device, step by step"),
            Opt::value(FROM, "folder", "where the plan was compiled from: also in which line of the placement the split was asked for").many(),
            TOPO,
            PLACE,
            Opt::value("--width", "columns", "how wide the text may be, 80 if this is left out"),
            Opt::value(HTML, "file", "write a page for a browser instead: what every device has, and when it does what"),
            Opt::value(CONSTANTS, "file", "the speeds of the devices and links, for the times on the page; without them it only has the order"),
            Opt::value(TIMES, "file", "what moonlet run --times has printed for this plan, for measured times on the page"),
            Opt::flag("--text", "only the text of the file in canonical form; for a folder, the plan that its programs make"),
        ] }
    }
    fn more(&self) -> &'static str {
        "\
A plan or a folder of split: what every device does, with shapes, bytes, memory, and with whom it communicates.
With the name of a line, such as bus:ar1: what the value is like before it, what made it so, and who needs it to be different.
A folder with a model, topologies and placements: which of them fit together. With --topo or --place: how the placement divides every axis.
A model: one computation in each line. A topology: its levels, binaries and text."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let rest = a.some("file or folder")?;
        let (file, kind) = (rest[0].as_str(), Kind::of(&rest[0])?);
        let system = matches!(kind, Kind::System | Kind::Folder);
        // three files, or a folder with the names of two of them
        let several = !system && rest.len() > 1 && !a.has("--text") && rest[1..].iter().all(|f| Path::new(f).exists() || f.ends_with(".moonlet"));
        let placed = several || kind == Kind::Bundle && [TOPOLOGY, PLACEMENT].iter().any(|o| a.given(o));
        let id = if several { None } else { a.file_and("file or folder", "instruction")?.1 };
        let (what, fits): (&str, &[&str]) = match id {
            Some(_) if !system => return Err(Error::Usage { why: format!("{file} is {}; only a plan or a folder of split has lines to ask about", kind.name()) }),
            _ if a.has("--text") => ("--text", &["--text"]),
            Some(_) => ("one line", &[FROM, TOPOLOGY, PLACEMENT, "--width"]),
            None if system && a.given(HTML) => ("a page", &[HTML, CONSTANTS, TIMES, FROM, TOPOLOGY, PLACEMENT]),
            None if system => ("a whole plan", &["--device", "--width"]),
            None if several || kind == Kind::Bundle => ("a folder to compile", &[TOPOLOGY, PLACEMENT]),
            None => (kind.name(), &[]),
        };
        if let Some(o) = a.options().find(|o| !fits.contains(o)).or(id.filter(|_| a.has("--text"))) {
            return Err(Error::Usage { why: format!("{o} does not go with {what}") });
        }
        let call = |paths: &[String]| Call { command: self.name(), args: a, paths: paths.iter().map(|p| p.as_str()).collect() }.sources();
        let placement = || match (a.all(FROM), [TOPOLOGY, PLACEMENT].into_iter().find(|o| a.given(o))) {
            ([], Some(o)) => Err(Error::Usage { why: format!("{o} needs {FROM} <folder>: where the model, the topology and the placement are") }),
            ([], None) => Ok(None),
            (from, _) => call(from).map(Some),
        };
        let shown = match (kind, id) {
            (Kind::Bundle, _) if a.has("--text") => return Err(Error::Usage { why: format!("--text is for one file or a folder of split, and {file} is {}", kind.name()) }),
            _ if a.has("--text") => or_print(canonical(kind, file)?),
            _ if placed => found(|f| f.plan(call(rest)))?,
            (Kind::Model, _) => found(|f| f.flat(file))?,
            (Kind::Placement, _) => found(|f| f.plan(call(rest)))?,
            (Kind::Bundle, _) => Some(folder(file)?),
            (Kind::Topology, _) => or_print(topology(file, &read(file)?)),
            (Kind::System | Kind::Folder, Some(id)) => {
                let (w, placement) = (a.width()?, placement()?);
                or_print(system_text(kind, file)?.and_then(|text| why::run(file, &text, id, w, placement.as_ref())))
            }
            (Kind::System | Kind::Folder, None) if a.given(HTML) => {
                let (out, placement) = (a.need(HTML)?, placement()?);
                let speeds = a.get(CONSTANTS).map(|f| Ok::<_, Error>((f, Loaded(Basic::parse(&read(f)?).map_err(Error::file(f))?)))).transpose()?;
                let times = a.get(TIMES).map(|f| Ok::<_, Error>((f, read(f)?))).transpose()?;
                let written = |text: String| {
                    let system = System::parse(file, &text)?;
                    let mut page = Page::new(file, &system).map_err(Error::file(file))?.why(why::every(file, &text, PAGE_WIDTH, placement.as_ref())?);
                    if let Some((name, model)) = &speeds {
                        page = page.speeds(name, model);
                    }
                    if let Some((name, printed)) = &times {
                        page = page.measured(name, printed);
                    }
                    page.html().map_err(Error::file(file))
                };
                match or_print(system_text(kind, file)?.and_then(written)) {
                    Some(page) => {
                        std::fs::write(out, page).map_err(Error::io(out))?;
                        Some(format!("{out}: open it in a browser\n"))
                    }
                    None => None,
                }
            }
            (Kind::System | Kind::Folder, None) => {
                let device = a.get("--device").map(|n| n.parse().map_err(|_| Error::DeviceNumber { given: n.to_string() })).transpose()?;
                let w = a.width()?;
                let programs = Programs::read(file).and_then(|p| {
                    if kind == Kind::Folder {
                        moonlet_split::join(&p.files).map_err(Error::file(file))?;
                    }
                    Ok(p)
                });
                or_print(programs.and_then(|p| show::run(file, &p.files, device, w)))
            }
        };
        shown.iter().for_each(|text| print!("{text}"));
        Ok(shown.is_some())
    }
}

/// What a folder has, and what fits together.
fn folder(path: &str) -> Result<String, Error> {
    let folder = Folder::read(path)?;
    let args = Args::default();
    let call = Call { command: "show", args: &args, paths: vec![] };
    Ok(folder.shown(&call))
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
        Kind::System | Kind::Folder | Kind::Bundle => SystemFile::parse(name, &file.text).map(|s| s.to_string()).map_err(Error::from),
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
