//! A folder with a model, and with topologies and placements for it, or the three files themselves. All commands that need them read them here.
//!
//! ```text
//! moonlet compile small-mlp --topo rack --place rack
//! ```
//!
//! [`part`] says what a file is by its name, [`pick`] which of the names are meant, [`folder`] reads, and [`message`] says what is not clear.

mod call;
mod folder;
mod message;
mod part;
mod pick;

pub use call::{Call, FROM, PLACEMENT, TOPOLOGY};
pub use folder::{of_split, Folder};
pub use part::{misnamed, Part};
pub use pick::{Lack, Picked, Pool, Wanted};

use crate::command::{Args, Opt};
use crate::error::Error;
use crate::model::Sources;
use folder::above;
use std::path::Path;

/// The options that name a file of a folder.
pub const TOPO: Opt = Opt::value(TOPOLOGY, "name", "the topology, if the folder has several");
pub const PLACE: Opt = Opt::value(PLACEMENT, "name", "the placement, if the folder has several");

/// What a folder has to have, for the help of a command.
macro_rules! rules {
    () => {
        "\
A folder has one model, and topologies and placements for it. The ends of the names say what each file is:
  <name>.logical.moonlet  the model: what is computed
  <name>.topo.moonlet     a topology: which devices there are. If there are several, --topo <name> says which
  <name>.place.moonlet    a placement: what is divided over which devices. If there are several, --place <name> says which
Files in folders below are not read. The three files can also be given themselves, in any order."
    };
}
pub(crate) use rules;

fn said(shown: String) -> Error {
    Error::Unclear { shown }
}

pub fn wanted(args: &Args) -> Wanted<'_> {
    Wanted { topology: args.get(TOPOLOGY), placement: args.get(PLACEMENT) }
}

impl Call<'_> {
    /// The three files that are meant. If they were picked from a folder, that is told on the standard error.
    pub fn sources(&self) -> Result<Sources, Error> {
        let wanted = wanted(self.args);
        if let Some(p) = self.paths.iter().find(|p| !Path::new(p).exists()) {
            return Err(said(message::absent(self, p, wanted)));
        }
        let (folders, files): (Vec<&str>, Vec<&str>) = self.paths.iter().partition(|p| Path::new(p).is_dir());
        if let Some(f) = folders.iter().find(|f| of_split(Path::new(f))) {
            return Err(said(message::compiled(self, f)));
        }
        if let ([folder], []) = (&folders[..], &files[..]) {
            let folder = Folder::read(folder)?;
            let picked = folder.pool.pick(wanted).map_err(|lacks| self.unclear(&folder, &lacks))?;
            let each: Vec<String> = Part::ALL.iter().zip(&picked).map(|(p, e)| format!("{} {}", p.word(), e.name)).collect();
            eprintln!("{}: {}", folder.path, each.join(", "));
            return Sources::of(&picked);
        }
        let mut given = Pool::default();
        for f in &files {
            if Part::of(f.rsplit('/').next().unwrap_or(f)).is_none() {
                return Err(not_one_of_them(self.command, f));
            }
            given.add(f);
        }
        // what is not given can be in the same folders
        let mut all = given.clone();
        let mut near: Vec<String> = folders.iter().map(|f| f.to_string()).chain(files.iter().map(|f| above(f))).collect();
        near.sort();
        near.dedup();
        for folder in near.iter().filter(|f| !of_split(Path::new(f))) {
            let folder = Folder::read(folder)?;
            given.missing().into_iter().flat_map(|p| folder.pool.of(p)).for_each(|e| all.add(&e.path));
        }
        if !folders.is_empty() {
            let why = if files.is_empty() { "several folders were given" } else { "a folder and files were given" };
            return Err(said(message::mixed(self, why, &all)));
        }
        if let Some(option) = [TOPOLOGY, PLACEMENT].into_iter().find(|o| self.args.given(o)) {
            return Err(said(message::mixed(self, &format!("{option} is for a file of a folder, and files were given"), &all.open(wanted))));
        }
        if let [file] = files[..] && given.of(Part::Placement).len() == 1 && let Some(sources) = Sources::used(file)? {
            return Ok(sources);
        }
        let picked = given.pick(Wanted::default()).map_err(|_| said(message::files(self, &given, &all)))?;
        Sources::of(&picked)
    }

    /// The message about a folder that does not say what is meant.
    pub fn unclear(&self, folder: &Folder, lacks: &[Lack]) -> Error {
        said(message::folder(self, folder, wanted(self.args), lacks))
    }
}

impl Folder {
    /// What is in it, and which placement fits which topology.
    pub fn shown(&self, call: &Call) -> String {
        message::shown(self, call)
    }
}

fn not_one_of_them(command: &str, file: &str) -> Error {
    match crate::command::Kind::of(file) {
        Err(e) => e,
        Ok(_) => said(format!("{file} is a plan already. {command} takes a model, a topology and a placement: their folder, or the three files")),
    }
}
