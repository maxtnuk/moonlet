//! A placement and the model that it names, read from their files. The commands that need a model begin here.

use crate::error::Error;
use crate::or_print;
use moonlet::ops::known;
use moonlet::{System, Topology};
use moonlet_compile::{Mistake, Placement, Plan};
use moonlet_logical::{flatten, File, Flat, Options, Problem};
use moonlet_same::{same, Answer, Unclear};
use std::path::Path;

mod file;

pub use file::{show_all, TextFile};

/// The files as they were read.
pub struct Sources {
    pub placement: Placement,
    /// That of the placement.
    pub file: TextFile,
    pub logical: TextFile,
    pub topology: TextFile,
}

impl Sources {
    /// `None` if the placement cannot be read; the mistakes are printed.
    pub fn read(name: &str) -> Result<Option<Sources>, Error> {
        let file = TextFile::read(name.to_string())?;
        let Some(placement) = or_print(Placement::parse(&file.text).map_err(|all| file.mistakes(&all))) else { return Ok(None) };
        let Some(uses) = &placement.uses else {
            return Err(Error::NoUse { file: file.name });
        };
        let folder = Path::new(name).parent().unwrap_or(Path::new(""));
        let at = |name: &str| TextFile::read(folder.join(name).display().to_string());
        let (logical, topology) = (at(&uses.logical.file)?, at(&uses.topology.file)?);
        Ok(Some(Sources { placement, file, logical, topology }))
    }

    /// The model with its functions called, and warnings about it. `loops`: see [`Options::loops`].
    pub fn flat(&self, loops: bool) -> Result<(Flat, Vec<Problem>), Error> {
        let flat = File::parse(&self.logical.text).and_then(|f| flatten(&f, Options { loops, ..Options::default() }));
        flat.map_err(|all| self.logical.mistakes(&all))
    }

    pub fn topology(&self) -> Result<Topology, Error> {
        Ok(Topology::parse(&self.topology.name, &self.topology.text)?)
    }

    /// Mistakes that a pass found in these files.
    pub fn mistakes(&self, all: &[Mistake]) -> Error {
        Error::Mistakes { shown: show_all(all, |m| m.show((&self.file.name, &self.file.text), (&self.logical.name, &self.logical.text))) }
    }

    pub fn check_sizes(&self, flat: &Flat) -> Result<(), Error> {
        self.placement.check_sizes(flat).map_err(|all| self.mistakes(&all))
    }

    /// How the placement divides the model, and warnings about that.
    pub fn plan(&self, flat: &Flat, topology: &Topology) -> Result<(Plan, Vec<Problem>), Error> {
        self.check_sizes(flat)?;
        self.placement.bind(flat, topology).map_err(|all| self.file.mistakes(&all))
    }

    /// Whether a system computes what the function of the placement does. `trust` are instructions that the model does not have.
    pub fn same(&self, flat: &Flat, system: &System, trust: &[&str]) -> Result<Answer, Unclear> {
        same(flat, self.placement.function.as_str(), system, &known(), trust)
    }
}
