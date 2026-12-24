//! A model, a topology and a placement, read from their files. The commands that need a model begin here.

use crate::bundle::Picked;
use crate::error::Error;
use moonlet::ops::known;
use moonlet::{System, Topology};
use moonlet_compile::{Mistake, Placement, Plan};
use moonlet_logical::{flatten, File, Flat, Options, Problem};
use moonlet_same::{same, Answer, Unclear};

mod file;
mod found;
mod programs;

pub use file::{show_all, TextFile};
pub use found::Found;
pub use programs::Programs;

/// The files as they were read.
pub struct Sources {
    pub placement: Placement,
    /// That of the placement.
    pub file: TextFile,
    pub logical: TextFile,
    pub topology: TextFile,
}

impl Sources {
    /// The three files that were picked.
    pub fn of([logical, topology, place]: &Picked) -> Result<Sources, Error> {
        let [logical, topology, file] = [logical, topology, place].map(|e| TextFile::read(e.path.clone()));
        let (logical, topology, file) = (logical?, topology?, file?);
        Ok(Sources { placement: file.placement()?, file, logical, topology })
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
        Error::Mistakes { count: all.len(), shown: show_all(all, |m| m.show((&self.file.name, &self.file.text), (&self.logical.name, &self.logical.text))) }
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
