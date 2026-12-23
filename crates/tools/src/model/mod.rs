//! A placement and the model that it names, read from their files. The commands that need a model begin here.

use crate::{or_print, read};
use crate::error::Error;
use moonlet::Topology;
use moonlet_compile::{bind, check_sizes, Mistake, Placement, Plan};
use moonlet_logical::{flatten, File, Flat, Options, Problem};
use std::path::Path;

mod mistakes;

pub use mistakes::{mistakes, show, show_all};

/// The files as they were read, for messages that show a line of them.
pub struct Sources {
    pub placement: Placement,
    pub file: String,
    pub text: String,
    pub logical: String,
    pub logical_text: String,
    pub topology: String,
    pub topology_text: String,
}

impl Sources {
    /// `None` if the placement cannot be read; the mistakes are printed.
    pub fn read(file: &str) -> Result<Option<Sources>, Error> {
        let text = read(Path::new(file))?;
        let Some(placement) = or_print(Placement::parse(&text).map_err(|all| mistakes(&all, file, &text))) else { return Ok(None) };
        let Some(uses) = &placement.uses else {
            return Err(Error::NoUse { file: file.to_string() });
        };
        let folder = Path::new(file).parent().unwrap_or(Path::new(""));
        let at = |name: &str| folder.join(name).display().to_string();
        let (logical, topology) = (at(&uses.logical.file), at(&uses.topology.file));
        let (logical_text, topology_text) = (read(Path::new(&logical))?, read(Path::new(&topology))?);
        Ok(Some(Sources { placement, file: file.to_string(), text, logical, logical_text, topology, topology_text }))
    }

    /// The model with its functions called, and warnings about it.
    pub fn flat(&self) -> Result<(Flat, Vec<Problem>), Error> {
        let flat = File::parse(&self.logical_text).and_then(|f| flatten(&f, Options::default()));
        flat.map_err(|all| mistakes(&all, &self.logical, &self.logical_text))
    }

    pub fn topology(&self) -> Result<Topology, Error> {
        Ok(Topology::parse(&self.topology, &self.topology_text)?)
    }

    /// Mistakes that a pass found in these files.
    pub fn mistakes(&self, all: &[Mistake]) -> Error {
        Error::Mistakes { shown: show_all(all, |m| m.show((&self.file, &self.text), (&self.logical, &self.logical_text))) }
    }

    pub fn check_sizes(&self, flat: &Flat) -> Result<(), Error> {
        check_sizes(&self.placement, flat).map_err(|all| self.mistakes(&all))
    }

    /// How the placement divides the model, and warnings about that.
    pub fn plan(&self, flat: &Flat, topology: &Topology) -> Result<(Plan, Vec<Problem>), Error> {
        self.check_sizes(flat)?;
        bind(&self.placement, flat, topology).map_err(|all| mistakes(&all, &self.file, &self.text))
    }
}
