//! A placement and the model that it names.

use crate::error::Error;
use crate::logical::mistakes;
use crate::{or_print, read};
use moonlet_compile::Placement;
use moonlet_logical::{flatten, File, Flat, Options, Problem};
use std::path::Path;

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
}
