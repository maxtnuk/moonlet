//! A model or a placement with everything that is found in it.

use super::{Sources, TextFile};
use crate::error::Error;
use moonlet_compile::Plan;
use moonlet_logical::{flatten, File, Flat, Options, Problem};

/// The mistakes and warnings, as text.
#[derive(Debug, Default)]
pub struct Found {
    pub mistakes: usize,
    pub warnings: usize,
    pub shown: Vec<String>,
    /// The warnings about the model were told before.
    pub model_told: bool,
}

impl Found {
    /// `None` if there was a mistake, which is noted. An error is a file that cannot be opened.
    pub fn take<T>(&mut self, r: Result<T, Error>) -> Result<Option<T>, Error> {
        match r {
            Ok(x) => Ok(Some(x)),
            Err(e @ (Error::Io { .. } | Error::Unclear { .. })) => Err(e),
            Err(e) => {
                self.mistakes += if let Error::Mistakes { count, .. } = &e { *count } else { 1 };
                self.shown.push(e.to_string());
                Ok(None)
            }
        }
    }

    fn warn(&mut self, file: &TextFile, all: &[Problem]) {
        self.warnings += all.len();
        if !all.is_empty() {
            self.shown.push(file.show(all));
        }
    }

    /// A model with its functions called, if there is no mistake.
    pub fn flat(&mut self, name: &str) -> Result<Option<Flat>, Error> {
        let file = TextFile::read(name.to_string())?;
        let flat = File::parse(&file.text).and_then(|f| flatten(&f, Options::default()));
        let Some((flat, warnings)) = self.take(flat.map_err(|all| file.mistakes(&all)))? else { return Ok(None) };
        self.warn(&file, &warnings);
        Ok(Some(flat))
    }

    /// How a placement divides its model, if there is no mistake in the three files.
    pub fn plan(&mut self, sources: Result<Sources, Error>) -> Result<Option<Plan>, Error> {
        let Some(sources) = self.take(sources)? else { return Ok(None) };
        // mistakes in both files are shown, before the placement is compared with them
        let (flat, topology) = (self.take(sources.flat(false))?, self.take(sources.topology())?);
        let (Some((flat, warnings)), Some(topology)) = (flat, topology) else { return Ok(None) };
        // before the warnings, which would say it again
        if self.take(sources.check_sizes(&flat))?.is_none() {
            return Ok(None);
        }
        if !self.model_told {
            self.warn(&sources.logical, &warnings);
        }
        let Some((plan, warnings)) = self.take(sources.plan(&flat, &topology))? else { return Ok(None) };
        self.warn(&sources.file, &warnings);
        Ok(Some(plan))
    }
}
