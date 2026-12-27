//! The folder that `moonlet.torch.Recorder` writes, compared with a plan ([`compare`]) or by itself ([`Logs`]).

mod cells;
mod compared;
mod error;
mod files;
mod pieces;

pub use cells::Given;
pub use compared::{Compared, Kind};
pub use error::Error;
pub use files::{has_logs, mistaken};

use crate::seen::{seen, Seen};
use crate::trace::{times, Times};
use crate::inputs::of_whole_numbers;
use crate::{follow_with, inputs};
use cells::{cells, numbers_of_ranks, Cells, Whole};
use moonlet::System;
use std::path::Path;

/// Compares all logs of the folder with a system, which must have no violations. With the `whole` inputs, also the cells that the ranks had.
/// `by` is how the reader can give those: `--inputs`.
pub fn compare(system: &System, folder: &Path, whole: Option<Given>, by: &str) -> Result<Compared, Error> {
    let (logs, known) = (files::logs(folder, |f| f.ends_with(".rec"))?, moonlet::ops::known());
    let whole = whole.map(|w| Whole::new(w, system));
    // what is wrong with the logs and the files is said below
    let had = match &whole {
        Some(w) => of_whole_numbers(system, &known).map(|all| all.into_iter().filter_map(|i| Some((i.clone(), w.piece(&i).ok()?.data().to_vec()))).collect()),
        None => inputs(system, &logs, &known).map(|all| numbers_of_ranks(&all, folder)),
    };
    let answer = match follow_with(system, &logs, &known, had.unwrap_or_default()) {
        Ok(answer) => answer,
        Err(e) => return Ok(Compared::unclear(e.to_string(), e.help().map(String::from))),
    };
    let named = inputs(system, &logs, &known)?;
    let Some(whole) = whole else { return Ok(Compared::without_cells(answer, &named, by)) };
    whole.check()?;
    whole.all_there(&named, by)?;
    let (mut unknown, mut wrong) = (vec![], vec![]);
    for i in &named {
        match cells(i, &whole, folder)? {
            Cells::Same => {}
            Cells::Unknown(finding) => unknown.push(finding),
            Cells::Differ(d) => wrong.push(d),
        }
    }
    let wrong = pieces::together(wrong, &named, &whole)?;
    Ok(Compared::with_cells(answer, [wrong, unknown].concat()))
}

/// The logs of a run without a plan.
pub struct Logs<'a> {
    folder: &'a Path,
    all: Vec<(String, String)>,
}

impl Logs<'_> {
    /// Reads `rank0.rec` and so on, and no other files that end in `.rec`.
    pub fn read(folder: &Path) -> Result<Logs<'_>, Error> {
        Ok(Logs { folder, all: files::of_ranks(folder)? })
    }

    /// With times if there are traces next to the logs.
    pub fn seen(&self) -> Result<(Seen, Option<Times>), Error> {
        let traces = files::traces(self.folder, self.all.len())?;
        let same = |input: &str, a, b| files::same_cells(self.folder, input, a, b);
        let seen = seen(&self.all, &same).map_err(|e| Error::Logs { folder: self.folder.into(), error: Box::new(e) })?;
        let times = traces.map(|t| times(&self.all, &seen, &t)).transpose()?;
        Ok((seen, times))
    }

    /// The name of the folder, without its path, because a page is shown to others.
    pub fn name(&self) -> String {
        name(self.folder)
    }
}

fn name(folder: &Path) -> String {
    // `.` and `..` have no name of their own
    let whole = || folder.canonicalize().ok().and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()));
    folder.file_name().map(|n| n.to_string_lossy().into_owned()).or_else(whole).unwrap_or_else(|| "run".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("runs/my-run/" => "my-run"; "one below")]
    #[test_case("." => "follow"; "here, where the tests run")]
    #[test_case(".." => "compiler"; "above")]
    fn names(folder: &str) -> String {
        name(Path::new(folder))
    }
}
