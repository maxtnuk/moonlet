//! What is in the folder: `rank0.log` with what a rank did, `rank0.x.npy` with the cells of its input x, and `rank0.trace.json` with times.

use super::Error;
use moonlet_runtime::{npy, Format};
use std::path::{Path, PathBuf};

/// Whether this is the name of the log of a rank: `rank0.log`.
fn is_log(name: &str) -> bool {
    name.strip_prefix("rank").and_then(|n| n.strip_suffix(".log")).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether a rank has written its log there.
pub fn has_logs(folder: &Path) -> bool {
    std::fs::read_dir(folder).is_ok_and(|all| all.flatten().any(|e| e.file_name().to_str().is_some_and(is_log)))
}

fn read(path: &Path) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(Error::io(path))
}

/// The name and the text of each file of a folder whose name fits.
pub(super) fn logs(folder: &Path, fits: impl Fn(&str) -> bool) -> Result<Vec<(String, String)>, Error> {
    let mut all = vec![];
    for entry in std::fs::read_dir(folder).map_err(Error::io(folder))? {
        let path = entry.map_err(Error::io(folder))?.path();
        if path.file_name().is_some_and(|f| fits(&f.to_string_lossy())) {
            all.push((path.display().to_string(), read(&path)?));
        }
    }
    if all.is_empty() { Err(Error::NoLogs { folder: folder.into() }) } else { Ok(all) }
}

/// Those of the ranks, and no other files with this ending.
pub(super) fn of_ranks(folder: &Path) -> Result<Vec<(String, String)>, Error> {
    logs(folder, is_log)
}

/// `rank0.trace.json` and so on, which `torch.profiler` writes, in the order of the ranks. `None` if there is none. If only some ranks have one, the
/// page would look as if the others did nothing.
pub(super) fn traces(folder: &Path, ranks: usize) -> Result<Option<Vec<(String, String)>>, Error> {
    let (there, missing): (Vec<PathBuf>, Vec<PathBuf>) = (0..ranks).map(|r| folder.join(format!("rank{r}.trace.json"))).partition(|p| p.exists());
    match (&there[..], missing.first()) {
        ([], _) => Ok(None),
        ([one, ..], Some(missing)) => Err(Error::NoTrace { there: one.clone(), missing: missing.clone() }),
        (all, None) => all.iter().map(|p| Ok((p.display().to_string(), read(p)?))).collect::<Result<_, _>>().map(Some),
    }
}

/// The file with the cells that a rank had.
pub(super) fn cells(folder: &Path, rank: usize, input: &str) -> PathBuf {
    folder.join(format!("rank{rank}.{input}.npy"))
}

/// Whether two ranks had the same numbers in an input. `None` if they did not both write them, or if it cannot be told.
pub(super) fn same_cells(folder: &Path, input: &str, a: usize, b: usize) -> Option<bool> {
    let [a, b] = [a, b].map(|r| cells(folder, r, input));
    let (x, y) = (std::fs::read(&a).ok()?, std::fs::read(&b).ok()?);
    if x == y {
        return Some(true);
    }
    // -0 and 0 are the same number, and are written with other bytes
    let shape = npy::shape(&a).ok()?;
    if npy::shape(&b).ok()? != shape {
        return Some(false);
    }
    let read = |f| npy::read(f, &shape, &Format::f64()).ok();
    let (x, y) = (read(&a)?, read(&b)?);
    Some(x.data().iter().zip(y.data()).all(|(p, q)| p == q || p.is_nan() && q.is_nan()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("rank0.log" => true; "the first rank")]
    #[test_case("rank12.log" => true; "two digits")]
    #[test_case("train.log" => false; "another log")]
    #[test_case("rank.log" => false; "no number")]
    #[test_case("rank0.x.npy" => false; "cells")]
    #[test_case("rank0.log.gz" => false; "packed")]
    #[test_case("rank0.old.log" => false; "a copy")]
    fn names_of_logs(name: &str) -> bool {
        is_log(name)
    }
}
