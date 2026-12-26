//! What is in the folder: `rank0.log` with what a rank did, `rank0.x.npy` with the cells of its input x, and `rank0.trace.json` with times.

use super::Error;
use moonlet_runtime::{npy, Format};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// Whether this is the name of the log of a rank: `rank0.log`.
fn is_log(name: &str) -> bool {
    name.strip_prefix("rank").and_then(|n| n.strip_suffix(".log")).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether a rank has written its log there.
pub fn has_logs(folder: &Path) -> bool {
    std::fs::read_dir(folder).is_ok_and(|all| all.flatten().any(|e| e.file_name().to_str().is_some_and(is_log)))
}

/// The folders in this one that have logs.
fn below(folder: &Path) -> Vec<PathBuf> {
    let here = if folder.as_os_str().is_empty() { Path::new(".") } else { folder };
    let mut all: Vec<PathBuf> = std::fs::read_dir(here).into_iter().flatten().flatten().map(|e| folder.join(e.file_name())).filter(|p| has_logs(p)).collect();
    all.sort();
    all
}

/// Where logs are, if `folder` is not there: `logs/rihgt` → `logs/right`, and `logs/right` → `logs` if the logs are in `logs` itself.
fn near(folder: &Path) -> Vec<PathBuf> {
    let Some(up) = folder.ancestors().skip(1).find(|p| p.as_os_str().is_empty() || p.is_dir()) else { return vec![] };
    let own = Some(up).filter(|p| has_logs(p)).map(PathBuf::from);
    own.into_iter().chain(below(up)).collect()
}

fn read(path: &Path) -> Result<String, Error> {
    std::fs::read_to_string(path).map_err(Error::io(path))
}

/// The name and the text of each file of a folder whose name fits.
pub(super) fn logs(folder: &Path, fits: impl Fn(&str) -> bool) -> Result<Vec<(String, String)>, Error> {
    let mut all = vec![];
    let entries = std::fs::read_dir(folder).map_err(|error| match error.kind() {
        ErrorKind::NotFound => Error::NoFolder { folder: folder.into(), near: near(folder) },
        ErrorKind::NotADirectory => Error::IsFile { file: folder.into(), near: folder.parent().filter(|p| has_logs(p)).map(PathBuf::from) },
        _ => Error::io(folder)(error),
    })?;
    for entry in entries {
        let path = entry.map_err(Error::io(folder))?.path();
        if path.file_name().is_some_and(|f| fits(&f.to_string_lossy())) {
            all.push((path.display().to_string(), read(&path)?));
        }
    }
    if all.is_empty() { Err(Error::NoLogs { folder: folder.into(), near: below(folder) }) } else { Ok(all) }
}

/// The logs of the ranks, and no other files that end in `.log`.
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

    /// A folder of its own for each test, with `runs/a` and `runs/b/deep` of which only `runs/a` has logs, and `rank0.log` in `flat`.
    fn some(name: &str) -> PathBuf {
        let to = std::env::temp_dir().join(format!("moonlet-files-{name}-{}", std::process::id()));
        for (folder, file) in [("runs/a", "rank0.log"), ("runs/b/deep", "train.log"), ("flat", "rank0.log")] {
            std::fs::create_dir_all(to.join(folder)).unwrap();
            std::fs::write(to.join(folder).join(file), "").unwrap();
        }
        to
    }

    #[test_case("runs/c", "there is no folder runs/c\n  help: there are logs in \"runs/a\""; "one next to it")]
    #[test_case("runs/c/d", "there is no folder runs/c/d\n  help: there are logs in \"runs/a\""; "one next to its parent")]
    #[test_case("flat/c", "there is no folder flat/c\n  help: there are logs in \"flat\""; "the one above")]
    #[test_case("runs/b/deep/c", "there is no folder runs/b/deep/c\n  help: run the PyTorch program first"; "none is near")]
    #[test_case("runs", "no file in runs ends in .log\n  help: there are logs in \"runs/a\""; "one below")]
    #[test_case("flat/rank0.log", "flat/rank0.log is a file, and the logs of a run are given as their folder\n  help: write \"flat\""; "a log")]
    #[test_case("runs/b/deep/train.log", "runs/b/deep/train.log is a file, and the logs of a run are given as their folder"; "another file")]
    fn what_is_said_without_logs(folder: &str, says: &str) {
        let root = some(&folder.replace('/', "-"));
        let said = logs(&root.join(folder), |f| f.ends_with(".log")).unwrap_err().to_string().replace(&format!("{}/", root.display()), "");
        std::fs::remove_dir_all(&root).unwrap();
        assert!(said.starts_with(says) && said.matches("help").count() == says.matches("help").count(), "{said}");
    }

    /// Only a path that does not say where it begins can begin somewhere else.
    #[test]
    fn a_path_from_the_current_folder() {
        let said = |folder: &str| logs(Path::new(folder), is_log).unwrap_err().to_string();
        assert!(said("nothing/here").ends_with("start this program in the folder that the path begins in, or write the whole path"));
        assert!(said("nothing/here").contains("with Log(\"nothing/here\", model): model(x)\n"));
    }
}
