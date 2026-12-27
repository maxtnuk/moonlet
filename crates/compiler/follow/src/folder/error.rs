use crate::message::numbers;
use moonlet::shapes::draw;
use moonlet::{code, codes};
use moonlet_runtime::{CodecError, NpyError, PlaceError};
use std::io;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Why a folder with logs cannot be read, or the whole inputs that were given for it.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("{path}: {error}", path = .path.display())]
    Io { path: PathBuf, error: io::Error },
    /// `near` are other folders that have logs.
    #[error("there is no folder `{}`{}{}", .folder.display(), help(.folder, .near), started(.folder, .near))]
    NoFolder { folder: PathBuf, near: Vec<PathBuf> },
    #[error("`{}` is a file, and a recording is given as its folder{}", .file.display(), .near.as_ref().map_or_else(String::new, |p| format!("\n  help: write `{}`", path(p))))]
    IsFile { file: PathBuf, near: Option<PathBuf> },
    #[error("no file in `{}` ends in `.rec`{}", .folder.display(), help(.folder, .near))]
    NoLogs { folder: PathBuf, near: Vec<PathBuf> },
    /// Before 1.0 nothing reads the files of older versions.
    #[error("`{}` is a recording in an older format, which began with `{}`\n  help: record the program again: `moonlet.torch.Recorder` of this version writes `rank0.rec`, and no `rank0.log`", .file.display(), super::files::OLD_TITLE)]
    Old { file: PathBuf },
    /// What one device received, for `--replay`.
    #[error("`{}` is a recording of `moonlet run`, and not of a PyTorch program\n  help: give it to `moonlet run --device <number> --replay`\n  help: a PyTorch program is recorded with `moonlet.torch.Recorder`", .folder.display())]
    OfMoonletRun { folder: PathBuf },
    #[error("there is `{}`, and no `{}`\n  help: for times, give every rank a trace\n  help: without times, remove the traces that are there", .there.display(), .missing.display())]
    NoTrace { there: PathBuf, missing: PathBuf },
    /// The logs do not fit together, or one of them cannot be read.
    #[error("{folder}: {error}{help}", folder = .folder.display(), help = .error.help().map_or_else(String::new, |h| format!("\n  help: {h}")))]
    Logs { folder: PathBuf, error: Box<crate::Error> },
    #[error(transparent)]
    Follow(#[from] crate::Error),
    #[error(transparent)]
    Npy(#[from] NpyError),
    #[error(transparent)]
    Codec(#[from] CodecError),
    #[error(transparent)]
    Place(#[from] PlaceError),
    #[error("the plan has no input `{input}`. It has {}", codes(.inputs))]
    NoInput { input: String, inputs: Vec<String> },
    /// The folder with the whole inputs has no file for some of them.
    #[error("`{}` has no {} for the inputs of the plan. {}{}", .folder.display(), listed(.missing), files(.there), helps(.help))]
    NoFiles { folder: PathBuf, missing: Vec<String>, there: Vec<String>, help: Vec<String> },
    #[error("there is no folder `{}` with {} for the inputs of the plan{}", .folder.display(), listed(.missing), helps(.help))]
    NoInputs { folder: PathBuf, missing: Vec<String>, help: Vec<String> },
    #[error("the whole input `{input}` was not given")]
    NotGiven { input: String },
    #[error("the whole input `{input}` has another shape than in the plan\n{}", drawn(.found, .expected))]
    Shape { input: String, found: Vec<usize>, expected: Vec<usize> },
    #[error("the whole input `{input}` is larger than in the plan, and the cells after that are not all 0\n{}", drawn(.found, .expected))]
    Padding { input: String, found: Vec<usize>, expected: Vec<usize> },
    #[error("the whole input `{input}`: {error}")]
    Value { input: String, error: CodecError },
}

const NAMED: usize = 3;

/// The parent of `rank0.rec` is empty, and stands for the folder where the program runs.
fn path(p: &Path) -> String {
    format!("{:?}", if p.as_os_str().is_empty() { Path::new(".") } else { p }.display().to_string())
}

/// Where the logs are, or else how to make them.
fn help(folder: &Path, near: &[PathBuf]) -> String {
    if near.is_empty() {
        return format!(r#"
  help: run the PyTorch program first, in a recorder, which writes a file for every rank:
          from moonlet.torch import Recorder
          with Recorder({}, model):
              model(x)"#, path(folder));
    }
    let more = if near.len() > NAMED { format!(" and {} more", near.len() - NAMED) } else { String::new() };
    let there = if near.len() == 1 { "is a recording" } else { "are recordings" };
    format!("\n  help: there {there} in {}{more}", near.iter().take(NAMED).map(|p| code(path(p))).collect::<Vec<_>>().join(", "))
}

fn started(folder: &Path, near: &[PathBuf]) -> &'static str {
    let elsewhere = folder.is_relative() && near.is_empty();
    if elsewhere { "\n  help: if it is there, start this program in the folder that the path begins in, or write the whole path" } else { "" }
}

fn helps(all: &[String]) -> String {
    all.iter().map(|h| format!("\n  help: {h}")).collect()
}

fn drawn(found: &[usize], expected: &[usize]) -> String {
    draw(&numbers(["given", "plan"], found, expected)).trim_end().to_string()
}

fn listed(names: &[String]) -> String {
    codes(names.iter().map(|n| format!("{n}.npy")))
}

fn files(there: &[String]) -> String {
    if there.is_empty() { "No file there ends in `.npy`".into() } else { format!("It has {}", listed(there)) }
}

impl Error {
    pub(super) fn io(path: impl Into<PathBuf>) -> impl FnOnce(io::Error) -> Error {
        move |error| Error::Io { path: path.into(), error }
    }
}
