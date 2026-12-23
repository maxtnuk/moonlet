//! Systems that are run to see something: whether two compute the same ([`compare`]), and how long one takes ([`time`]).
//!
//! Both begin with a [`Given`], which is a system from a file with inputs from a seed ([`ids`] says which of them are numbers of rows), and
//! run it in a folder of their own, [`Work`].

use crate::error::Error;
use moonlet::Type;
use moonlet_device::Folders;
use moonlet_runtime::{standard_codec, whole_shape, Format};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub mod compare;
mod given;
mod ids;
pub mod time;

pub use given::Given;

/// Where the inputs come from.
pub enum Inputs {
    Folder(PathBuf),
    Seeds(Vec<u64>),
}

/// How long the devices may take to meet.
const LIMIT: Duration = Duration::from_secs(30);

/// How the values of a type are stored.
pub fn format(ty: &Type) -> Result<Format<'_>, Error> {
    Ok(Format::new(ty, standard_codec(&*ty.elem.dtype)?))
}

/// The type of the whole value: `{tok:8, hidden:4} bf16`.
pub fn whole(ty: &Type) -> Result<String, Error> {
    Ok(format!("{} {}", shape(ty)?, ty.elem))
}

/// Names and whole sizes of the axes: `{tok:8, hidden:4}`.
pub fn shape(ty: &Type) -> Result<String, Error> {
    let axes: Vec<_> = ty.axes.iter().zip(whole_shape(ty)?).map(|(a, n)| format!("{}:{n}", a.name)).collect();
    Ok(format!("{{{}}}", axes.join(", ")))
}

pub fn folders(inputs: &Path, results: PathBuf) -> Folders {
    Folders { inputs: inputs.to_path_buf(), results, record: None, limit: LIMIT }
}

/// A new folder in that of the system for temporary files (`TMPDIR`). It is removed when this is dropped.
pub struct Work(PathBuf);

impl Work {
    pub fn new(name: &str) -> Result<Work, Error> {
        let path = std::env::temp_dir().join(format!("moonlet-{name}-{}", std::process::id()));
        std::fs::create_dir(&path).map_err(Error::io(&path))?;
        Ok(Work(path))
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
