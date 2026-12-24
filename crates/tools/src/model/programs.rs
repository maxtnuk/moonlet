//! The device programs of a system, from a folder or from a system file.

use crate::error::Error;
use crate::read;
use crate::trial::Work;
use moonlet_device::{read_folder, write_folder};
use moonlet_split::{split, Files};
use std::path::Path;

/// The files of a folder of `split`: one that was given, or that of a system file, which is split here.
pub struct Programs {
    /// What was given, for errors.
    pub name: String,
    pub files: Files,
    given: bool,
}

/// A folder with the programs. If it is a temporary one, it is removed when this is dropped.
pub struct OnDisk {
    pub dir: String,
    _work: Option<Work>,
}

impl Programs {
    pub fn read(name: &str) -> Result<Programs, Error> {
        let given = Path::new(name).is_dir();
        let files = if given { read_folder(name)? } else { split(&read(name)?).map_err(Error::file(name))? };
        Ok(Programs { name: name.to_string(), files, given })
    }

    /// Where the processes of the devices can read them.
    pub fn on_disk(&self) -> Result<OnDisk, Error> {
        if self.given {
            return Ok(OnDisk { dir: self.name.clone(), _work: None });
        }
        let work = Work::new("programs")?;
        let dir = work.path("parts");
        write_folder(&dir, &self.files)?;
        Ok(OnDisk { dir: dir.to_str().ok_or(Error::FolderName)?.to_string(), _work: Some(work) })
    }
}
