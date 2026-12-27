//! The folder that `moonlet split` writes.

use crate::Error;
use moonlet_split::{Files, DEVICES, PROGRAM, SYSTEM};
use std::path::Path;

/// What an older `moonlet split` called the copy of the system, which is [`SYSTEM`] now.
const OLD_SYSTEM: &str = "system.ir";

/// The files that `moonlet split` writes, from a folder.
pub fn read_folder(dir: &str) -> Result<Files, Error> {
    let mut files = Files::new();
    let of_dir = |error| Error::Io { path: dir.into(), error };
    for e in std::fs::read_dir(dir).map_err(of_dir)? {
        let e = e.map_err(of_dir)?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name == SYSTEM || name == DEVICES || name.ends_with(PROGRAM) {
            files.insert(name, std::fs::read_to_string(e.path()).map_err(|error| Error::Io { path: e.path(), error })?);
        }
    }
    let old = Path::new(dir).join(OLD_SYSTEM);
    if !files.contains_key(SYSTEM) && old.exists() {
        return Err(Error::OldFolder { dir: dir.to_string(), found: OLD_SYSTEM, old });
    }
    if !files.contains_key(DEVICES) && files.contains_key(SYSTEM) && files.keys().any(|f| f.ends_with(PROGRAM)) {
        return Err(Error::NoDevices { dir: dir.to_string(), system: Path::new(dir).join(SYSTEM) });
    }
    Ok(files)
}

/// Writes the files of `moonlet split` to a new folder, which [`read_folder`] reads. An error if there is something with this name.
///
/// ```
/// let text = "topology\n  level chip device\n  level node = chip × 1  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2} f64 ^\n  return x\n";
/// let files = moonlet_split::split(text)?;
/// # let dir = std::env::temp_dir().join(format!("moonlet-write-folder-{}", std::process::id()));
/// # let dir = dir.to_str().unwrap();
/// moonlet_device::write_folder(dir, &files)?;
/// assert_eq!(moonlet_device::read_folder(dir)?, files);
/// # std::fs::remove_dir_all(dir)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn write_folder(dir: impl AsRef<Path>, files: &Files) -> Result<(), Error> {
    let dir = dir.as_ref();
    if dir.exists() {
        return Err(Error::NotWritten { path: dir.to_path_buf() });
    }
    std::fs::create_dir_all(dir).map_err(|error| Error::Io { path: dir.to_path_buf(), error })?;
    for (name, text) in files {
        let path = dir.join(name);
        std::fs::write(&path, text).map_err(|error| Error::Io { path, error })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An older `moonlet split` gave this file another name, so the error says how to make the folder again.
    #[test]
    fn a_folder_without_the_list_of_devices() {
        let dir = std::env::temp_dir().join(format!("moonlet-no-devices-{}", std::process::id()));
        let files = Files::from([SYSTEM, "p0.prog", "old.txt"].map(|f| (f.to_string(), String::new())));
        write_folder(&dir, &files).unwrap();
        let said = read_folder(dir.to_str().unwrap()).map_err(|e| e.to_string());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(said.unwrap_err().ends_with(&format!("Split the plan again: `moonlet split {}`", dir.join(SYSTEM).display())));
    }

    #[test]
    fn a_folder_that_exists_is_left_as_it_is() {
        let top = std::env::temp_dir().join(format!("moonlet-new-folder-{}", std::process::id()));
        let files = Files::from([(SYSTEM.to_string(), "new".to_string())]);
        // the folders above it are made too
        let dir = top.join("a/b");
        write_folder(&dir, &files).unwrap();
        std::fs::write(dir.join(SYSTEM), "old").unwrap();
        let again = write_folder(&dir, &files).map_err(|e| e.to_string());
        let kept = std::fs::read_to_string(dir.join(SYSTEM)).unwrap();
        std::fs::remove_dir_all(&top).unwrap();
        assert_eq!((again, kept.as_str()), (Err(format!("{} already exists, not written", dir.display())), "old"));
    }
}
