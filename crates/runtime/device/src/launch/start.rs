//! What is started for a device, and the processes that were.

use crate::one::STOP_ON_EOF;
use crate::{Error, Planned, SOURCE};
use moonlet_split::Fingerprint;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// How long the other devices may take to stop by themselves after one has failed, so that they can say what they saw.
pub(crate) const GRACE: Duration = Duration::from_secs(2);

/// What to start for a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Start {
    /// The program that runs now ([`std::env::current_exe`]), once more, with these options after those that every device gets. Its
    /// `main` function has to call [`interpret`](crate::interpret) or [`interpret_with`](crate::interpret_with) then.
    Myself(Vec<String>),
    /// The same if the program that runs now is not a file of its own, but a library in an interpreter such as Python: `file` with the
    /// arguments `before`, and after them those of the device. It has to call [`interpret_args`](crate::interpret_args) with the same backend.
    Through { file: PathBuf, before: Vec<String> },
    /// Another program that calls one of these, or takes the same arguments. Only that program knows what its backend can do, so
    /// nothing is checked for it before it starts. [`Parts::start`](crate::Parts::start) still fails if it refuses a line at any size.
    Program(PathBuf),
    /// The executable of the device in a folder that `moonlet build` wrote.
    Built(PathBuf),
}

/// A file to start, and what it is told besides the options that every device gets.
pub(crate) struct Process {
    file: PathBuf,
    before: Vec<String>,
    after: Vec<String>,
}

impl Planned {
    /// What to start for this device. `dir` is the folder of the parts, and `system` the fingerprint that executables were built with.
    pub(crate) fn process(&self, start: Start, dir: &str, system: Fingerprint) -> Result<Process, Error> {
        let interpreter = |file, mut before: Vec<String>, after| {
            before.extend(["run".to_string(), dir.to_string()]);
            Process { file, before, after }
        };
        Ok(match start {
            Start::Myself(more) => interpreter(std::env::current_exe().map_err(|error| Error::Myself { error })?, vec![], more),
            Start::Through { file, before } => interpreter(file, before, vec![]),
            Start::Program(file) => interpreter(file, vec![], vec![]),
            Start::Built(folder) => {
                // the folder is made absolute, so that a name without a slash is not searched for elsewhere
                let folder = folder.canonicalize().map_err(|error| Error::Io { path: folder, error })?;
                let file = folder.join(format!("{}{}", self.name, std::env::consts::EXE_SUFFIX));
                if !file.is_file() {
                    return Err(Error::NotBuilt { file });
                }
                Process { file, before: vec![SOURCE.to_string(), system.to_string()], after: vec![] }
            }
        })
    }
}

impl Process {
    /// Starts it as this device. It ends when its standard input does, which stays open here.
    pub fn start(&self, device: usize, options: impl FnOnce(&mut Command), out: Stdio) -> Result<Child, Error> {
        let mut c = Command::new(&self.file);
        c.args(&self.before).args(["--device", &device.to_string()]);
        options(&mut c);
        // errors go straight to the standard error of this process; every device puts its number in front
        let child = c.args(&self.after).env(STOP_ON_EOF, "1").stdin(Stdio::piped()).stdout(out).spawn();
        child.map_err(|error| Error::Start { device, file: self.file.clone(), error })
    }
}

/// The processes that were started. Dropping this ends them.
pub(crate) struct Started(pub Vec<(usize, Child)>);

impl Started {
    /// The numbers of the processes, in the order of the devices.
    pub fn ids(&self) -> Vec<u32> {
        self.0.iter().map(|(_, c)| c.id()).collect()
    }

    /// Waits until all have ended, or until [`GRACE`] after the first failure. Returns the failures, first one first.
    pub(super) fn wait(&mut self) -> Result<Vec<(usize, ExitStatus)>, Error> {
        let (mut failed, mut since) = (vec![], None);
        while !self.0.is_empty() && since.is_none_or(|t: Instant| t.elapsed() < GRACE) {
            let mut k = 0;
            while k < self.0.len() {
                let (device, child) = &mut self.0[k];
                let Some(status) = child.try_wait().map_err(|error| Error::Wait { device: *device, error })? else {
                    k += 1;
                    continue;
                };
                if !status.success() {
                    failed.push((*device, status));
                    since.get_or_insert_with(Instant::now);
                }
                self.0.remove(k);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(failed)
    }
}

impl Drop for Started {
    fn drop(&mut self) {
        for (_, c) in &mut self.0 {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Parts;
    use moonlet_split::{split, Files};
    use std::path::Path;

    fn planned() -> Planned {
        let files: Files = split("topology\n  level chip device\n  level node = chip × 1  nvswitch\n\nprogram\n  chip:ld1: load x ← ext → x : {t:2} f64 ^\n  return x\n").unwrap();
        Parts::read("test", &files).unwrap().devices.remove(0)
    }

    fn process(d: &Planned, start: Start) -> Result<Process, Error> {
        d.process(start, "parts", Fingerprint::of("system"))
    }

    #[test]
    fn an_executable_is_looked_for_in_its_folder_only() {
        let (d, folder) = (planned(), std::env::temp_dir().join(format!("moonlet-built-{}", std::process::id())));
        let find = || process(&d, Start::Built(folder.clone()));
        let nowhere = find();
        // a folder of this name is no executable
        let file = folder.join(format!("{}{}", d.name, std::env::consts::EXE_SUFFIX));
        std::fs::create_dir_all(&file).unwrap();
        let missing = find();
        std::fs::remove_dir(&file).unwrap();
        std::fs::write(&file, "").unwrap();
        let found = find();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(matches!(nowhere, Err(Error::Io { path, .. }) if path == folder));
        assert!(matches!(missing, Err(Error::NotBuilt { file }) if file.is_absolute()));
        assert!(matches!(found, Ok(Process { file, before, .. }) if file.is_absolute() && before == ["--source", &Fingerprint::of("system").to_string()]));
    }

    #[test]
    fn a_program_is_named_as_it_was_given() {
        // so one without a slash is looked up in PATH
        assert!(matches!(process(&planned(), Start::Program("mine".into())), Ok(Process { file, before, after }) if file == Path::new("mine") && before == ["run", "parts"] && after.is_empty()));
        let through = Start::Through { file: "python".into(), before: vec!["-c".into()] };
        assert!(matches!(process(&planned(), through), Ok(Process { before, .. }) if before == ["-c", "run", "parts"]));
        let me = std::env::current_exe().unwrap();
        assert!(matches!(process(&planned(), Start::Myself(vec!["--x".into()])), Ok(Process { file, after, .. }) if file == me && after == ["--x"]));
    }
}
