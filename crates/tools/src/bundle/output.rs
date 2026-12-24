//! Where the plans go that are compiled from a folder: into `output` in it. A plan is replaced when it is compiled again, but not if
//! somebody changed it. For that, a small file next to it has the fingerprints of what `moonlet compile` wrote.

use super::folder::inside;
use moonlet_split::Fingerprint;
use std::fs;
use std::io;
use std::path::Path;
use thiserror::Error;

/// The folder in the one that was compiled. Nothing in it is read as a model, a topology or a placement.
pub const OUTPUT: &str = "output";
/// The folder in `output` with a file for each plan, so that two that are compiled at the same time do not write to the same one.
const WRITTEN: &str = ".compiled";

/// The file for a plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// The folder `output`.
    folder: String,
    file: String,
}

#[derive(Debug, Error)]
pub enum OutputError {
    #[error("{path} was changed after compile and is not replaced")]
    Changed { path: String },
    #[error("{path} is not from compile, or nothing says so any more, and is not replaced")]
    Unknown { path: String },
    #[error("{path} is a file, and the plans go into a folder with this name")]
    NoFolder { path: String },
    #[error("{path}: {error}")]
    Io { path: String, error: io::Error },
}

impl OutputError {
    /// The file that is in the way.
    pub fn in_the_way(&self) -> Option<&str> {
        match self {
            OutputError::Changed { path } | OutputError::Unknown { path } => Some(path),
            _ => None,
        }
    }
}

fn io_at(path: &str) -> impl Fn(io::Error) -> OutputError {
    move |error| OutputError::Io { path: path.to_string(), error }
}

/// Writes a file so that nobody ever sees a part of it: under another name first.
fn replace(folder: &str, file: &str, text: &str) -> Result<(), OutputError> {
    let (new, path) = (inside(folder, &format!(".{file}.{}", std::process::id())), inside(folder, file));
    let done = fs::write(&new, text).and_then(|_| fs::rename(&new, &path));
    done.map_err(|error| {
        let _ = fs::remove_file(&new);
        io_at(&path)(error)
    })
}

impl Target {
    /// For a placement of this folder, and with several topologies also for one of them. The same name is not said twice.
    pub fn new(folder: &str, placement: &str, topology: Option<&str>) -> Target {
        let on = topology.filter(|t| *t != placement).map_or(String::new(), |t| format!(".{t}"));
        Target { folder: inside(folder, OUTPUT), file: format!("{placement}{on}.system.moonlet") }
    }

    pub fn path(&self) -> String {
        inside(&self.folder, &self.file)
    }

    pub fn write(&self, text: &str) -> Result<(), OutputError> {
        let (path, records) = (self.path(), inside(&self.folder, WRITTEN));
        if Path::new(&self.folder).exists() && !Path::new(&self.folder).is_dir() {
            return Err(OutputError::NoFolder { path: self.folder.clone() });
        }
        fs::create_dir_all(&records).map_err(io_at(&self.folder))?;
        let new = Fingerprint::of(text).to_string();
        let mut known = vec![new.clone()];
        if Path::new(&path).exists() {
            // it can be something else than a text
            let there = Fingerprint::of(&String::from_utf8_lossy(&fs::read(&path).map_err(io_at(&path))?)).to_string();
            let record = fs::read_to_string(inside(&records, &self.file)).unwrap_or_default();
            if there != new {
                match record.lines().any(|l| l == there) {
                    true => known.push(there),
                    false if record.is_empty() => return Err(OutputError::Unknown { path }),
                    false => return Err(OutputError::Changed { path }),
                }
            }
        }
        // both, and before the plan: whatever stops this, the plan that is there then is known
        replace(&records, &self.file, &(known.join("\n") + "\n"))?;
        if known.len() > 1 || !Path::new(&path).exists() { replace(&self.folder, &self.file, text) } else { Ok(()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn folder(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("moonlet-output-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    /// All names below a folder.
    fn all(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir).unwrap().flat_map(|e| {
            let e = e.unwrap();
            let name = e.file_name().into_string().unwrap();
            if e.path().is_dir() { all(&e.path()).into_iter().map(|n| format!("{name}/{n}")).collect() } else { vec![name] }
        }).collect();
        names.sort();
        names
    }

    #[test]
    fn what_compile_wrote_is_replaced_and_nothing_else() {
        let dir = folder("replaced");
        let target = Target::new(dir.to_str().unwrap(), "rack", None);
        let there = || fs::read_to_string(target.path()).unwrap();
        for text in ["one", "two", "two", "three"] {
            target.write(text).unwrap();
            assert_eq!(there(), text);
        }
        fs::write(target.path(), "by hand").unwrap();
        assert!(matches!(target.write("four"), Err(OutputError::Changed { .. })));
        assert_eq!(there(), "by hand");
        // it is the same as what is compiled now, so nothing is lost
        target.write("by hand").unwrap();
        target.write("four").unwrap();
        assert_eq!(there(), "four");
        fs::remove_dir_all(dir.join("output/.compiled")).unwrap();
        assert!(matches!(target.write("five"), Err(OutputError::Unknown { .. })));
        assert_eq!(there(), "four");
        fs::remove_file(target.path()).unwrap();
        target.write("five").unwrap();
        assert_eq!(all(&dir), ["output/.compiled/rack.system.moonlet", "output/rack.system.moonlet"]);
        fs::remove_dir_all(dir).unwrap();
    }

    /// The folder had one topology, and another came that has the name of the placement: the plan for the first is as compile wrote it.
    #[test]
    fn a_topology_with_the_name_of_the_placement() {
        let dir = folder("names");
        let plan = |topology| Target::new(dir.to_str().unwrap(), "rack", topology);
        plan(None).write("on chips").unwrap();
        plan(Some("rack")).write("on rack").unwrap();
        plan(Some("chips")).write("on chips").unwrap();
        assert_eq!(fs::read_to_string(dir.join("output/rack.system.moonlet")).unwrap(), "on rack");
        assert_eq!(fs::read_to_string(dir.join("output/rack.chips.system.moonlet")).unwrap(), "on chips");
        // and one that somebody changed stays
        fs::write(dir.join("output/rack.system.moonlet"), "by hand").unwrap();
        assert!(matches!(plan(Some("rack")).write("on rack"), Err(OutputError::Changed { .. })));
        fs::remove_dir_all(dir).unwrap();
    }

    /// It was stopped after the record and before the plan, or the plan cannot be put in its place.
    #[test]
    fn nothing_is_left_half_done() {
        let dir = folder("half");
        let target = Target::new(dir.to_str().unwrap(), "rack", Some("chips"));
        target.write("one").unwrap();
        let record = dir.join("output/.compiled/rack.chips.system.moonlet");
        let known = format!("{}\n{}\n", Fingerprint::of("two"), Fingerprint::of("one"));
        fs::write(&record, known).unwrap();
        target.write("three").unwrap();
        // a folder cannot be replaced by a file
        let path = target.path();
        fs::remove_file(&path).unwrap();
        fs::create_dir_all(Path::new(&path).join("x")).unwrap();
        assert!(replace(dir.join("output").to_str().unwrap(), "rack.chips.system.moonlet", "four").is_err());
        fs::remove_dir_all(&path).unwrap();
        assert_eq!(all(&dir), ["output/.compiled/rack.chips.system.moonlet"]);
        fs::remove_dir_all(dir).unwrap();
    }

    /// Whoever reads the old plan while the new one is written reads all of it, and a plan is only replaced if that is written down first.
    #[test]
    fn a_plan_is_replaced_at_once() {
        use std::io::Read;
        let dir = folder("once");
        let target = Target::new(dir.to_str().unwrap(), "rack", None);
        target.write("one").unwrap();
        let (mut open, mut read) = (fs::File::open(target.path()).unwrap(), String::new());
        target.write("two").unwrap();
        open.read_to_string(&mut read).unwrap();
        assert_eq!(read, "one");
        // the record cannot be written
        let new = dir.join(format!("output/.compiled/.rack.system.moonlet.{}", std::process::id()));
        fs::create_dir(&new).unwrap();
        assert!(target.write("three").is_err());
        assert_eq!(fs::read_to_string(target.path()).unwrap(), "two");
        fs::remove_dir(&new).unwrap();
        target.write("three").unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn output_is_a_file() {
        let dir = folder("file");
        fs::write(dir.join("output"), "mine").unwrap();
        assert!(matches!(Target::new(dir.to_str().unwrap(), "p", None).write("x"), Err(OutputError::NoFolder { .. })));
        assert_eq!(fs::read_to_string(dir.join("output")).unwrap(), "mine");
        fs::remove_dir_all(dir).unwrap();
    }
}
