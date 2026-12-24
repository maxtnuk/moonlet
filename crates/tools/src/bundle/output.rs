//! Where the commands write if nobody says where: into a folder `output`, next to what they read. What is there is replaced when the command
//! is called again, but not if somebody changed it. For that, a small file has the fingerprints of what the command wrote.

use super::folder::{above, inside};
use moonlet_split::{Fingerprint, SYSTEM};
use std::fs;
use std::io;
use std::path::Path;
use thiserror::Error;

/// Nothing in a folder with this name is read as a model, a topology or a placement.
pub const OUTPUT: &str = "output";
/// The end of the name of a folder that `split` writes, and of one that `build` writes.
pub const PARTS: &str = ".parts";
pub const BUILT: &str = ".built";
/// The folder in `output` with a file for each thing in it, so that two commands at the same time do not write to the same one.
const WRITTEN: &str = ".written";

/// What a command writes: a file, or a folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// The command, as in `was changed after compile`.
    command: &'static str,
    /// The folder `output`.
    folder: String,
    name: String,
}

#[derive(Debug, Error)]
pub enum OutputError {
    #[error("{path} was changed after {command} and is not replaced")]
    Changed { path: String, command: &'static str },
    #[error("{path} is not from {command}, or nothing says so any more, and is not replaced")]
    Unknown { path: String, command: &'static str },
    #[error("{path} is a file, and what the commands write goes into a folder with this name")]
    NoFolder { path: String },
    #[error("{path}: {error}")]
    Io { path: String, error: io::Error },
}

impl OutputError {
    /// What is in the way.
    pub fn in_the_way(&self) -> Option<&str> {
        match self {
            OutputError::Changed { path, .. } | OutputError::Unknown { path, .. } => Some(path),
            _ => None,
        }
    }
}

fn io_at(path: &str) -> impl Fn(io::Error) -> OutputError {
    move |error| OutputError::Io { path: path.to_string(), error }
}

/// The name that something has while it is written, next to `name`. Nothing that looks like a part of it ever has the right name.
fn unfinished(folder: &str, name: &str) -> String {
    inside(folder, &format!(".{name}.{}", std::process::id()))
}

/// Writes a file so that nobody ever sees a part of it.
fn replace(folder: &str, file: &str, text: &str) -> Result<(), OutputError> {
    let (new, path) = (unfinished(folder, file), inside(folder, file));
    let done = fs::write(&new, text).and_then(|_| fs::rename(&new, &path));
    done.map_err(|error| {
        let _ = fs::remove_file(&new);
        io_at(&path)(error)
    })
}

/// Of the content: of a file its bytes, and of a folder the names and the content of all that is in it.
fn fingerprint(path: &Path) -> io::Result<Fingerprint> {
    if !path.is_dir() {
        return Ok(Fingerprint::of(fs::read(path)?));
    }
    let mut names = fs::read_dir(path)?.map(|e| Ok(e?.file_name())).collect::<io::Result<Vec<_>>>()?;
    names.sort();
    let each = names.iter().map(|n| Ok(format!("{n:?} {}\n", fingerprint(&path.join(n))?)));
    Ok(Fingerprint::of(each.collect::<io::Result<String>>()?))
}

impl Target {
    /// The plan for a placement of this folder, and with several topologies also for one of them. The same name is not said twice.
    pub fn plan(folder: &str, placement: &str, topology: Option<&str>) -> Target {
        let on = topology.filter(|t| *t != placement).map_or(String::new(), |t| format!(".{t}"));
        Target { command: "compile", folder: inside(folder, OUTPUT), name: format!("{placement}{on}.system.moonlet") }
    }

    /// The folder that a command makes from a plan, or from a folder of `split`: next to it if that is in `output` already.
    pub fn made_from(system: &str, command: &'static str, end: &str) -> Target {
        // the plan in a folder of `split` has the name of the folder
        let of_split = Path::new(system).file_name().is_some_and(|f| f == SYSTEM) && above(system) != ".";
        let system = if of_split { &above(system) } else { system };
        let (folder, file) = (above(system), system.trim_end_matches('/').rsplit('/').next().unwrap_or(system));
        let name = [".system.moonlet", PARTS].iter().find_map(|e| file.strip_suffix(e)).filter(|n| !n.is_empty()).unwrap_or(file);
        let there = Path::new(&folder).canonicalize().is_ok_and(|p| p.file_name().is_some_and(|n| n == OUTPUT));
        Target { command, folder: if there { folder } else { inside(&folder, OUTPUT) }, name: format!("{name}{end}") }
    }

    pub fn path(&self) -> String {
        inside(&self.folder, &self.name)
    }

    fn records(&self) -> String {
        inside(&self.folder, WRITTEN)
    }

    /// The fingerprint of what is there, if the command wrote it. An error if somebody else did, unless it is `same`.
    fn there(&self, same: Option<&str>) -> Result<Option<String>, OutputError> {
        let path = self.path();
        if Path::new(&self.folder).exists() && !Path::new(&self.folder).is_dir() {
            return Err(OutputError::NoFolder { path: self.folder.clone() });
        }
        if !Path::new(&path).exists() {
            return Ok(None);
        }
        let there = fingerprint(Path::new(&path)).map_err(io_at(&path))?.to_string();
        let record = fs::read_to_string(inside(&self.records(), &self.name)).unwrap_or_default();
        match record.lines().any(|l| l == there) || same == Some(&there) {
            true => Ok(Some(there)),
            false if record.is_empty() => Err(OutputError::Unknown { path, command: self.command }),
            false => Err(OutputError::Changed { path, command: self.command }),
        }
    }

    /// Writes down what this command makes. What is there now stays known, so that whatever stops the command, it can be replaced later.
    fn record(&self, new: &str, there: Option<&str>) -> Result<(), OutputError> {
        let known: Vec<&str> = [Some(new), there.filter(|t| *t != new)].into_iter().flatten().collect();
        replace(&self.records(), &self.name, &(known.join("\n") + "\n"))
    }

    /// Writes a file.
    pub fn write(&self, text: &str) -> Result<(), OutputError> {
        let new = Fingerprint::of(text).to_string();
        let there = self.there(Some(&new))?;
        fs::create_dir_all(self.records()).map_err(io_at(&self.folder))?;
        self.record(&new, there.as_deref())?;
        if there.as_ref() == Some(&new) { Ok(()) } else { replace(&self.folder, &self.name, text) }
    }

    /// Puts a folder there that `make` writes, which gets a path at which nothing is. If it fails, what it wrote stays at that path, and what
    /// was there before stays too.
    pub fn fill<T, E: From<OutputError>>(&self, make: impl FnOnce(&Path) -> Result<T, E>) -> Result<T, E> {
        // before the work, which can take minutes
        self.there(None)?;
        fs::create_dir_all(self.records()).map_err(io_at(&self.folder))?;
        let (path, new) = (self.path(), unfinished(&self.folder, &self.name));
        let made = make(Path::new(&new))?;
        let there = self.there(None)?;
        self.record(&fingerprint(Path::new(&new)).map_err(io_at(&new))?.to_string(), there.as_deref())?;
        // a folder cannot be renamed to one that is there
        let old = format!("{new}.old");
        if there.is_some() {
            fs::rename(&path, &old).map_err(io_at(&path))?;
        }
        if let Err(e) = fs::rename(&new, &path) {
            let _ = fs::rename(&old, &path);
            return Err(io_at(&path)(e).into());
        }
        if there.is_some() {
            fs::remove_dir_all(&old).map_err(io_at(&old))?;
        }
        Ok(made)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use test_case::test_case;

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
        let target = Target::plan(dir.to_str().unwrap(), "rack", None);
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
        fs::remove_dir_all(dir.join("output/.written")).unwrap();
        assert!(matches!(target.write("five"), Err(OutputError::Unknown { .. })));
        assert_eq!(there(), "four");
        fs::remove_file(target.path()).unwrap();
        target.write("five").unwrap();
        assert_eq!(all(&dir), ["output/.written/rack.system.moonlet", "output/rack.system.moonlet"]);
        fs::remove_dir_all(dir).unwrap();
    }

    /// The folder had one topology, and another came that has the name of the placement: the plan for the first is as compile wrote it.
    #[test]
    fn a_topology_with_the_name_of_the_placement() {
        let dir = folder("names");
        let plan = |topology| Target::plan(dir.to_str().unwrap(), "rack", topology);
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
        let target = Target::plan(dir.to_str().unwrap(), "rack", Some("chips"));
        target.write("one").unwrap();
        let record = dir.join("output/.written/rack.chips.system.moonlet");
        let known = format!("{}\n{}\n", Fingerprint::of("two"), Fingerprint::of("one"));
        fs::write(&record, known).unwrap();
        target.write("three").unwrap();
        // a folder cannot be replaced by a file
        let path = target.path();
        fs::remove_file(&path).unwrap();
        fs::create_dir_all(Path::new(&path).join("x")).unwrap();
        assert!(replace(dir.join("output").to_str().unwrap(), "rack.chips.system.moonlet", "four").is_err());
        fs::remove_dir_all(&path).unwrap();
        assert_eq!(all(&dir), ["output/.written/rack.chips.system.moonlet"]);
        fs::remove_dir_all(dir).unwrap();
    }

    /// Whoever reads the old plan while the new one is written reads all of it, and a plan is only replaced if that is written down first.
    #[test]
    fn a_plan_is_replaced_at_once() {
        use std::io::Read;
        let dir = folder("once");
        let target = Target::plan(dir.to_str().unwrap(), "rack", None);
        target.write("one").unwrap();
        let (mut open, mut read) = (fs::File::open(target.path()).unwrap(), String::new());
        target.write("two").unwrap();
        open.read_to_string(&mut read).unwrap();
        assert_eq!(read, "one");
        // the record cannot be written
        let new = dir.join(format!("output/.written/.rack.system.moonlet.{}", std::process::id()));
        fs::create_dir(&new).unwrap();
        assert!(target.write("three").is_err());
        assert_eq!(fs::read_to_string(target.path()).unwrap(), "two");
        fs::remove_dir(&new).unwrap();
        // the record is written, and the plan cannot be: the old one is still known
        let new = dir.join(format!("output/.rack.system.moonlet.{}", std::process::id()));
        fs::create_dir(&new).unwrap();
        assert!(target.write("three").is_err());
        fs::remove_dir(&new).unwrap();
        target.write("four").unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test_case("a/x.system.moonlet" => "a/output/x.built"; "a plan")]
    #[test_case("x.system.moonlet" => "output/x.built"; "a plan here")]
    #[test_case("a/output/x.system.moonlet" => "a/output/x.built"; "a plan that compile wrote")]
    #[test_case("a/output/x.parts/" => "a/output/x.built"; "what split wrote from it")]
    #[test_case("a/parts" => "a/output/parts.built"; "another folder of split")]
    #[test_case("a/parts/system.moonlet" => "a/output/parts.built"; "the plan in it")]
    fn where_it_goes(system: &str) -> String {
        let dir = folder(&format!("where-{}", system.replace('/', "-")));
        fs::create_dir_all(dir.join("a/output")).unwrap();
        let path = Target::made_from(dir.join(system).to_str().unwrap(), "build", BUILT).path();
        // here is a folder that is not called output
        let path = if system.contains('/') { path } else { Target::made_from(system, "build", BUILT).path() };
        fs::remove_dir_all(&dir).unwrap();
        path.trim_start_matches(&format!("{}/", dir.display())).to_string()
    }

    /// A folder is made anew if it is as the command wrote it. Anything else in it, also a file more or one byte, keeps it.
    #[test]
    fn a_folder_is_replaced_and_a_changed_one_is_not() {
        let dir = folder("parts");
        let target = Target::made_from(dir.join("x.system.moonlet").to_str().unwrap(), "split", PARTS);
        let path = dir.join("output/x.parts");
        let put = |bytes: &'static [u8]| target.fill(|new| {
            fs::create_dir_all(new.join("src")).and_then(|_| fs::write(new.join("src/a"), bytes)).map_err(io_at("new"))
        });
        for bytes in [&b"one"[..], b"\xff", b"\xfe", b"\xfe"] {
            put(bytes).unwrap();
            assert_eq!(fs::read(path.join("src/a")).unwrap(), bytes);
        }
        // not Unicode, so that a comparison of texts would take them for the same
        fs::write(path.join("src/a"), b"\xfd").unwrap();
        assert!(matches!(put(b"two"), Err(OutputError::Changed { .. })));
        fs::write(path.join("src/a"), b"\xfe").unwrap();
        fs::rename(path.join("src/a"), path.join("src/b")).unwrap();
        assert!(matches!(put(b"two"), Err(OutputError::Changed { .. })));
        fs::rename(path.join("src/b"), path.join("src/a")).unwrap();
        fs::write(path.join("notes"), "mine").unwrap();
        assert!(matches!(put(b"two"), Err(OutputError::Changed { .. })));
        assert_eq!(fs::read_to_string(path.join("notes")).unwrap(), "mine");
        fs::remove_file(path.join("notes")).unwrap();
        // the work fails half way: the old one is still there
        let failed = target.fill(|new| {
            fs::create_dir_all(new).unwrap();
            Err::<(), _>(OutputError::NoFolder { path: new.display().to_string() })
        });
        let Err(OutputError::NoFolder { path: left }) = failed else { panic!("{failed:?}") };
        assert_eq!(fs::read(path.join("src/a")).unwrap(), b"\xfe");
        fs::remove_dir_all(left).unwrap();
        put(b"two").unwrap();
        assert_eq!(all(&dir), ["output/.written/x.parts", "output/x.parts/src/a"]);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn output_is_a_file() {
        let dir = folder("file");
        fs::write(dir.join("output"), "mine").unwrap();
        assert!(matches!(Target::plan(dir.to_str().unwrap(), "p", None).write("x"), Err(OutputError::NoFolder { .. })));
        assert_eq!(fs::read_to_string(dir.join("output")).unwrap(), "mine");
        fs::remove_dir_all(dir).unwrap();
    }
}
