use super::call::Way;
use super::output::OUTPUT;
use super::part::{misnamed, Part};
use super::pick::{Picked, Pool};
use crate::error::Error;
use crate::model::TextFile;
use moonlet::Topology;
use moonlet_compile::Placement;
use moonlet_logical::{flatten, File, Options};
use moonlet_split::{DEVICES, PROGRAM, SYSTEM};
use std::path::Path;

/// Files that somebody put below the folder are looked for so many levels down, and in so many folders.
const DEEP: usize = 2;
const MANY: usize = 100;

/// A folder with a model, topologies and placements, or with what somebody has of them.
pub struct Folder {
    pub path: String,
    pub pool: Pool,
    /// Files that look like one of the three, and the names that they need.
    pub misnamed: Vec<(String, Option<String>)>,
}

/// The path of `file` in `folder`, to print and to open. The current folder gets no name: `a`, not `./a`.
pub fn inside(folder: &str, file: &str) -> String {
    Path::new(if folder == "." { "" } else { folder }).join(file).display().to_string()
}

pub fn above(path: &str) -> String {
    let folder = Path::new(path).parent().map_or(String::new(), |p| p.display().to_string());
    if folder.is_empty() { ".".to_string() } else { folder }
}

/// The files and the folders in `folder`: only names that are Unicode and not hidden, in order.
pub fn names(folder: &str) -> std::io::Result<(Vec<String>, Vec<String>)> {
    let (mut files, mut folders) = (vec![], vec![]);
    for e in std::fs::read_dir(folder)? {
        let e = e?;
        let Some(name) = e.file_name().to_str().filter(|n| !n.starts_with('.')).map(String::from) else { continue };
        // a link counts as what it leads to
        match std::fs::metadata(e.path()) {
            Ok(m) if m.is_dir() => folders.push(name),
            Ok(_) => files.push(name),
            Err(_) => {}
        }
    }
    files.sort();
    folders.sort();
    Ok((files, folders))
}

/// Whether it is a folder of `moonlet split`.
pub fn of_split(folder: &Path) -> bool {
    let program = |name: &str| [SYSTEM, DEVICES, "system.ir"].contains(&name) || name.ends_with(PROGRAM);
    std::fs::read_dir(folder).is_ok_and(|all| all.flatten().any(|e| e.file_name().to_str().is_some_and(program)))
}

impl Folder {
    pub fn read(path: &str) -> Result<Folder, Error> {
        let (files, _) = names(path).map_err(Error::io(path))?;
        let mut pool = Pool::default();
        files.iter().for_each(|f| pool.add(&inside(path, f)));
        // if the file with the right name is there too, this one is a copy
        let misnamed = files.iter().filter_map(|f| Some((f.clone(), misnamed(f)?))).filter(|(_, right)| right.as_ref().is_none_or(|r| !files.contains(r)));
        Ok(Folder { path: path.to_string(), misnamed: misnamed.collect(), pool })
    }

    /// Folders below with files of the three kinds. They are not read for a command.
    pub fn below(&self) -> Vec<Folder> {
        let (mut found, mut next, mut seen) = (vec![], vec![(self.path.clone(), 0)], 0);
        while let Some((path, deep)) = next.pop() {
            seen += 1;
            if deep > 0 && let Ok(f) = Folder::read(&path) && !f.pool.is_empty() {
                found.push(f);
            }
            if deep < DEEP && seen < MANY && let Ok((_, folders)) = names(&path) {
                next.extend(folders.iter().rev().filter(|f| *f != OUTPUT).map(|f| (inside(&path, f), deep + 1)));
            }
        }
        found
    }

    /// The plans in the folder itself, or else in its `output`.
    pub fn plans(&self) -> Vec<String> {
        let within = |folder: &str| -> Vec<String> {
            let all = names(folder).map_or(vec![], |(files, _)| files);
            all.iter().filter(|f| f.ends_with(".system.moonlet")).map(|f| inside(folder, f)).collect()
        };
        let own = within(&self.path);
        if own.is_empty() { within(&inside(&self.path, OUTPUT)) } else { own }
    }
}

impl Pool {
    /// All that fit together: the placement can be read, and divides this model over this topology.
    pub fn fits(&self) -> Vec<Picked> {
        let text = |path: &str| TextFile::read(path.to_string()).ok().map(|f| f.text);
        let models: Vec<_> = self.of(Part::Model).iter().filter_map(|e| Some((e, flatten(&File::parse(&text(&e.path)?).ok()?, Options::default()).ok()?.0))).collect();
        let topologies: Vec<_> = self.of(Part::Topology).iter().filter_map(|e| Some((e, Topology::parse(&e.path, &text(&e.path)?).ok()?))).collect();
        let mut all = vec![];
        for p in self.of(Part::Placement) {
            let Some(placement) = text(&p.path).and_then(|t| Placement::parse(&t).ok()) else { continue };
            for (m, flat) in models.iter().filter(|(_, flat)| placement.check_sizes(flat).is_ok()) {
                let fit = topologies.iter().filter(|(_, t)| placement.bind(flat, t).is_ok());
                all.extend(fit.map(|(t, _)| [(*m).clone(), (*t).clone(), p.clone()]));
            }
        }
        all
    }
}

pub fn way(picked: &Picked) -> Way {
    let path = above(&picked[0].path);
    let files = || Way { paths: picked.iter().map(|e| e.path.clone()).collect(), ..Way::default() };
    if picked.iter().any(|e| above(&e.path) != path) || of_split(Path::new(&path)) {
        return files();
    }
    let Ok(folder) = Folder::read(&path) else { return files() };
    if folder.pool.of(Part::Model).len() > 1 {
        return files();
    }
    let name = |part: Part| (folder.pool.of(part).len() > 1).then(|| picked[part as usize].name.clone());
    Way { topology: name(Part::Topology), placement: name(Part::Placement), paths: vec![path] }
}
