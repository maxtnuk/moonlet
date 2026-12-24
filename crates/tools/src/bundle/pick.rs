//! Which model, topology and placement of a folder are meant. Only names are looked at, and nothing is guessed.

use super::part::Part;
use crate::text::and;
use moonlet::near;
use thiserror::Error;

/// A file that can be picked.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Entry {
    /// Without the end that says what it is.
    pub name: String,
    pub path: String,
}

/// The files that there are, in the order of their names.
#[derive(Debug, Clone, Default)]
pub struct Pool([Vec<Entry>; 3]);

/// The names after `--topo` and `--place`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Wanted<'a> {
    pub topology: Option<&'a str>,
    pub placement: Option<&'a str>,
}

/// One of each, in the order of [`Part::ALL`].
pub type Picked = [Entry; 3];

/// Why it is not clear what is meant.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Lack {
    #[error("there is {}", and(.0.iter().map(|p| format!("no {}", p.word()))))]
    Missing(Vec<Part>),
    #[error("there are {0} models, and a folder can have only one")]
    Models(usize),
    #[error("there is no {} {name}{}", .part.word(), .like.as_ref().map_or(String::new(), |l| format!(". Did you mean {l}?")))]
    Unknown { part: Part, name: String, like: Option<String> },
    #[error("there are {}", and(.0.iter().map(|(p, n)| format!("{n} {}", p.words()))))]
    Several(Vec<(Part, usize)>),
}

impl<'a> Wanted<'a> {
    /// The name that is asked for. Somebody can also write the whole name of the file.
    pub fn of(&self, part: Part) -> Option<&'a str> {
        let name = match part {
            Part::Model => None,
            Part::Topology => self.topology,
            Part::Placement => self.placement,
        }?;
        Some(name.strip_suffix(part.end()).unwrap_or(name))
    }
}

impl Pool {
    pub fn of(&self, part: Part) -> &[Entry] {
        &self.0[part as usize]
    }

    /// Adds a file if the end of its name says that it is one of the three.
    pub fn add(&mut self, path: &str) {
        let file = path.rsplit('/').next().unwrap_or(path);
        if let Some((part, name)) = Part::of(file) {
            let all = &mut self.0[part as usize];
            all.push(Entry { name: name.to_string(), path: path.to_string() });
            all.sort();
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|all| all.is_empty())
    }

    pub fn missing(&self) -> Vec<Part> {
        Part::ALL.into_iter().filter(|p| self.of(*p).is_empty()).collect()
    }

    /// Those that can be meant: only the one that was asked for, if there is a file with that name.
    pub fn open(&self, wanted: Wanted) -> Pool {
        let mut open = self.clone();
        for part in Part::ALL {
            if let Some(name) = wanted.of(part) && self.of(part).iter().any(|e| e.name == name) {
                open.0[part as usize].retain(|e| e.name == name);
            }
        }
        open
    }

    /// The only one of each part, or the one that was asked for. Everything that is not clear is told at once.
    pub fn pick(&self, wanted: Wanted) -> Result<Picked, Vec<Lack>> {
        let (mut lacks, mut several) = (vec![], vec![]);
        let missing = self.missing();
        if !missing.is_empty() {
            lacks.push(Lack::Missing(missing));
        }
        let open = self.open(wanted);
        for part in Part::ALL.into_iter().filter(|p| !self.of(*p).is_empty()) {
            let all = self.of(part);
            match wanted.of(part) {
                Some(name) if !all.iter().any(|e| e.name == name) => {
                    lacks.push(Lack::Unknown { part, name: name.to_string(), like: near(name, all.iter().map(|e| e.name.as_str())).map(String::from) });
                }
                _ if open.of(part).len() < 2 => {}
                _ if part == Part::Model => lacks.push(Lack::Models(all.len())),
                _ => several.push((part, all.len())),
            }
        }
        if !several.is_empty() {
            lacks.push(Lack::Several(several));
        }
        if lacks.is_empty() { Ok(open.0.map(|all| all.into_iter().next().expect("none is missing"))) } else { Err(lacks) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use moonlet_utils::text::join;
    use test_case::test_case;

    const ONE: &[&str] = &["m.logical.moonlet", "t.topo.moonlet", "p.place.moonlet"];
    const RACKS: &[&str] = &["m.logical.moonlet", "rack.topo.moonlet", "grid.topo.moonlet", "rack.place.moonlet", "grid.place.moonlet"];

    #[test_case(ONE, "", "" => "m t p"; "one of each")]
    #[test_case(ONE, "t", "p.place.moonlet" => "m t p"; "named all the same, and by the name of the file")]
    #[test_case(RACKS, "rack2", "gird" => "there is no topology rack2. Did you mean rack?|there is no placement gird. Did you mean grid?"; "unknown names")]
    #[test_case(ONE, "chips", "" => "there is no topology chips"; "nothing like it")]
    #[test_case(RACKS, "rack", "grid" => "m rack grid"; "both are named")]
    #[test_case(RACKS, "", "rack" => "there are 2 topologies"; "the same name does not decide")]
    #[test_case(RACKS, "", "" => "there are 2 topologies and 2 placements"; "both are open")]
    #[test_case(RACKS, "rak", "" => "there is no topology rak. Did you mean rack?|there are 2 placements"; "a wrong name and an open one")]
    #[test_case(&[], "", "" => "there is no model, no topology and no placement"; "nothing")]
    #[test_case(&["p.place.moonlet", "q.place.moonlet", "x.txt"], "", "" => "there is no model and no topology|there are 2 placements"; "two parts are missing")]
    #[test_case(&["a.logical.moonlet", "b.logical.moonlet", "t.topo.moonlet", "p.place.moonlet"], "", "" => "there are 2 models, and a folder can have only one"; "two models")]
    fn picked(files: &[&str], topology: &str, placement: &str) -> String {
        let mut pool = Pool::default();
        files.iter().for_each(|f| pool.add(f));
        let some = |s| Some(s).filter(|s: &&str| !s.is_empty());
        match pool.pick(Wanted { topology: some(topology), placement: some(placement) }) {
            Ok(all) => join(all.map(|e| e.name), " "),
            Err(lacks) => join(lacks, "|"),
        }
    }
}
