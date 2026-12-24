//! What a file is, by the end of its name.

use crate::bundle::{misnamed, of_split};
use crate::error::Error;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Model,
    Topology,
    Placement,
    System,
    /// Of `moonlet split`.
    Folder,
    /// Any other folder: one with a model, and with topologies and placements for it.
    Bundle,
}

impl Kind {
    pub fn of(name: &str) -> Result<Kind, Error> {
        let path = Path::new(name);
        if std::fs::metadata(path).map_err(Error::io(name))?.is_dir() {
            return Ok(if of_split(path) { Kind::Folder } else { Kind::Bundle });
        }
        // `m.system.moonlet`, and `system.moonlet` as in a folder of `split`
        let file = path.file_name().map_or(String::new(), |f| format!(".{}", f.to_string_lossy()));
        let ends = [(".logical.moonlet", Kind::Model), (".topo.moonlet", Kind::Topology), (".place.moonlet", Kind::Placement), (".system.moonlet", Kind::System)];
        ends.into_iter().find(|(end, _)| file.ends_with(end)).map(|(_, k)| k).ok_or_else(|| Error::Kind { file: name.to_string(), right: misnamed(&file[1..]).flatten() })
    }

    /// An error if the kind is none of these. `wanted` is what they are called.
    pub fn one_of(name: &str, these: &[Kind], wanted: &'static str) -> Result<Kind, Error> {
        let kind = Kind::of(name)?;
        if these.contains(&kind) { Ok(kind) } else { Err(Error::OtherKind { file: name.to_string(), kind: kind.name(), wanted }) }
    }

    /// An error if this is neither a system file nor a folder of `split`.
    pub fn system(name: &str) -> Result<Kind, Error> {
        Kind::one_of(name, &[Kind::System, Kind::Folder], "a plan or a folder of split")
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Model => "a model",
            Kind::Topology => "a topology",
            Kind::Placement => "a placement",
            Kind::System => "a plan",
            Kind::Folder => "a folder of split",
            Kind::Bundle => "a folder to compile",
        }
    }
}
