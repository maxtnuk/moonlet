//! What a file is, by the end of its name.

use crate::bundle::{misnamed, of_split, Folder};
use crate::error::Error;
use moonlet_follow::folder::has_logs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Model,
    Topology,
    Placement,
    System,
    /// A folder of `moonlet split`.
    Folder,
    /// Any other folder: one with a model, and with topologies and placements for it.
    Bundle,
    /// A folder of `moonlet.torch.Log`: one with `rank0.log`, and with nothing to compile.
    Run,
}

impl Kind {
    pub fn of(name: &str) -> Result<Kind, Error> {
        let path = Path::new(name);
        if std::fs::metadata(path).map_err(Error::io(name))?.is_dir() {
            return Ok(match of_split(path) {
                true => Kind::Folder,
                false if has_logs(path) && Folder::read(name)?.pool.is_empty() => Kind::Run,
                false => Kind::Bundle,
            });
        }
        // `m.system.moonlet`, and `system.moonlet` as in a folder of `split`
        let file = path.file_name().map_or(String::new(), |f| format!(".{}", f.to_string_lossy()));
        let ends = [(".logical.moonlet", Kind::Model), (".topo.moonlet", Kind::Topology), (".place.moonlet", Kind::Placement), (".system.moonlet", Kind::System)];
        ends.into_iter().find(|(end, _)| file.ends_with(end)).map(|(_, k)| k).ok_or_else(|| Error::Kind { file: name.to_string(), right: misnamed(&file[1..]).flatten() })
    }

    /// `wanted` is what these kinds are called.
    pub fn one_of(name: &str, these: &[Kind], wanted: &'static str) -> Result<Kind, Error> {
        let kind = Kind::of(name)?;
        if these.contains(&kind) { Ok(kind) } else { Err(Error::OtherKind { file: name.to_string(), kind: kind.name(), wanted }) }
    }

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
            Kind::Run => "a folder with the logs of a run",
        }
    }
}
