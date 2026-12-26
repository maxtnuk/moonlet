//! `moonlet show` for one line of communication. The answer is from [`moonlet_compile::why`]; here a placement is compared with the plan first.

use crate::error::Error;
use crate::model::Sources;
use moonlet::{Section, System, SystemFile, Topology};
use moonlet_same::{Answer, Unclear};
use moonlet_compile::why::{Origin, Why};

/// `placement` is the one that the system was made from.
pub fn run(file: &str, text: &str, id: &str, w: usize, placement: Option<&Sources>) -> Result<String, Error> {
    let why = Why::new(SystemFile::parse(file, text)?).map_err(Error::file(file))?;
    let origin = placement.map(|p| origin(p, file, why.system())).transpose()?;
    why.line(id, w, origin.as_ref()).map_err(Error::file(file))
}

/// The answers for all lines that communicate, each with the name of its line.
pub fn every(file: &str, text: &str, w: usize, placement: Option<&Sources>) -> Result<Vec<(String, String)>, Error> {
    let why = Why::new(SystemFile::parse(file, text)?)?;
    let origin = placement.map(|p| origin(p, file, why.system())).transpose()?;
    Ok(why.every(w, origin.as_ref())?)
}

/// What the plan was made from. Prints warnings. An error if the placement is of something else than the system, which must have no violations.
fn origin(sources: &Sources, file: &str, system: &SystemFile) -> Result<Origin, Error> {
    let written_out = if system.has_layers() { Some(system.clone().unroll_layers()?) } else { None };
    let whole = written_out.as_ref().unwrap_or(system);
    let [Section { head: None, program, returns }] = &whole.sections[..] else { return Err(Error::WhyPrograms) };
    let system = System { topology: whole.topology.clone(), ops: whole.ops.clone(), program: program.clone(), returns: returns.clone() };
    let (flat, _) = sources.flat(false)?;
    let topology = sources.topology()?;
    let (plan, _) = sources.plan(&flat, &topology)?;
    let (here, there) = (levels(&system.topology)?, levels(&topology)?);
    if here != there {
        return Err(Error::WhyDevices { file: file.to_string(), here, topology: sources.topology.name.clone(), there });
    }
    let placement = &sources.file.name;
    let other = |why: String| Error::WhyOther { file: file.to_string(), placement: placement.clone(), why };
    let origin = Origin::new(placement, &sources.file.text, plan);
    let differs = origin.differs(whole).map(|d| format!("{file}: warning: this is not what {placement} makes: {d}"));
    let unclear = match sources.same(&flat, &system, &[]) {
        Ok(Answer::Same(_)) => None,
        Ok(Answer::Different(d)) => return Err(other(d.problem.show(&sources.logical.name, &sources.logical.text).trim_end().to_string())),
        Err(why) if why.is_broken() => return Err(other(why.to_string())),
        Err(why @ Unclear::Unproven(_)) => Some(format!("{file}: warning: it is not certain that this computes the model of {placement}: {why}")),
        Err(why) => Some(format!("{file}: warning: this was not compared with the model of {placement}: {why}")),
    };
    differs.iter().chain(&unclear).for_each(|w| eprintln!("{w}"));
    Ok(origin)
}

/// The levels with their counts: `board 2, core 4`.
fn levels(t: &Topology) -> Result<String, Error> {
    Ok(t.levels()?.levels.iter().map(|l| format!("{} {}", l.name, l.count)).collect::<Vec<_>>().join(", "))
}
