//! The lines of a file by the names that somebody can give them.

use crate::error::Error;
use crate::text::some;
use super::NAMED;
use moonlet::{InstrId, InstrRef, Name, Placed, SystemFile};
use moonlet::ops::Kind;

fn talks(p: &Placed) -> bool {
    matches!(p.instr.op.kind(), Kind::Send { .. } | Kind::Move { .. } | Kind::Collective(_))
}

/// A line of the file.
pub struct Written<'a> {
    pub section: usize,
    /// The loops that it is in, the outermost first.
    pub loops: Vec<&'a InstrId>,
    pub at: InstrRef,
    pub placed: &'a Placed,
}

impl Written<'_> {
    /// Whether somebody means this line. The names of the program and of the loops can be left out: `train/lp1/noc:ar1` is also
    /// `train/noc:ar1`, `lp1/noc:ar1` and `noc:ar1`.
    pub fn called(&self, id: &str) -> bool {
        let (before, name) = id.rsplit_once('/').map_or((None, id), |(b, n)| (Some(b), n));
        if self.own() != name {
            return false;
        }
        let Some(before) = before else { return true };
        let program = self.at.section.as_ref().map(Name::to_string);
        let all: Vec<String> = self.loops.iter().map(|l| l.to_string()).collect();
        (0..=all.len()).any(|k| {
            let loops = &all[k..];
            let with = program.iter().chain(loops).map(String::as_str).collect::<Vec<_>>().join("/");
            (!loops.is_empty() && loops.join("/") == before) || (program.is_some() && with == before)
        })
    }

    pub fn own(&self) -> String {
        self.placed.at().to_string()
    }

    /// Its name with the program and the loops.
    pub fn full(&self) -> String {
        let program = self.at.section.iter().map(Name::to_string);
        program.chain(self.loops.iter().map(|l| l.to_string())).chain([self.own()]).collect::<Vec<_>>().join("/")
    }
}

/// All lines, also those inside of loops.
pub fn every(system: &SystemFile) -> Vec<Written<'_>> {
    fn add<'a>(section: usize, name: Option<&Name>, p: &'a Placed, loops: &[&'a InstrId], out: &mut Vec<Written<'a>>) {
        out.push(Written { section, loops: loops.to_vec(), at: p.at_in(name), placed: p });
        let inside = [loops, &[&p.instr.id]].concat();
        p.instr.bodies.iter().flat_map(|b| &b.lines).for_each(|l| add(section, name, l, &inside, out));
    }
    let mut all = vec![];
    for (k, s) in system.sections.iter().enumerate() {
        s.program.instrs.iter().for_each(|p| add(k, s.name(), p, &[], &mut all));
    }
    all
}

/// The program and the line. `looped` is the line that is meant if the loops over layers are not written out.
pub fn find<'a>(system: &'a SystemFile, id: &str, looped: Option<InstrRef>) -> Result<(usize, &'a Placed), Error> {
    let all = every(system);
    let found: Vec<&Written> = all.iter().filter(|l| l.called(id)).collect();
    match found[..] {
        [l] => return Ok((l.section, l.placed)),
        [] => {}
        _ => return Err(Error::WhySeveral { id: id.to_string(), all: found.iter().map(|l| l.full()).collect::<Vec<_>>().join(", ") }),
    }
    if let Some(r) = looped {
        let rounds = all.iter().map(|l| &l.at).filter(|a| (&a.section, &a.binary, &a.id.name) == (&r.section, &r.binary, &r.id.name));
        return Err(Error::WhyRound { line: r.clone().into(), rounds: some(rounds.map(InstrRef::to_string), NAMED).join(", ") });
    }
    let talk = all.iter().filter(|l| talks(l.placed)).map(Written::full);
    Err(Error::WhyNoLine { id: id.to_string(), known: some(talk, 2 * NAMED).join(", ") })
}
