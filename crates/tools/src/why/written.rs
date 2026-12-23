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
    section: usize,
    /// The loops that it is in, the outermost first.
    loops: Vec<&'a InstrId>,
    pub at: InstrRef,
    pub placed: &'a Placed,
}

impl<'a> Written<'a> {
    /// All lines, also those inside of loops.
    pub fn all(system: &'a SystemFile) -> Vec<Written<'a>> {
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
    pub fn find(system: &'a SystemFile, id: &str, looped: Option<InstrRef>) -> Result<(usize, &'a Placed), Error> {
        let all = Written::all(system);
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

    fn own(&self) -> String {
        self.placed.at().to_string()
    }

    /// Its name with the program and the loops.
    fn full(&self) -> String {
        let program = self.at.section.iter().map(Name::to_string);
        program.chain(self.loops.iter().map(|l| l.to_string())).chain([self.own()]).collect::<Vec<_>>().join("/")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const TEXT: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
  chip:ld1: load x ← ext → x : {a:6} f32 ^
  chip:lp1: loop i:3 → y : {a:6} f32 ^  after(chip:ld1)
    chip:e1: silu x[a/i] → p : {a:6/i} f32 ^chip
    yield p
  chip:lp2: loop i:3 → z : {a:6} f32 ^  after(chip:lp1)
    chip:e1: silu y[a/i] → p : {a:6/i} f32 ^chip
    yield p
  return z
";

    #[test_case("chip:ld1" => "0 ld1"; "a line of the program")]
    #[test_case("lp2/chip:e1" => "0 e1"; "the loop says which one")]
    #[test_case("chip:e1" => "several lines have the name chip:e1; give the program or the loop too: lp1/chip:e1, lp2/chip:e1"; "in both loops")]
    #[test_case("lp3/chip:e1" => "there is no line lp3/chip:e1; the lines that communicate are none"; "there is no such loop")]
    fn found(id: &str) -> String {
        let system = SystemFile::parse("x", TEXT).unwrap();
        Written::find(&system, id, None).map_or_else(|e| e.to_string(), |(section, p)| format!("{section} {}", p.instr.id))
    }
}
