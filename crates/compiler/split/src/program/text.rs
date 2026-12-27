//! The text of device programs. **Provisional.** Only a [`Decimal`](moonlet::Decimal) can be written in several ways; `split` writes the canonical one.

use super::lines::{form, levels, misfit, Cursor};
use super::{DeviceProgram, Step};
use crate::{Crew, Machine};
use moonlet::ops::{Instructions, Kind};
use moonlet::topology::MemoryLine;
use moonlet::{counted, ops, Name, OpDef, ParseError, ParseReason, Placed};
use std::fmt::{self, Display};
use std::sync::Arc;

const PROGRAM_TITLE: &str = "moonlet device program (provisional)";

impl DeviceProgram {
    /// `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<DeviceProgram, ParseError> {
        DeviceProgram::parse_with(file, text, &ops::known())
    }

    /// With another table of instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<DeviceProgram, ParseError> {
        Cursor::read(file, text, |c| {
            c.exact(PROGRAM_TITLE)?;
            let source = c.fingerprint()?;
            let Head { section, crews, machine, memories, ops } = Head::read(c, known)?;
            c.exact("program")?;
            let (mut steps, mut returns) = (vec![], vec![]);
            while let Ok(line) = c.next() {
                let line = line.strip_prefix("  ").ok_or_else(|| form("expected a line indented by two spaces"))?;
                match line.strip_prefix("return ") {
                    Some(all) => returns = all.split(", ").map(str::parse).collect::<Result<_, _>>()?,
                    None if c.inside().next().is_some() => steps.push(Step { section: section.clone(), placed: with_bodies(c, line, &ops, known)?, receives: false }),
                    None => steps.push(Step::read_in(line, section.as_ref(), &ops, known)?),
                }
            }
            Ok(DeviceProgram { source, section, crews, machine, memories, ops, steps, returns })
        })
    }
}

/// All that stands before `program`.
struct Head {
    section: Option<Name>,
    crews: Vec<Crew>,
    machine: Machine,
    memories: Vec<MemoryLine>,
    ops: Vec<Arc<OpDef>>,
}

impl Head {
    fn read(c: &mut Cursor, known: &Instructions) -> Result<Head, ParseReason> {
        let first = c.next()?;
        match first.strip_prefix("section ") {
            Some(name) => Head::of_section(c, name, known),
            None => Head::of_levels(c, first, known),
        }
    }

    fn of_section(c: &mut Cursor, name: &str, known: &Instructions) -> Result<Head, ParseReason> {
        let name = Name::new(name).ok_or_else(|| form("expected the name of a program"))?;
        let (mut crews, mut ops) = (vec![], vec![]);
        loop {
            match c.next()? {
                "" => break,
                line if defines(line, &mut ops, known)? => {}
                line => crews.push(Crew::read(line)?),
            }
        }
        let own = crews.iter().find(|c| c.name == name).ok_or_else(|| form(format!("no line says which devices `{name}` has")))?;
        Ok(Head { section: Some(name), machine: own.machine.clone(), crews, memories: vec![], ops })
    }

    fn of_levels(c: &mut Cursor, first: &str, known: &Instructions) -> Result<Head, ParseReason> {
        let levels = levels(first.strip_prefix("levels ").ok_or_else(|| form("expected a line that starts with 'levels '"))?)?;
        let (mut splits, mut memories, mut ops) = (vec![], vec![], vec![]);
        let mut line = c.next()?;
        while !line.is_empty() {
            if line.starts_with("memory ") {
                memories.push(MemoryLine::read_with(line, known)?);
            } else if !defines(line, &mut ops, known)? {
                splits.push(line.parse()?);
            }
            line = c.next()?;
        }
        let machine = Machine::new(levels, splits).map_err(misfit)?;
        machine.fits(&memories)?;
        Ok(Head { section: None, crews: vec![], machine, memories, ops })
    }
}

/// `first` and the lines inside of it, which the cursor then has read.
fn with_bodies<'a>(c: &mut Cursor<'a>, first: &'a str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseReason> {
    let text: String = std::iter::once(first).chain(c.inside()).flat_map(|l| ["  ", l, "\n"]).collect();
    let placed = Placed::read_lines(&text, ops, known).map_err(|e| {
        c.at += e.line - 1;
        e.reason
    })?;
    (0..c.inside().count()).try_for_each(|_| c.next().map(drop))?;
    Ok(placed)
}

impl Display for DeviceProgram {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{PROGRAM_TITLE}\nsource {}\n", self.source)?;
        match &self.section {
            None => {
                writeln!(f, "levels {}", self.machine.levels())?;
                self.memories.iter().try_for_each(|m| writeln!(f, "{m}"))?;
                self.machine.splits().iter().try_for_each(|s| writeln!(f, "{s}"))?;
            }
            Some(name) => {
                writeln!(f, "section {name}")?;
                self.crews.iter().try_for_each(|c| writeln!(f, "{c}"))?;
            }
        }
        self.ops.iter().try_for_each(|d| writeln!(f, "op {d}"))?;
        f.write_str("\nprogram\n")?;
        for s in &self.steps {
            f.write_str("  ")?;
            if s.section != self.section {
                s.section.iter().try_for_each(|n| write!(f, "{n}/"))?;
            }
            // the lines inside of a line are indented with it
            writeln!(f, "{}", s.to_string().replace('\n', "\n  "))?;
        }
        if self.returns.is_empty() {
            return Ok(());
        }
        writeln!(f, "  return {}", self.returns.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "))
    }
}

impl Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let line = self.placed.to_string();
        // the first ": " ends the name of the instruction
        f.write_str(&if self.receives { line.replacen(": send ", ": recv ", 1) } else { line })
    }
}

impl std::str::FromStr for Step {
    type Err = ParseReason;
    fn from_str(line: &str) -> Result<Step, ParseReason> {
        Step::read(line, &[], &ops::known())
    }
}

/// Whether this is an `op` line. Its definition is then added to `ops`.
fn defines(line: &str, ops: &mut Vec<Arc<OpDef>>, known: &Instructions) -> Result<bool, ParseReason> {
    let Some(def) = line.strip_prefix("op ") else { return Ok(false) };
    known.declare(ops, OpDef::read_with(def, known)?)?;
    Ok(true)
}

impl Step {
    fn read(line: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Step, ParseReason> {
        let receives = line.split_once(": ").is_some_and(|(_, op)| op.starts_with("recv "));
        let placed = if receives { Placed::read_with(&line.replacen(": recv ", ": send ", 1), ops, known) } else { Placed::read_with(line, ops, known) }?;
        Ok(Step { section: None, placed, receives })
    }

    /// `train/pcie:mv1: …` is a line of another program than `own`.
    fn read_in(line: &str, own: Option<&Name>, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Step, ParseReason> {
        let other = line.split_once(':').and_then(|(binary, _)| binary.split_once('/')).filter(|_| own.is_some());
        let Some((name, _)) = other else {
            let s = Step::read(line, ops, known)?;
            let receives = s.receives || matches!(s.placed.instr.op.kind(), Kind::Move { .. });
            return Ok(Step { section: own.cloned(), receives, ..s });
        };
        let s = Step::read(&line[name.len() + 1..], ops, known)?;
        Ok(Step { section: Some(Name::new(name).ok_or_else(|| form("expected the name of a program before '/'"))?), ..s })
    }
}

/// `devices train on chip 0 1  levels chip × 2`. A program on a single device can have no levels.
impl Display for Crew {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "devices {} on {}", self.name, self.kind)?;
        self.devices.iter().try_for_each(|d| write!(f, " {d}"))?;
        let levels = self.machine.levels();
        if levels.is_empty() { Ok(()) } else { write!(f, "  levels {levels}") }
    }
}

impl Crew {
    fn read(line: &str) -> Result<Crew, ParseReason> {
        let wrong = || form(format!("expected `devices <program> on <kind> <number> …  levels …`, found `{line}`"));
        let (left, all) = line.split_once("  levels ").map_or((line, None), |(l, r)| (l, Some(r)));
        let (name, rest) = left.strip_prefix("devices ").and_then(|l| l.split_once(" on ")).ok_or_else(wrong)?;
        let (kind, devices) = rest.split_once(' ').ok_or_else(wrong)?;
        let devices = devices.split(' ').map(|d| d.parse().map_err(|_| wrong())).collect::<Result<Vec<_>, _>>()?;
        let machine = Machine::new(all.map_or(Ok(vec![]), levels)?, vec![]).map_err(misfit)?;
        if devices.len() != machine.devices() {
            return Err(form(format!("the levels make {}, but there are {}: `{line}`", counted(machine.devices(), "device"), devices.len())));
        }
        Ok(Crew { name: Name::new(name).ok_or_else(wrong)?, kind: Name::new(kind).ok_or_else(wrong)?, devices, machine })
    }
}

impl Machine {
    fn fits(&self, memories: &[MemoryLine]) -> Result<(), ParseReason> {
        let default = memories.iter().filter(|m| m.from.is_none()).count();
        if default != 1 && !memories.is_empty() {
            return Err(form(format!("one memory must have no from, the default one, but {default} have none")));
        }
        let mut outermost: Option<&MemoryLine> = None;
        for (k, m) in memories.iter().enumerate() {
            if memories[..k].iter().any(|o| o.name == m.name) {
                return Err(form(format!("there are two memories {}", m.name)));
            }
            if let Some(from) = m.from.as_ref().filter(|f| memories.iter().all(|o| o.name != f.memory)) {
                return Err(form(format!("there is no memory {}: {m}", from.memory)));
            }
            if self.has(&m.of) {
                continue;
            }
            let first = outermost.get_or_insert(m);
            if first.of != m.of {
                return Err(form(format!("{} and {} are not among the levels, but only one can be the name of the outermost group", first.of, m.of)));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::tests::{train, TRAIN};
    use test_case::test_case;

    #[test]
    fn definitions_are_there_in_a_named_program_too() {
        assert_eq!(train().ops.len(), 1);
        assert_eq!(train().to_string(), TRAIN);
    }

    #[test_case("section train", "section test", 7; "a program without devices")]
    #[test_case("× 2", "× 3", 5; "too few devices")]
    #[test_case("  chip:e1: twice", "  chip:e1: thrice", 10; "an unknown instruction")]
    #[test_case("tok:8} f64 @chip:1  after(p", "tok:8} f64  @chip:1  after(p", 9; "a space too many")]
    fn errors_are_on_their_line(old: &str, new: &str, line: usize) {
        assert_eq!(DeviceProgram::parse("t", &TRAIN.replacen(old, new, 1)).unwrap_err().line, line);
    }

    const MEMORIES: &str = "moonlet device program (provisional)
source fnv1a64:0000000000000000
levels chip × 2, core × 6
memory ram of board  dram size=16GiB
memory hbm of chip  dram size=1536MiB align=64  from ram bw=32
memory scratch of core  scratchpad size=512KiB  from hbm
split core = core.a:3 × core.b:2
op twice x{*} → {*}

program
  core:ld1: load x ← ext → x : {tok:8} f64 ^
  return x
";

    /// `board` is not among the levels, so it is the group of all devices.
    #[test]
    fn memories_of_every_level() {
        let p = DeviceProgram::parse("t", MEMORIES).unwrap();
        assert_eq!(p.to_string(), MEMORIES);
        assert_eq!(p.memories.iter().map(|m| (m.name.as_str(), p.machine.sharing(&m.of))).collect::<Vec<_>>(), [("ram", 12), ("hbm", 6), ("scratch", 1)]);
    }

    #[test_case("of core", "of rack" => "board and rack are not among the levels, but only one can be the name of the outermost group"; "two groups without a level")]
    #[test_case("size=16GiB", "size=16GiB  from hbm" => "one memory must have no from, the default one, but 0 have none"; "no default memory")]
    #[test_case(" align=64  from ram bw=32", "" => "one memory must have no from, the default one, but 2 have none"; "two default memories")]
    #[test_case("memory scratch", "memory hbm" => "there are two memories hbm"; "a name twice")]
    #[test_case("  from hbm", "  from l2" => "there is no memory l2: memory scratch of core  scratchpad size=512KiB  from l2"; "from nowhere")]
    #[test_case("scratchpad size", "sram size" => "unknown kind of memory `sram`; there are `cache`, `dram`, `scratchpad`. Another one has to be registered in the program that reads the file (`moonlet::memory::register`)"; "an unknown kind")]
    #[test_case("16GiB", "16384MiB" => "the canonical form has `memory ram of board  dram size=16GiB` here"; "a size in another unit")]
    #[test_case("memory ram of board  dram size=16GiB\n", "" => "one memory must have no from, the default one, but 0 have none"; "the default memory is missing")]
    fn wrong_memories(old: &str, new: &str) -> String {
        assert!(MEMORIES.contains(old));
        DeviceProgram::parse("t", &MEMORIES.replacen(old, new, 1)).unwrap_err().reason.to_string()
    }
}
