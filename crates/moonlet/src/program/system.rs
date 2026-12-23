//! System IR: topology and program in one file (grammar in `SPEC.md` 1.2). Files with several programs are in [`crate::sections`].
//!
//! Reading is strict: one space or one line out of canonical form is an error, so text that parses prints back byte for byte.
//! Only a [`Decimal`](crate::Decimal) can be written in several ways.
//! Binaries without instructions are not written; the topology says which exist ([`crate::topology::Graph::binaries`]).

use super::lines::{in_block, order};
use crate::error::{ParseError, ParseReason, TopologyError};
use crate::ops::{self, Instructions, OpDef};
use crate::parse::{alone, placed, read};
use crate::sections::{Head, Section, SystemFile};
use crate::topology::Topology;
use crate::types::{BinaryName, Instr, InstrRef, Name, ValueName};
use crate::verify::{first_program, Levels};
use std::fmt;
use std::sync::Arc;

pub use super::split::Split;

/// A topology and the program that runs on it: the content of one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct System {
    pub topology: Topology,
    /// The definitions that the file brings (`op` lines), so that any program can read it. **Provisional** (SPEC 1.5).
    pub ops: Vec<Arc<OpDef>>,
    pub program: Program,
    /// The final outputs, in the order of the text. At least one.
    pub returns: Vec<ValueName>,
}

/// The program of a [`System`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Program {
    /// Levels that the placement uses as several digits.
    pub splits: Vec<Split>,
    /// In canonical order when read from text; see [`Program::order`].
    pub instrs: Vec<Placed>,
}

/// An instruction and the binary that executes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    pub binary: BinaryName,
    pub instr: Instr,
}

impl System {
    /// Puts the instructions in canonical order. There are no `op` lines; set [`System::ops`] to write some.
    pub fn new(topology: Topology, mut program: Program, returns: Vec<ValueName>) -> System {
        let order = program.order(&topology.device);
        program.instrs = order.into_iter().map(|i| program.instrs[i].clone().arranged()).collect();
        System { topology, ops: vec![], program, returns }
    }

    /// What the topology rules need: the levels of the topology plus the digits this program splits them into.
    pub fn levels(&self) -> Result<Levels, TopologyError> {
        self.program.levels(&self.topology)
    }

    /// Reads the text of one file. `file` is the name to use in errors. An error if the file has named programs; [`SystemFile`] reads those.
    pub fn parse(file: &str, text: &str) -> Result<System, ParseError> {
        System::parse_with(file, text, &ops::known())
    }

    /// Like [`System::parse`], with another table of instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<System, ParseError> {
        let f = SystemFile::parse_with(file, text, known)?;
        let line = first_program(&f.topology, f.ops.len());
        let (topology, ops) = (f.topology, f.ops);
        match <[Section; 1]>::try_from(f.sections) {
            Ok([Section { head: None, program, returns }]) => Ok(System { topology, ops, program, returns }),
            _ => {
                Err(ParseError { file: file.to_string(), line, column: 0, reason: ParseReason::NamedPrograms, rule: None })
            }
        }
    }

    pub(crate) fn part(&self) -> Part<'_> {
        Part { head: None, program: &self.program, returns: &self.returns }
    }
}

/// One program of a file, whichever type holds it.
#[derive(Clone, Copy)]
pub(crate) struct Part<'a> {
    pub(crate) head: Option<&'a Head>,
    pub(crate) program: &'a Program,
    /// Empty if it returns nothing.
    pub(crate) returns: &'a [ValueName],
}

impl<'a> Part<'a> {
    pub(crate) fn name(&self) -> Option<&'a Name> {
        self.head.map(|h| &h.name)
    }
}

impl Program {
    /// The levels of an unnamed program: those of the topology, with the digits of the `split` lines.
    pub(crate) fn levels(&self, topology: &Topology) -> Result<Levels, TopologyError> {
        let mut levels = topology.levels()?;
        for l in &mut levels.levels {
            if let Some(s) = self.splits.iter().find(|s| s.level == l.name) {
                l.parts = s.parts.clone();
            }
        }
        Ok(levels)
    }

    /// The canonical order of instructions (SPEC 1.2). An instruction always comes after those its `after` names (except in an `after` cycle).
    ///
    /// Keeps the current order within each binary and looks only at the first remaining instruction of each. Among those whose
    /// dependencies are all written, takes a binary other than the leaf first, then the smallest binary name.
    pub fn order(&self, leaf: &Name) -> Vec<usize> {
        in_block(leaf.as_str(), &self.instrs)
    }

    /// All instructions, also those inside of others, which come directly after the one that they are in.
    pub fn every(&self) -> Vec<&Placed> {
        let mut all = vec![];
        self.instrs.iter().for_each(|p| p.collect(&mut all));
        all
    }

    /// How many lines of text the instructions have.
    pub(crate) fn height(&self) -> usize {
        self.instrs.iter().map(|p| p.instr.height()).sum()
    }
}

impl fmt::Display for System {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write_file(f, &self.topology, &self.ops, &[self.part()])
    }
}

/// The canonical text of a file.
pub(crate) fn write_file(f: &mut fmt::Formatter, topology: &Topology, ops: &[Arc<OpDef>], parts: &[Part]) -> fmt::Result {
    writeln!(f, "topology")?;
    for l in topology.to_string().lines() {
        writeln!(f, "  {l}")?;
    }
    if !ops.is_empty() {
        writeln!(f)?;
    }
    ops.iter().try_for_each(|d| writeln!(f, "op {d}"))?;
    let order = order(&topology.device, parts);
    for (k, p) in parts.iter().enumerate() {
        f.write_str("\nprogram")?;
        p.head.iter().try_for_each(|h| write!(f, " {h}"))?;
        f.write_str("\n")?;
        for s in &p.program.splits {
            writeln!(f, "  {s}")?;
        }
        for (_, i) in order.iter().filter(|o| o.0 == k) {
            f.write_str("  ")?;
            p.program.instrs[*i].write(f, 1)?;
            f.write_str("\n")?;
        }
        if !p.returns.is_empty() {
            f.write_str("  return ")?;
            crate::print::list(f, p.returns, ", ")?;
            f.write_str("\n")?;
        }
    }
    Ok(())
}

impl fmt::Display for Placed {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.write(f, 0)
    }
}

impl Placed {
    /// The name of this line, for the lines of the same program.
    pub fn at(&self) -> InstrRef {
        self.at_in(None)
    }

    /// The name of this line in a file with named programs, of which `section` is its own.
    pub fn at_in(&self, section: Option<&Name>) -> InstrRef {
        InstrRef { section: section.cloned(), binary: self.binary.clone(), id: self.instr.id.clone() }
    }

    /// The lines inside of it stand on lines of their own, two spaces further in than this one, which is at `depth`.
    fn write(&self, f: &mut fmt::Formatter, depth: usize) -> fmt::Result {
        write!(f, "{}:{}", self.binary, self.instr)?;
        let start = |f: &mut fmt::Formatter| write!(f, "\n{:1$}", "", 2 * depth + 2);
        for b in &self.instr.bodies {
            for i in in_block(self.binary.as_str(), &b.lines) {
                start(f)?;
                b.lines[i].write(f, depth + 1)?;
            }
            start(f)?;
            f.write_str("yield ")?;
            crate::print::list(f, &b.yields, ", ")?;
        }
        Ok(())
    }

    /// With the lines inside of it in canonical order.
    pub(crate) fn arranged(mut self) -> Placed {
        for b in &mut self.instr.bodies {
            let order = in_block(self.binary.as_str(), &b.lines);
            b.lines = order.into_iter().map(|i| b.lines[i].clone().arranged()).collect();
        }
        self
    }

    /// This instruction and all inside of it, which come directly after the one that they are in.
    pub fn every(&self) -> Vec<&Placed> {
        let mut all = vec![];
        self.collect(&mut all);
        all
    }

    fn collect<'a>(&'a self, all: &mut Vec<&'a Placed>) {
        all.push(self);
        self.instr.bodies.iter().flat_map(|b| &b.lines).for_each(|p| p.collect(all));
    }

    /// Reads one instruction line, without the indentation, that can also use the definitions of its file.
    pub fn read(line: &str, ops: &[Arc<OpDef>]) -> Result<Placed, ParseReason> {
        Placed::read_with(line, ops, &ops::known())
    }

    /// Like [`Placed::read`], with another table than the default one.
    pub fn read_with(line: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseReason> {
        let p = read(line, placed(known, ops)).map_err(|e| e.reason)?;
        Ok(Placed { instr: alone(p.instr)?, ..p })
    }
}

impl std::str::FromStr for Placed {
    type Err = ParseReason;
    /// Reads one instruction line, without the indentation.
    fn from_str(line: &str) -> Result<Placed, ParseReason> {
        Placed::read(line, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case(None, "chip:m1@15"; "in its own program")]
    #[test_case(Some("prep"), "prep/chip:m1@15"; "in a file with named programs")]
    fn a_line_has_a_name(section: Option<&str>, want: &str) {
        let p: Placed = "chip:m1@15: matmul x[tok, hidden], W[hidden, ffn] contract=hidden → y : {tok:8, ffn:16} f64 ^".parse().unwrap();
        let section = section.and_then(Name::new);
        assert_eq!(p.at_in(section.as_ref()).to_string(), want);
        assert_eq!(p.at(), p.at_in(None));
    }
}
