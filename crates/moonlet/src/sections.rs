//! System files with several programs, each on its own devices. **Provisional: the syntax may change** (`SPEC.md` 1.4).
//!
//! [`crate::System`] stays the type for a file with one unnamed program, which is what a generator normally makes. [`SystemFile`]
//! covers both: such a file is a [`SystemFile`] with one [`Section`] that has no [`Head`]. So code that knows only `System` keeps
//! working, and refuses the new files with an error instead of misreading them.

use crate::error::{GroupError, ParseError};
use crate::ops::{self, Instructions, Kind, OpDef};
use crate::print::list;
use crate::system::{order, write_file, Part, Program, Reader, System};
use crate::topology::{ElementId, Topology};
use crate::types::{BinaryName, Coord, Digit, InstrRef, Name, ValueName};
use crate::verify::Levels;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

/// A topology and the programs that run on it: the content of one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemFile {
    pub topology: Topology,
    /// The definitions that the file brings, for all its programs. **Provisional** (SPEC 1.5).
    pub ops: Vec<Arc<OpDef>>,
    /// In the order of the file.
    pub sections: Vec<Section>,
}

/// One program of a file. The names of its values, instructions and axes mean something only within it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    /// `None` for the unnamed program, which runs on all devices of the first kind.
    pub head: Option<Head>,
    pub program: Program,
    /// In the order of the text. Empty only if the program has a head.
    pub returns: Vec<ValueName>,
}

/// `prep on cpu[0]`: the name of a program and its devices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Head {
    pub name: Name,
    pub on: Group,
}

/// `chip[1, 0..3]`: devices of one kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    pub kind: Name,
    /// Outermost first, as in the names of elements.
    pub index: Vec<Span>,
}

/// One number of a [`Group`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Span {
    /// `1`: the devices do not differ in this number, so it cannot split anything.
    One(usize),
    /// `0..3`, both ends included: a level of the program, counted from 0 within the group.
    Range(usize, usize),
}

/// The devices that a [`Group`] stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Devices {
    /// The levels of the program: the numbers written as ranges, with their counts within the group.
    pub levels: Levels,
    /// In the order of their numbers within the program: the last range changes fastest.
    pub elements: Vec<ElementId>,
    /// Where each one is in the topology, outermost first.
    pub coords: Vec<Vec<Coord>>,
}

impl SystemFile {
    /// Puts the instructions of every program in canonical order. There are no `op` lines; set [`SystemFile::ops`] to write some.
    pub fn new(topology: Topology, sections: Vec<Section>) -> SystemFile {
        let mut file = SystemFile { topology, ops: vec![], sections };
        let order = file.order();
        for (k, s) in file.sections.iter_mut().enumerate() {
            s.program.instrs = order.iter().filter(|o| o.0 == k).map(|o| s.program.instrs[o.1].clone().arranged()).collect();
        }
        file
    }

    /// Reads the text of one file. `file` is the name to use in errors.
    pub fn parse(file: &str, text: &str) -> Result<SystemFile, ParseError> {
        SystemFile::parse_with(file, text, &ops::known())
    }

    /// Like [`SystemFile::parse`], with another table of instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<SystemFile, ParseError> {
        Reader::new(file, text, known)?.file()
    }

    /// The canonical order of the instructions of all programs together (SPEC 1.4), as (section, instruction). Every program is
    /// written in this order with the lines of the others left out.
    pub fn order(&self) -> Vec<(usize, usize)> {
        order(&self.topology.device, &self.parts())
    }

    /// The levels of the devices of program number `section`.
    pub fn levels(&self, section: usize) -> Result<Levels, GroupError> {
        let s = &self.sections[section];
        Ok(match &s.head {
            None => s.program.levels(&self.topology)?,
            Some(h) => h.on.devices(&self.topology)?.levels,
        })
    }

    /// The number of the section with this name.
    pub fn section(&self, name: &Name) -> Option<usize> {
        self.sections.iter().position(|s| s.name() == Some(name))
    }

    /// The values of a program that other programs get, and the `move` that gets each.
    pub fn sent(&self, name: &Name) -> Vec<(&ValueName, InstrRef)> {
        let mut out = vec![];
        for s in &self.sections {
            for p in &s.program.instrs {
                if let Kind::Move { x, from } = p.instr.op.kind() && from == name {
                    out.push((x, InstrRef { section: s.name().cloned(), binary: p.binary.clone(), id: p.instr.id.clone() }));
                }
            }
        }
        out
    }

    pub(crate) fn parts(&self) -> Vec<Part<'_>> {
        self.sections.iter().map(|s| Part { head: s.head.as_ref(), program: &s.program, returns: &s.returns }).collect()
    }
}

impl From<System> for SystemFile {
    fn from(s: System) -> SystemFile {
        SystemFile { topology: s.topology, ops: s.ops, sections: vec![Section { head: None, program: s.program, returns: s.returns }] }
    }
}

impl Section {
    /// `None` for the unnamed program.
    pub fn name(&self) -> Option<&Name> {
        self.head.as_ref().map(|h| &h.name)
    }
}

impl Group {
    /// `Err` says why the topology does not have these devices, or that they are not supported yet (GR2).
    pub fn devices(&self, t: &Topology) -> Result<Devices, GroupError> {
        let (all, graph) = (t.levels()?, t.graph()?);
        let first = self.kind == t.device;
        if let Some(o) = t.overrides.iter().find(|o| t.levels.iter().any(|l| l.name == o.name && (l.count != o.count || l.link.kind != o.link.kind))) {
            return Err(GroupError::Uneven { line: o.to_string() });
        }
        if let Some(l) = graph.levels.iter().find(|l| l.inherited) {
            return Err(GroupError::Inherited { level: l.sub.clone() });
        }
        if let Some(m) = t.memories.first() {
            return Err(GroupError::Memories { line: m.to_string() });
        }
        // the devices of the level lines come first, before all switches
        let have: HashSet<&ElementId> = match first {
            true => graph.elements.iter().map(|(e, _)| e).take_while(|e| e.base.as_str() == t.device.as_str()).collect(),
            false => graph.elements.iter().filter(|(e, k)| e.base.as_str() == self.kind.as_str() && k.as_str() == "device").map(|(e, _)| e).collect(),
        };
        let Some(numbers) = have.iter().next().map(|e| e.index.len()) else {
            return Err(GroupError::NotDevices { kind: self.kind.clone() });
        };
        let depth = all.levels.len();
        if self.index.len() != numbers || numbers > depth {
            return Err(GroupError::Numbers { kind: self.kind.clone(), numbers, most: depth, found: self.index.len(), group: self.to_string() });
        }
        // The numbers have the names of the levels; the innermost one that of the kind. The links are those of the levels, which is
        // right only for the first kind. The verifier refuses communication within the others (MV5)
        let mut levels = all.levels;
        levels.truncate(numbers);
        if let Some(l) = levels.get_mut(depth - 1) {
            l.name = self.kind.clone();
        }
        if levels.iter().enumerate().any(|(i, l)| levels[..i].iter().any(|k| k.name == l.name)) {
            return Err(GroupError::NameOfLevel { kind: self.kind.clone() });
        }
        let mut addresses = vec![vec![]];
        for (at, s) in self.index.iter().enumerate() {
            let (lo, hi) = s.ends();
            let last = have.iter().map(|e| e.index[at]).max().unwrap_or(0);
            if lo > hi || hi > last {
                return Err(GroupError::Outside { group: self.to_string(), last, numbers: s.to_string() });
            }
            addresses = addresses.into_iter().flat_map(|a: Vec<usize>| (lo..=hi).map(move |k| [&a[..], &[k]].concat())).collect();
        }
        let base = BinaryName::new(self.kind.as_str()).expect("a name is also a binary name");
        let elements: Vec<_> = addresses.into_iter().map(|index| ElementId { base: base.clone(), index }).collect();
        if let Some(e) = elements.iter().find(|e| !have.contains(e)) {
            return Err(GroupError::NoElement { group: self.to_string(), element: e.clone() });
        }
        let coord = |(l, k): (&crate::verify::Level, &usize)| Coord { digit: Digit { level: l.name.clone(), part: None }, index: *k };
        let coords = elements.iter().map(|e| levels.iter().zip(&e.index).map(coord).collect()).collect();
        let spans = levels.into_iter().zip(&self.index);
        let levels: Vec<_> = spans.filter_map(|(l, s)| matches!(s, Span::Range(..)).then(|| crate::verify::Level { count: s.count(), ..l })).collect();
        let switches = all.switches.into_iter().filter(|s| levels.iter().any(|l| l.name == s.level)).collect();
        Ok(Devices { levels: Levels { leaf: base, levels, switches }, elements, coords })
    }
}

impl Span {
    fn ends(&self) -> (usize, usize) {
        match *self {
            Span::One(k) => (k, k),
            Span::Range(lo, hi) => (lo, hi),
        }
    }

    /// Only for a range that does not end before it starts.
    fn count(&self) -> usize {
        let (lo, hi) = self.ends();
        hi - lo + 1
    }
}

impl fmt::Display for SystemFile {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write_file(f, &self.topology, &self.ops, &self.parts())
    }
}

impl fmt::Display for Head {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} on {}", self.name, self.on)
    }
}

impl fmt::Display for Group {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}[", self.kind)?;
        list(f, &self.index, ", ")?;
        f.write_str("]")
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Span::One(k) => write!(f, "{k}"),
            Span::Range(lo, hi) => write!(f, "{lo}..{hi}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    const TOPOLOGY: &str = "\
level chip device
level node = chip × 4  nvswitch bw=900
level pod = node × 2  ib bw=50
";

    /// The devices of `on`, such as `chip[0, 1..2]`, if these lines follow the levels.
    fn devices(lines: &str, on: &str) -> Result<Devices, GroupError> {
        let topology = Topology::parse("t", &format!("{TOPOLOGY}{lines}")).unwrap();
        let (kind, index) = on.strip_suffix(']').unwrap().split_once('[').unwrap();
        let number = |n: &str| n.parse().unwrap();
        let span = |s: &str| s.split_once("..").map_or_else(|| Span::One(number(s)), |(a, b)| Span::Range(number(a), number(b)));
        Group { kind: Name::new(kind).unwrap(), index: index.split(", ").map(span).collect() }.devices(&topology)
    }

    fn elements(d: &Devices) -> String {
        d.elements.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" ")
    }

    /// Level × count, for the levels that a program on these devices has.
    fn levels(d: &Devices) -> String {
        d.levels.levels.iter().map(|l| format!("{} × {}", l.name, l.count)).collect::<Vec<_>>().join(", ")
    }

    #[test_case("chip[0..1, 0..3]", "node × 2, chip × 4"; "all")]
    #[test_case("chip[1, 1..2]", "chip × 2"; "a part of one node")]
    #[test_case("chip[0..1, 3]", "node × 2"; "one of every node")]
    #[test_case("chip[0..0, 2..3]", "node × 1, chip × 2"; "a range with one number is a level too")]
    #[test_case("chip[0, 0]", ""; "one device")]
    fn a_range_is_a_level(on: &str, want: &str) {
        assert_eq!(levels(&devices("", on).unwrap()), want);
    }

    #[test]
    fn devices_are_counted_from_the_innermost_number() {
        let d = devices("", "chip[0..1, 1..2]").unwrap();
        assert_eq!(elements(&d), "chip[0,1] chip[0,2] chip[1,1] chip[1,2]");
        // where they are in the topology, not in the group
        assert_eq!(d.coords[2].iter().map(|c| c.to_string()).collect::<Vec<_>>(), ["node:1", "chip:1"]);
    }

    #[test]
    fn only_the_switches_of_the_levels_are_there() {
        let switches = |on: &str| devices("", on).unwrap().levels.switches.iter().map(|s| s.element.to_string()).collect::<Vec<_>>();
        assert_eq!(switches("chip[0..1, 0..3]"), ["sw.node", "sw.pod"]);
        assert_eq!(switches("chip[0, 0..3]"), ["sw.node"]);
    }

    /// `element` lines can add devices, with fewer numbers than the levels have.
    #[test]
    fn devices_of_another_kind() {
        let d = devices("element cpu[0..1] device\n", "cpu[0..1]").unwrap();
        assert_eq!((elements(&d).as_str(), levels(&d).as_str()), ("cpu[0] cpu[1]", "node × 2"));
        let d = devices("element cpu[0..1, 0..2] device\n", "cpu[0, 0..2]").unwrap();
        assert_eq!((elements(&d).as_str(), levels(&d).as_str()), ("cpu[0,0] cpu[0,1] cpu[0,2]", "cpu × 3"));
    }

    #[test_case("", "chip[0, 0..4]" => matches GroupError::Outside { last: 3, .. }; "a number that no chip has")]
    #[test_case("", "chip[0, 2..1]" => matches GroupError::Outside { .. }; "a range that ends before it starts")]
    #[test_case("", "chip[0]" => matches GroupError::Numbers { numbers: 2, found: 1, .. }; "too few numbers")]
    #[test_case("", "gpu[0]" => matches GroupError::NotDevices { .. }; "no such element")]
    #[test_case("element nic[0..1] nic\n", "nic[0]" => matches GroupError::NotDevices { .. }; "an element that does not compute")]
    #[test_case("element cpu[0, 0, 0] device\n", "cpu[0, 0, 0]" => matches GroupError::Numbers { numbers: 3, most: 2, .. }; "more numbers than levels")]
    #[test_case("element cpu[0, 0] device\nelement cpu[1, 1] device\n", "cpu[0..1, 0..1]" => matches GroupError::NoElement { .. }; "one of them is missing")]
    #[test_case("element node[0, 0..1] device\n", "node[0, 0..1]" => matches GroupError::NameOfLevel { .. }; "a kind with the name of an outer level")]
    #[test_case("level node[1] = chip × 3  nvswitch bw=900\n", "chip[0, 0..3]" => matches GroupError::Uneven { .. }; "a node with fewer chips")]
    #[test_case("level node[1] = chip × 4  pcie bw=64\n", "chip[0, 0..3]" => matches GroupError::Uneven { .. }; "a node with another link")]
    #[test_case("insert half = chip × 2 in node\n", "chip[0, 0..3]" => matches GroupError::Inherited { .. }; "a level without a switch")]
    fn refused(lines: &str, on: &str) -> GroupError {
        devices(lines, on).unwrap_err()
    }

    #[test]
    fn a_node_can_differ_in_bandwidth() {
        assert_eq!(levels(&devices("level node[1] = chip × 4  nvswitch bw=450\n", "chip[0..1, 0..3]").unwrap()), "node × 2, chip × 4");
    }

    #[test]
    fn a_section_is_found_by_its_name() {
        let name = |n: &str| Name::new(n).unwrap();
        let section = |n: &str| Section { head: Some(Head { name: name(n), on: Group { kind: name("chip"), index: vec![] } }), program: Program::default(), returns: vec![] };
        let file = SystemFile { topology: Topology::parse("t", TOPOLOGY).unwrap(), ops: vec![], sections: ["a", "b", "c"].map(section).into() };
        assert_eq!(["a", "b", "c", "d"].map(|n| file.section(&name(n))), [Some(0), Some(1), Some(2), None]);
    }
}
