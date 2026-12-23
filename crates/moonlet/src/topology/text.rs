//! Reading and canonical output of topology text.

use super::{Bandwidth, ComputeLine, EdgeLine, ElementIndex, ElementLine, EndIndex, Endpoint, From, IndexStart, InsertLine, LevelLine, Link, MemoryLine, OverrideLine, Shape, Topology};
use crate::types::{BinaryName, Name};
use crate::error::{MemoryKindError, ParseError, ParseReason, TopologyError};
use crate::ops::{self, Instructions};
use crate::parse::{after, binary_name, list, name, not, num, read, refuse, text, Fail, Res, Why};
use crate::rule::Rule;
use std::fmt::{self, Display, Formatter};
use winnow::combinator::{alt, cut_err, delimited, fail, opt, preceded, repeat, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::seq;
use winnow::token::take_while;

enum Line {
    Device(Name),
    Level(LevelLine),
    Override(OverrideLine),
    Insert(InsertLine),
    Element(ElementLine),
    Edge(EdgeLine),
    Memory(MemoryLine),
    Compute(ComputeLine),
}

impl Topology {
    /// Reads `.topo` text. People write it by hand, so spacing, comments and line order are free, but an unknown word is an error.
    /// Lines that are fine alone but do not fit together (no such level or element) are also an error, with line number 0.
    pub fn parse(file: &str, text: &str) -> Result<Topology, ParseError> {
        Topology::parse_with(file, text, &ops::known())
    }

    /// Like [`Topology::parse`], with another table of kinds of memory and instructions than the default one.
    pub fn parse_with(file: &str, text: &str, known: &Instructions) -> Result<Topology, ParseError> {
        let fail = |line, column, reason| ParseError { file: file.to_string(), line, column, reason, rule: Some(Rule::F1) };
        let mut device = None;
        let mut t = Topology { device: Name::new("x").unwrap(), levels: vec![], overrides: vec![], inserts: vec![], elements: vec![], edges: vec![], memories: vec![], computes: vec![] };
        for (i, raw) in text.lines().enumerate() {
            let words: Vec<_> = raw.split('#').next().unwrap_or("").split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            match read(&words.join(" "), line(known)).map_err(|e| fail(i + 1, column(raw, e.column), e.reason))? {
                Line::Device(n) => {
                    if device.replace(n).is_some() {
                        return Err(fail(i + 1, 0, ParseReason::Form("there are two device levels".to_string())));
                    }
                }
                Line::Level(l) => t.levels.push(l),
                Line::Override(l) => t.overrides.push(l),
                Line::Insert(l) => t.inserts.push(l),
                Line::Element(l) => t.elements.push(l),
                Line::Edge(l) => t.edges.push(l),
                Line::Memory(l) => t.memories.push(l),
                Line::Compute(l) => t.computes.push(l),
            }
        }
        t.device = device.ok_or_else(|| fail(0, 0, TopologyError::NoDevice.into()))?;
        t.levels = t.chain().map_err(|e| fail(0, 0, e.into()))?;
        t.graph().map_err(|e| fail(0, 0, e.into()))?;
        Ok(t)
    }

    /// Chains the level lines starting from the device, innermost first.
    fn chain(&self) -> Result<Vec<LevelLine>, TopologyError> {
        let mut rest = self.levels.clone();
        let mut out: Vec<LevelLine> = vec![];
        while !rest.is_empty() {
            let sub = out.last().map_or(&self.device, |l| &l.name).clone();
            let mut next = rest.iter().enumerate().filter(|(_, l)| l.sub == sub).map(|(i, _)| i);
            let i = next.next().ok_or_else(|| TopologyError::Ungrouped { below: sub.clone(), left: rest[0].to_string() })?;
            if next.next().is_some() {
                return Err(TopologyError::GroupedTwice { below: sub });
            }
            out.push(rest.remove(i));
        }
        Ok(out)
    }
}

impl MemoryLine {
    /// Reads one line, as a device program has it: `memory dram of chip  dram size=16GiB`. Spacing is free. Whether the level and the memory after
    /// `from` are there is not checked.
    pub fn read_with(text: &str, known: &Instructions) -> Result<MemoryLine, ParseReason> {
        let words: Vec<_> = text.split_whitespace().collect();
        read(&words.join(" "), preceded("memory ", cut_err(|i: &mut _| memory(known, i)))).map_err(|e| e.reason)
    }
}

/// Turns a column of the line with runs of spaces collapsed into the column of the line as written.
fn column(raw: &str, collapsed: usize) -> usize {
    let (mut seen, mut last) = (0, ' ');
    for (i, c) in raw.chars().enumerate() {
        // the first space after a word stays, all others are dropped
        if !c.is_whitespace() || !last.is_whitespace() {
            seen += 1;
        }
        if seen == collapsed {
            return i + 1;
        }
        last = c;
    }
    raw.chars().count() + 1
}

/// One line of text with runs of spaces collapsed.
fn line<'a>(known: &Instructions) -> impl Parser<&'a str, Line, ErrMode<Fail>> {
    move |i: &mut &'a str| {
        alt((
            preceded("level ", cut_err(level)),
            preceded("insert ", cut_err(insert)),
            preceded("element ", cut_err(element)),
            preceded("edge ", cut_err(edge)),
            preceded("memory ", cut_err(|i: &mut _| memory(known, i))).map(Line::Memory),
            preceded("compute ", cut_err(compute)),
            fail.context(Why::Item("a topology line, which starts with level, insert, element, edge, memory or compute")),
        ))
        .parse_next(i)
    }
}

fn level(i: &mut &str) -> Res<Line> {
    let name = name("level name").parse_next(i)?;
    if opt(" device").parse_next(i)?.is_some() {
        return Ok(Line::Device(name));
    }
    let index = after("[", terminated(num, text("]"))).parse_next(i)?;
    let ((sub, count), _, link) = (members, text(" "), link).parse_next(i)?;
    Ok(match index {
        None => Line::Level(LevelLine { name, sub, count, link, shape: shape.parse_next(i)? }),
        Some(index) => Line::Override(OverrideLine { name, index, sub, count, link }),
    })
}

/// `  ring` after the link of a level line: how its members are joined. Nothing: by a switch.
fn shape(i: &mut &str) -> Res<Shape> {
    let word = alt((" ring".value(Shape::Ring), " line".value(Shape::Line), " full".value(Shape::Full)));
    Ok(opt(word).parse_next(i)?.unwrap_or_default())
}

fn insert(i: &mut &str) -> Res<Line> {
    let (new, (sub, count), _) = (name("level name"), members, text(" in ")).parse_next(i)?;
    let (within, link) = (name("level name"), after(" ", link)).parse_next(i)?;
    Ok(Line::Insert(InsertLine { name: new, sub, count, within, link }))
}

fn element(i: &mut &str) -> Res<Line> {
    let one = |i: &mut &str| {
        if let Some(v) = var(i)? {
            return Ok(ElementIndex::Var(v));
        }
        let (lo, hi) = (num, after("..", num)).parse_next(i)?;
        Ok(hi.map_or(ElementIndex::One(lo), |hi| ElementIndex::Range(lo, hi)))
    };
    seq!(ElementLine { base: binary_name, index: index(one), _: text(" "), kind: name("element kind") }).map(Line::Element).parse_next(i)
}

fn edge(i: &mut &str) -> Res<Line> {
    seq!(EdgeLine { a: endpoint, _: dash, b: endpoint, _: text(" "), link: link, replace: after(" replace ", name("level name")) }).map(Line::Edge).parse_next(i)
}

/// ` scratch of core scratchpad size=512KiB align=64 from dram bw=32`, without the first space.
fn memory(known: &Instructions, i: &mut &str) -> Res<MemoryLine> {
    let (new, _, of, _) = (name("name of a memory"), text(" of "), name("level name"), text(" ")).parse_next(i)?;
    let at = *i;
    let kind = name("kind of memory").parse_next(i)?;
    let Some(kind) = known.memories().find(kind.as_str()) else {
        return refuse(at, Rule::F1, MemoryKindError::Unknown { name: kind.to_string(), known: known.memories().names().join(", ") });
    };
    let kib = preceded(text(" size="), size).parse_next(i)?;
    let mut keys: Vec<(Name, u64)> = vec![];
    while !i.is_empty() && !i.starts_with(" from ") {
        let at = &i[1..];
        let (_, key, _) = (text(" "), name("a key, or 'from' and a memory"), text("=")).parse_next(i)?;
        if !kind.keys().contains(&key.as_str()) || keys.iter().any(|k| k.0 == key) {
            let have = if kind.keys().is_empty() { "none".to_string() } else { kind.keys().join(", ") };
            return not(at, Rule::F1, format!("a {} can have these keys after its size, each once: {have}; found {key}", kind.name()));
        }
        keys.push((key, positive("the value of a key must be 1 or more", i)?));
    }
    keys.sort_by_key(|(k, _)| kind.keys().iter().position(|x| *x == k.as_str()));
    let from = after(" from ", seq!(From { memory: name("name of a memory"), bw: after(" bw=", bandwidth) })).parse_next(i)?;
    Ok(MemoryLine { name: new, of, kind, kib, keys, from })
}

/// `512KiB`, in KiB.
fn size(i: &mut &str) -> Res<u64> {
    let at = *i;
    let n: u64 = positive("the size of a memory must be a whole number of 1 or more", i)?;
    let unit = alt(("KiB".value(0), "MiB".value(1), "GiB".value(2))).context(Why::Item("KiB, MiB or GiB")).parse_next(i)?;
    // its bytes must be a number too
    match n.checked_mul(1 << (10 * unit)).filter(|kib| kib.checked_mul(1024).is_some()) {
        Some(kib) => Ok(kib),
        None => not(at, Rule::F1, "the size is too large".to_string()),
    }
}

/// `matmul, mul in scratch`. A file can define instructions, so a name that is not known here is not a mistake yet.
fn compute(i: &mut &str) -> Res<Line> {
    let names = |what| list(",", preceded(opt(" "), name(what)));
    seq!(ComputeLine { ops: names("name of an instruction"), _: text(" in "), memories: names("name of a memory") }).map(Line::Compute).parse_next(i)
}

// The signs that no keyboard has can be written in another way. Spaces are around them, so `x x 2` is two of a level `x`.

fn times<'a>(i: &mut &'a str) -> Res<&'a str> {
    alt((" × ", " x ")).context(Why::Item("' × ' or ' x '")).parse_next(i)
}

fn dash<'a>(i: &mut &'a str) -> Res<&'a str> {
    alt((" — ", " -- ")).context(Why::Item("' — ' or ' -- '")).parse_next(i)
}

/// ` = chip × 8`.
fn members(i: &mut &str) -> Res<(Name, usize)> {
    let (_, sub, _) = (text(" = "), name("level name"), times).parse_next(i)?;
    Ok((sub, positive("a count must be 1 or more", i)?))
}

fn positive<T: std::str::FromStr + Default + PartialEq>(why: &str, i: &mut &str) -> Res<T> {
    let at = *i;
    let n = num(i)?;
    if n == T::default() { not(at, Rule::F1, why.to_string()) } else { Ok(n) }
}

fn link(i: &mut &str) -> Res<Link> {
    seq!(Link { kind: name("link kind"), bw: after(" bw=", bandwidth) }).parse_next(i)
}

/// All up to the next space, so that an error shows the whole word.
fn bandwidth(i: &mut &str) -> Res<Bandwidth> {
    let at = *i;
    let s: &str = take_while(0.., |c: char| !c.is_whitespace()).parse_next(i)?;
    s.parse().or_else(|e| refuse(at, Rule::F1, ParseReason::Bandwidth(e)))
}

/// The indices of `[…]`. The space after a comma is optional.
fn index<'a, T>(item: impl Parser<&'a str, T, ErrMode<Fail>>) -> impl Parser<&'a str, Vec<T>, ErrMode<Fail>> {
    delimited(text("["), list(",", preceded(opt(" "), item)), text("]"))
}

/// A variable name unless it starts with a digit.
fn var(i: &mut &str) -> Res<Option<Name>> {
    if i.starts_with(|c: char| c.is_ascii_digit()) { Ok(None) } else { name("index").map(Some).parse_next(i) }
}

fn endpoint(i: &mut &str) -> Res<Endpoint> {
    let one = |i: &mut &str| {
        let start = match var(i)? {
            Some(v) => IndexStart::Var(v),
            None => IndexStart::Num(num(i)?),
        };
        let divide = repeat(0.., preceded("/", cut_err(|i: &mut _| positive::<usize>("division by 0", i)))).parse_next(i)?;
        Ok(EndIndex { start, divide })
    };
    seq!(Endpoint { base: binary_name, index: index(one) }).parse_next(i)
}

// ---------------- output ----------------

impl Display for Topology {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        writeln!(f, "level {} device", self.device)?;
        self.levels.iter().try_for_each(|l| writeln!(f, "{l}"))?;
        self.overrides.iter().try_for_each(|l| writeln!(f, "{l}"))?;
        self.inserts.iter().try_for_each(|l| writeln!(f, "{l}"))?;
        self.elements.iter().try_for_each(|l| writeln!(f, "{l}"))?;
        self.edges.iter().try_for_each(|l| writeln!(f, "{l}"))?;
        self.memories.iter().try_for_each(|l| writeln!(f, "{l}"))?;
        self.computes.iter().try_for_each(|l| writeln!(f, "{l}"))
    }
}

impl Display for Link {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "{}", self.kind)?;
        self.bw.map_or(Ok(()), |b| write!(f, " bw={b}"))
    }
}

impl Display for LevelLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "level {} = {} × {}  {}", self.name, self.sub, self.count, self.link)?;
        self.shape.word().map_or(Ok(()), |w| write!(f, "  {w}"))
    }
}

impl Display for OverrideLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "level {}[{}] = {} × {}  {}", self.name, self.index, self.sub, self.count, self.link)
    }
}

impl Display for InsertLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "insert {} = {} × {} in {}", self.name, self.sub, self.count, self.within)?;
        self.link.as_ref().map_or(Ok(()), |l| write!(f, "  {l}"))
    }
}

fn indexed<T: Display>(f: &mut Formatter, base: &BinaryName, index: &[T]) -> fmt::Result {
    write!(f, "{base}[")?;
    crate::print::list(f, index, ", ")?;
    f.write_str("]")
}

impl Display for ElementLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("element ")?;
        indexed(f, &self.base, &self.index)?;
        write!(f, " {}", self.kind)
    }
}

impl Display for ElementIndex {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            ElementIndex::One(n) => write!(f, "{n}"),
            ElementIndex::Range(a, b) => write!(f, "{a}..{b}"),
            ElementIndex::Var(v) => write!(f, "{v}"),
        }
    }
}

impl Display for EdgeLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "edge {} — {}  {}", self.a, self.b, self.link)?;
        self.replace.as_ref().map_or(Ok(()), |l| write!(f, "  replace {l}"))
    }
}

impl Display for Endpoint {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        indexed(f, &self.base, &self.index)
    }
}

impl Display for EndIndex {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match &self.start {
            IndexStart::Num(n) => write!(f, "{n}")?,
            IndexStart::Var(v) => write!(f, "{v}")?,
        }
        self.divide.iter().try_for_each(|d| write!(f, "/{d}"))
    }
}

/// The size is in the largest unit that needs no fraction.
impl Display for MemoryLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        write!(f, "memory {} of {}  {} size={}", self.name, self.of, self.kind.name(), kib(self.kib))?;
        self.keys.iter().try_for_each(|(k, n)| write!(f, " {k}={n}"))?;
        let Some(from) = &self.from else { return Ok(()) };
        write!(f, "  from {}", from.memory)?;
        from.bw.map_or(Ok(()), |b| write!(f, " bw={b}"))
    }
}

fn kib(n: u64) -> String {
    match n {
        n if n.is_multiple_of(1 << 20) => format!("{}GiB", n >> 20),
        n if n.is_multiple_of(1 << 10) => format!("{}MiB", n >> 10),
        n => format!("{n}KiB"),
    }
}

impl Display for ComputeLine {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        f.write_str("compute ")?;
        crate::print::list(f, &self.ops, ", ")?;
        f.write_str(" in ")?;
        crate::print::list(f, &self.memories, ", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_case::test_case;

    #[test_case("a b", 3 => 3; "single spaces")]
    #[test_case("a   b", 3 => 5; "the spaces between are one")]
    #[test_case("  a", 1 => 3; "the spaces before are none")]
    #[test_case("a ×  b", 5 => 6; "characters and not bytes")]
    #[test_case("ab", 9 => 3; "after the end")]
    fn columns(raw: &str, collapsed: usize) -> usize {
        column(raw, collapsed)
    }

    #[test_case("level x device\nlevel y = x x 2  bus\nlevel z = y x 3  ib", "level x device\nlevel y = x × 2  bus\nlevel z = y × 3  ib"; "a level with the name of the sign")]
    #[test_case("level a device\nlevel x = a x 4  bus\nlevel b = x x 2  ib\nlevel x[0] = a x 2  bus", "level a device\nlevel x = a × 4  bus\nlevel b = x × 2  ib\nlevel x[0] = a × 2  bus"; "a group that is different")]
    #[test_case("level a device\nlevel b = a x 4  bus\ninsert x = a x 2 in b", "level a device\nlevel b = a × 4  bus\ninsert x = a × 2 in b"; "a level between two")]
    #[test_case("level a device\nlevel b = a x 4  bus\nedge a[0] -- a[1]  c", "level a device\nlevel b = a × 4  bus\nedge a[0] — a[1]  c"; "an edge")]
    fn signs_that_can_be_typed(typed: &str, printed: &str) {
        assert_eq!(Topology::parse("t", typed).unwrap().to_string(), format!("{printed}\n"));
    }

    #[test_case("level b = a * 4  bus", "expected ' × ' or ' x ', found ' * 4 bus'"; "a star")]
    #[test_case("level b = a x4  bus", "expected ' × ' or ' x ', found ' x4 bus'"; "no space")]
    #[test_case("edge a[0] - a[1]  c", "expected ' — ' or ' -- ', found ' - a[1] c'"; "one line")]
    fn signs_that_cannot(line: &str, want: &str) {
        let e = Topology::parse("t", &format!("level a device\n{line}\n")).unwrap_err().to_string();
        assert!(e.contains(want), "{e}");
    }

    #[test]
    fn lines_print_as_they_are_read() {
        let read = |line: &str| Topology::parse("t", &format!("level chip device\nlevel node = chip × 4  nvswitch bw=900\nlevel pod = node × 2  ib\n{line}\n")).unwrap();
        let line = "level node[0] = chip × 2  ib";
        assert_eq!(read(line).overrides[0].to_string(), line);
        for line in ["insert half = chip × 2 in node", "insert half = chip × 2 in node  ib bw=5"] {
            assert_eq!(read(line).inserts[0].to_string(), line);
        }
    }
}
