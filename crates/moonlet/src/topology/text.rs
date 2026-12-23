//! Reading and canonical output of topology text.

use super::{EdgeLine, ElementIndex, ElementLine, EndIndex, Endpoint, IndexStart, InsertLine, LevelLine, Link, OverrideLine, Shape, Topology};
use crate::types::{BinaryName, Name};
use crate::error::{ParseError, ParseReason, TopologyError};
use crate::parse::{after, binary_name, list, name, not, num, read, text, Fail, Res, Why};
use crate::rule::Rule;
use std::fmt::{self, Display, Formatter};
use winnow::combinator::{alt, cut_err, delimited, fail, opt, preceded, repeat, terminated};
use winnow::error::ErrMode;
use winnow::prelude::*;
use winnow::seq;

enum Line {
    Device(Name),
    Level(LevelLine),
    Override(OverrideLine),
    Insert(InsertLine),
    Element(ElementLine),
    Edge(EdgeLine),
}

impl Topology {
    /// Reads `.topo` text. People write it by hand, so spacing, comments and line order are free, but an unknown word is an error.
    /// Lines that are fine alone but do not fit together (no such level or element) are also an error, with line number 0.
    pub fn parse(file: &str, text: &str) -> Result<Topology, ParseError> {
        let fail = |line, column, reason| ParseError { file: file.to_string(), line, column, reason, rule: Some(Rule::F1) };
        let mut device = None;
        let mut t = Topology { device: Name::new("x").unwrap(), levels: vec![], overrides: vec![], inserts: vec![], elements: vec![], edges: vec![] };
        for (i, raw) in text.lines().enumerate() {
            let words: Vec<_> = raw.split('#').next().unwrap_or("").split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            match read(&words.join(" "), line).map_err(|e| fail(i + 1, column(raw, e.column), e.reason))? {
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
            }
        }
        t.device = device.ok_or_else(|| fail(0, 0, TopologyError::NoDevice.into()))?;
        t.levels = chain(&t).map_err(|e| fail(0, 0, e.into()))?;
        t.graph().map_err(|e| fail(0, 0, e.into()))?;
        Ok(t)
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

/// Chains the level lines starting from the device, innermost first.
fn chain(t: &Topology) -> Result<Vec<LevelLine>, TopologyError> {
    let mut rest = t.levels.clone();
    let mut out: Vec<LevelLine> = vec![];
    while !rest.is_empty() {
        let sub = out.last().map_or(&t.device, |l| &l.name).clone();
        let mut next = rest.iter().enumerate().filter(|(_, l)| l.sub == sub).map(|(i, _)| i);
        let i = next.next().ok_or_else(|| TopologyError::Ungrouped { below: sub.clone(), left: rest[0].to_string() })?;
        if next.next().is_some() {
            return Err(TopologyError::GroupedTwice { below: sub });
        }
        out.push(rest.remove(i));
    }
    Ok(out)
}

/// One line of text with runs of spaces collapsed.
fn line(i: &mut &str) -> Res<Line> {
    alt((
        preceded("level ", cut_err(level)),
        preceded("insert ", cut_err(insert)),
        preceded("element ", cut_err(element)),
        preceded("edge ", cut_err(edge)),
        fail.context(Why::Item("a topology line, which starts with level, insert, element or edge")),
    ))
    .parse_next(i)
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
    seq!(EdgeLine { a: endpoint, _: text(" — "), b: endpoint, _: text(" "), link: link, replace: after(" replace ", name("level name")) }).map(Line::Edge).parse_next(i)
}

/// ` = chip × 8`.
fn members(i: &mut &str) -> Res<(Name, usize)> {
    let (_, sub, _) = (text(" = "), name("level name"), text(" × ")).parse_next(i)?;
    Ok((sub, positive("a count must be 1 or more", i)?))
}

fn positive(why: &str, i: &mut &str) -> Res<usize> {
    let at = *i;
    match num(i)? {
        0 => not(at, Rule::F1, why.to_string()),
        n => Ok(n),
    }
}

fn link(i: &mut &str) -> Res<Link> {
    seq!(Link { kind: name("link kind"), bw: after(" bw=", num) }).parse_next(i)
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
        let divide = repeat(0.., preceded("/", cut_err(|i: &mut _| positive("division by 0", i)))).parse_next(i)?;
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
        self.edges.iter().try_for_each(|l| writeln!(f, "{l}"))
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
