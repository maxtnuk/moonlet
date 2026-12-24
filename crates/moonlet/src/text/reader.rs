use super::parse::{Fail, head, list, op_def, placed, read, Signs, value_name};
use crate::error::{ParseError, ParseReason};
use crate::ops::{Instructions, Kind, OpDef};
use crate::program::lines::Lines;
use crate::rule::Rule;
use crate::sections::{Section, SystemFile};
use crate::system::{Placed, Program, Split};
use crate::topology::Topology;
use crate::types::Body;
use std::sync::Arc;
use winnow::Parser;
use winnow::error::ErrMode;

/// Consumes lines from the front.
pub(crate) struct Reader<'a> {
    file: &'a str,
    lines: Vec<&'a str>,
    /// From 0.
    at: usize,
    ops: Vec<Arc<OpDef>>,
    known: &'a Instructions,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(file: &'a str, text: &'a str, known: &'a Instructions) -> Result<Reader<'a>, ParseError> {
        let mut lines: Vec<_> = text.split('\n').collect();
        let r = Reader { file, at: lines.len() - 1, lines: vec![], ops: vec![], known };
        if lines.pop() != Some("") {
            return Err(r.fail(0, "the last line does not end with a newline"));
        }
        Ok(Reader { file, lines, at: 0, ops: vec![], known })
    }

    /// The next line is not in canonical form (F1).
    fn fail(&self, column: usize, reason: impl Into<String>) -> ParseError {
        self.refuse(column, ParseReason::Form(reason.into()))
    }

    fn refuse(&self, column: usize, reason: ParseReason) -> ParseError {
        ParseError { file: self.file.to_string(), line: self.at + 1, column, reason, rule: Some(Rule::F1) }
    }

    /// The first such column of the next line.
    fn differs(&self, want: &str) -> usize {
        let line = self.lines.get(self.at).unwrap_or(&"");
        1 + line.chars().zip(want.chars()).take_while(|(a, b)| a == b).count()
    }

    fn exact(&mut self, want: &str) -> Result<(), ParseError> {
        if self.lines.get(self.at) != Some(&want) {
            let what = if want.is_empty() { "a blank line".to_string() } else { format!("'{want}'") };
            return Err(self.fail(self.differs(want), format!("expected {what}")));
        }
        self.at += 1;
        Ok(())
    }

    /// By two spaces. `None` at the end of the section.
    fn indented(&self) -> Option<&'a str> {
        self.lines.get(self.at)?.strip_prefix("  ")
    }

    fn line<T>(&mut self, rest: &'a str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> Result<T, ParseError> {
        let x = read(rest, item).map_err(|e| {
            let line = self.lines[self.at];
            let before = line[..line.len() - rest.len()].chars().count();
            ParseError { rule: Some(e.rule), ..self.refuse(before + e.column, e.reason) }
        })?;
        self.at += 1;
        Ok(x)
    }

    pub(crate) fn file(mut self) -> Result<SystemFile, ParseError> {
        self.whole().map_err(|e| self.or_comment(e))
    }

    /// What was expected in the place of a comment would not say that it has to go.
    fn or_comment(&self, e: ParseError) -> ParseError {
        let line = e.line.checked_sub(1).and_then(|k| self.lines.get(k));
        match line.and_then(|l| l.chars().position(|c| c == '#')) {
            Some(at) if e.rule == Some(Rule::F1) => ParseError { column: at + 1, reason: ParseReason::Form("comments (#) are not allowed in a plan".to_string()), ..e },
            _ => e,
        }
    }

    fn whole(&mut self) -> Result<SystemFile, ParseError> {
        self.exact("topology")?;
        let topology = self.topology()?;
        self.exact("")?;
        self.definitions()?;
        let (mut sections, mut firsts) = (vec![], vec![]);
        loop {
            let (first, section) = self.section()?;
            firsts.push(first);
            sections.push(section);
            if !self.next_program() {
                break;
            }
            self.at += 1; // the blank line
        }
        if self.at < self.lines.len() {
            return Err(self.fail(0, "return must be the last line"));
        }
        let file = SystemFile { topology, ops: std::mem::take(&mut self.ops), sections };
        let order = file.order();
        for (s, first) in firsts.iter().enumerate() {
            let order: Vec<_> = order.iter().filter(|o| o.0 == s).map(|o| o.1).collect();
            self.in_order(*first, &file.sections[s].program.instrs, &order)?;
        }
        Ok(file)
    }

    /// The first of these is line `first`.
    fn in_order(&mut self, first: usize, lines: &[Placed], order: &[usize]) -> Result<(), ParseError> {
        let Some(k) = order.iter().enumerate().position(|(k, &i)| k != i) else { return Ok(()) };
        self.at = first + lines[..k].iter().map(|p| p.instr.height()).sum::<usize>();
        Err(self.refuse(0, ParseReason::Order { want: lines[order[k]].clone().into() }))
    }

    /// With the blank line after them.
    fn definitions(&mut self) -> Result<(), ParseError> {
        while let Some(def) = self.lines.get(self.at).and_then(|l| l.strip_prefix("op ")) {
            let def = self.line(def, op_def(self.known.dtypes(), Signs::One))?;
            if let Err(e) = self.known.declare(&mut self.ops, def) {
                self.at -= 1; // back to the line of the definition
                return Err(ParseError { rule: Some(Rule::F2), ..self.refuse(0, e.into()) });
            }
        }
        if self.ops.is_empty() { Ok(()) } else { self.exact("") }
    }

    fn next_program(&self) -> bool {
        self.lines.get(self.at) == Some(&"") && self.lines.get(self.at + 1).is_some_and(|l| l.starts_with("program"))
    }

    /// With the number of its first instruction line.
    fn section(&mut self) -> Result<(usize, Section), ParseError> {
        let head = match self.lines.get(self.at).and_then(|l| l.strip_prefix("program ")) {
            Some(rest) => Some(self.line(rest, head)?),
            None => {
                self.exact("program")?;
                None
            }
        };
        let mut program = Program::default();
        while let Some(l) = self.indented().filter(|l| Split::starts(l)) {
            program.splits.push(self.line(l, Split::parse)?);
        }
        let (first, ops) = (self.at, self.ops.clone());
        let returns = loop {
            let Some(l) = self.indented() else {
                if head.is_some() && (self.at == self.lines.len() || self.next_program()) {
                    break vec![];
                }
                return Err(self.fail(1, "expected an instruction or 'return <value>' indented by two spaces"));
            };
            if let Some(v) = l.strip_prefix("return ") {
                break self.line(v, list(", ", value_name))?;
            }
            program.instrs.push(self.instruction(l, &ops, 1)?);
        };
        Ok((first, Section { head, program, returns }))
    }

    /// With the lines inside of it. `line` is the next line without its indentation, which is `depth` times two spaces.
    fn instruction(&mut self, line: &'a str, ops: &[Arc<OpDef>], depth: usize) -> Result<Placed, ParseError> {
        let mut p = self.line(line, placed(self.known, ops))?;
        if !matches!(p.instr.op.kind(), Kind::Loop { .. }) {
            return Ok(p);
        }
        let (first, indent) = (self.at, "  ".repeat(depth + 1));
        let mut lines = vec![];
        loop {
            let Some(l) = self.lines.get(self.at).and_then(|l| l.strip_prefix(&indent[..])) else {
                return Err(self.fail(1, format!("expected an instruction or 'yield <value>' inside of {}:{}, indented by {} spaces", p.binary, p.instr.id, indent.len())));
            };
            if let Some(v) = l.strip_prefix("yield ") {
                if lines.is_empty() {
                    return Err(self.fail(0, format!("there must be an instruction inside of {}:{}", p.binary, p.instr.id)));
                }
                let yields = self.line(v, list(", ", value_name))?;
                let end = self.at;
                self.in_order(first, &lines, &Lines::in_block(p.binary.as_str(), &lines))?;
                self.at = end;
                p.instr.bodies.push(Body { lines, yields });
                return Ok(p);
            }
            lines.push(self.instruction(l, ops, depth + 1)?);
        }
    }

    fn topology(&mut self) -> Result<Topology, ParseError> {
        let first = self.at;
        let mut lines = vec![];
        while let Some(l) = self.indented() {
            if l.contains('#') {
                return Err(self.fail(0, "a comment")); // the topology reader would accept it
            }
            lines.push(l);
            self.at += 1;
        }
        let t = Topology::parse_with(self.file, &lines.join("\n"), self.known).map_err(|mut e| {
            e.line += first; // an error without a line (0) is reported at the 'topology' line
            if e.column > 0 {
                e.column += 2; // the indentation
            }
            e
        })?;
        // the topology reader tolerates spacing and line order; reject what is not canonical here
        let text = t.to_string();
        let mut want = text.lines();
        for (k, l) in lines.iter().enumerate() {
            let w = want.next();
            if w != Some(l) {
                self.at = first + k;
                let w = w.unwrap_or("(nothing)");
                return Err(self.refuse(self.differs(&format!("  {w}")), ParseReason::Spelling { want: w.to_string() }));
            }
        }
        Ok(t)
    }
}

impl Placed {
    /// Reads an instruction of a program with the lines inside of it, if there are any. All lines have the indentation that they have in a file,
    /// two spaces for the first one, and end with a newline. The line in an error is counted from 1.
    pub fn read_lines(text: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseError> {
        let mut r = Reader::new("", text, known)?;
        let Some(first) = r.indented() else { return Err(r.fail(1, "expected an instruction indented by two spaces")) };
        let p = r.instruction(first, ops, 1).map_err(|e| r.or_comment(e))?;
        if r.at < r.lines.len() { Err(r.fail(1, format!("this line is not inside of {}:{}", p.binary, p.instr.id))) } else { Ok(p) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::System;
    use test_case::test_case;

    /// Line, column and rule of the error.
    fn refused(text: &str) -> (usize, usize, Option<Rule>) {
        let e = System::parse("x", text).unwrap_err();
        (e.line, e.column, e.rule)
    }

    /// The topology has a reader of its own, which counts from its own first line and does not see the indentation.
    #[test_case("  level chip device\n  level node = chip × 2  nvswitch bw=900\n  levle pod\n", (4, 3); "the third line")]
    #[test_case("  level chip device\n  level node = chip × 0  nvswitch\n", (3, 23); "within a line")]
    #[test_case("  level node = chip × 2  nvswitch\n", (1, 0); "something is missing, which is on no line")]
    #[test_case("  level chip device\n  level node = chip × 2 nvswitch\n", (3, 25); "a space is missing")]
    #[test_case("  level chip device # c\n", (2, 21); "a comment")]
    fn errors_in_the_topology_are_at_their_place(lines: &str, at: (usize, usize)) {
        let (line, column, _) = refused(&format!("topology\n{lines}\nprogram\n  return x\n"));
        assert_eq!((line, column), at);
    }

    /// Lines are counted from 1 in the file. The reason is the same at every place, and so is the rule.
    #[test_case("topology", "# why\ntopology", (1, 1); "before the file")]
    #[test_case("  chip:l1", "  # why\n  chip:l1", (6, 3); "between two lines")]
    #[test_case("x : {a:4} f64 ^", "x : {a:4} f64 ^  # why", (6, 44); "after an instruction")]
    #[test_case("return x", "return x\n  # why", (8, 3); "after the last line")]
    #[test_case("return x", "return x  # why", (7, 13); "within the last line")]
    #[test_case("device", "device  # why", (2, 22); "in the topology")]
    fn a_comment_is_called_one(from: &str, to: &str, at: (usize, usize)) {
        let plan = "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:l1: load x ← ext → x : {a:4} f64 ^\n  return x\n";
        assert!(System::parse("x", plan).is_ok());
        let e = System::parse("x", &plan.replacen(from, to, 1)).unwrap_err();
        assert_eq!((e.line, e.column, e.rule), (at.0, at.1, Some(Rule::F1)));
        assert_eq!(e.reason, ParseReason::Form("comments (#) are not allowed in a plan".to_string()));
    }

    #[test]
    fn a_mistake_of_another_rule_comes_before_the_comment() {
        let e = System::parse("x", "topology\n  level chip device\n  level node = chip × 2  nvswitch\n\nprogram\n  chip:l1: load x ← ext → x : {a:4} f63 ^  # why\n  return x\n").unwrap_err();
        assert!(e.rule != Some(Rule::F1) && !e.to_string().contains("comments"), "{e}");
    }

    #[test]
    fn a_definition_that_is_there_already_breaks_f2() {
        let def = "op twice x{*} → {*}\n";
        assert_eq!(refused(&format!("topology\n  level chip device\n  level node = chip × 2  nvswitch\n\n{def}{def}\n")), (6, 0, Some(Rule::F2)));
    }
}
