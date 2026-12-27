use super::print::After;
use super::mend::{mended, Mender};
use super::parse::{Broken, Fail, head, list, op_def, placed, read, Signs, value_name};
use crate::error::{OpError, ParseError, ParseReason};
use crate::ops::{Instructions, Kind, OpDef};
use crate::program::lines::Lines;
use crate::rule::Rule;
use crate::sections::{Section, SystemFile};
use crate::system::{Placed, Program, Split};
use crate::topology::Topology;
use crate::types::{Body, InstrRef, ValueName};
use std::collections::{HashMap, HashSet};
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

    /// The first column in which the next line is not `want`.
    fn differs(&self, want: &str) -> usize {
        let line = self.lines.get(self.at).unwrap_or(&"");
        1 + line.chars().zip(want.chars()).take_while(|(a, b)| a == b).count()
    }

    fn exact(&mut self, want: &str) -> Result<(), ParseError> {
        if self.lines.get(self.at) != Some(&want) {
            let what = if want.is_empty() { "a blank line".to_string() } else { format!("`{want}`") };
            return Err(self.fail(self.differs(want), format!("expected {what}")));
        }
        self.at += 1;
        Ok(())
    }

    /// The next line without its two spaces. `None` if it has none, which is the end of the section.
    fn indented(&self) -> Option<&'a str> {
        self.lines.get(self.at)?.strip_prefix("  ")
    }

    fn line<T>(&mut self, rest: &'a str, item: impl Parser<&'a str, T, ErrMode<Fail>>) -> Result<T, ParseError> {
        self.line_or(rest, item, |_, _| None)
    }

    /// `help` says what to write instead, for an error that does not say it already.
    fn line_or<T>(&mut self, rest: &'a str, item: impl Parser<&'a str, T, ErrMode<Fail>>, help: impl Fn(&Reader, &Broken) -> Option<String>) -> Result<T, ParseError> {
        let x = read(rest, item).map_err(|e| {
            let line = self.lines[self.at];
            let before = line[..line.len() - rest.len()].chars().count();
            let help = if matches!(e.reason, ParseReason::Form(_) | ParseReason::Op(OpError::Unknown { .. })) { help(self, &e) } else { None };
            let reason = match help {
                Some(help) => ParseReason::Instead { what: e.reason.to_string(), help },
                None => e.reason,
            };
            ParseError { rule: Some(e.rule), ..self.refuse(before + e.column, reason) }
        })?;
        self.at += 1;
        Ok(x)
    }

    pub(crate) fn file(mut self) -> Result<SystemFile, ParseError> {
        self.whole().map_err(|e| self.or_line_end(self.or_comment(e)))
    }

    /// What was expected in the place of a comment would not say that it has to go.
    fn or_comment(&self, e: ParseError) -> ParseError {
        let line = e.line.checked_sub(1).and_then(|k| self.lines.get(k));
        match line.and_then(|l| l.chars().position(|c| c == '#')) {
            Some(at) if e.rule == Some(Rule::F1) => {
                let what = "comments (`#`) are not allowed in a plan".to_string();
                let alone = line.is_some_and(|l| l.trim_start().starts_with('#'));
                let help = if alone { "remove this line" } else { "remove the `#`, the text after it and the spaces before it" }.to_string();
                ParseError { column: at + 1, reason: ParseReason::Instead { what, help }, ..e }
            }
            _ => e,
        }
    }

    /// A `\r` cannot be seen, so what was expected would look the same as the line.
    fn or_line_end(&self, e: ParseError) -> ParseError {
        let line = e.line.checked_sub(1).and_then(|k| self.lines.get(k)).filter(|l| l.ends_with('\r'));
        match line {
            Some(l) if e.rule == Some(Rule::F1) => {
                let what = "this line ends with CRLF, and the lines of a plan end with LF".to_string();
                let help = "save the file with the line ends LF, which an editor can change".to_string();
                ParseError { column: l.chars().count(), reason: ParseReason::Instead { what, help }, ..e }
            }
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
            return Err(self.refuse(0, self.after_return()));
        }
        let file = SystemFile { topology, ops: std::mem::take(&mut self.ops), sections };
        let order = file.order();
        for (s, first) in firsts.iter().enumerate() {
            let order: Vec<_> = order.iter().filter(|o| o.0 == s).map(|o| o.1).collect();
            if let Err(e) = self.in_order(*first, &file.sections[s].program.instrs, &order) {
                return Err(self.miswaits(&file, s, *first).unwrap_or(e));
            }
        }
        Ok(file)
    }

    /// There are lines after the last `return`.
    fn after_return(&self) -> ParseReason {
        let what = "`return` must be the last line".to_string();
        let (here, last) = (self.lines[self.at].trim(), self.lines[self.at - 1].trim());
        let is_line = here.split_once(": ").is_some_and(|(name, _)| name.contains(':') && !name.contains(' '));
        let help = match () {
            _ if here == last => "leave out this line: it is there twice".to_string(),
            _ if is_line => format!("move the line `{last}` to the end of the program"),
            _ => return ParseReason::Form(what),
        };
        ParseReason::Instead { what, help }
    }

    /// An error if `order` is not the order in which `lines` stand. The first of them is line `first` of the file.
    fn in_order(&mut self, first: usize, lines: &[Placed], order: &[usize]) -> Result<(), ParseError> {
        let Some(k) = order.iter().enumerate().position(|(k, &i)| k != i) else { return Ok(()) };
        let at = |k: usize| first + lines[..k].iter().map(|p| p.instr.height()).sum::<usize>();
        self.at = at(k);
        Err(self.refuse(0, ParseReason::Order { want: lines[order[k]].clone().into(), line: at(order[k]) + 1 }))
    }

    /// A name that is wrong or left out in an `after` changes the canonical order. Then the lines stand well, and moving one would be wrong.
    fn miswaits(&mut self, file: &SystemFile, s: usize, first: usize) -> Option<ParseError> {
        let lines = &file.sections[s].program.instrs;
        let all: HashSet<_> = file.sections[s].program.every().into_iter().map(|p| (&p.binary, &p.instr.id)).collect();
        let gone = |r: &InstrRef| r.section.is_none() && !all.contains(&(&r.binary, &r.id));
        let named = |k: usize| InstrRef { section: None, binary: lines[k].binary.clone(), id: lines[k].instr.id.clone() };
        let (mut makers, mut by_id): (HashMap<_, usize>, HashMap<_, usize>) = Default::default();
        for (k, p) in lines.iter().enumerate() {
            by_id.entry((&p.binary, &p.instr.id)).or_insert(k);
            for o in p.instr.outs() {
                makers.entry(&o.name).or_insert(k);
            }
        }
        // the values that line k reads, with the lines that make them
        let read = |k: usize| lines[k].instr.reads().into_iter().filter_map(|v| Some((v, *makers.get(v)?))).collect::<Vec<_>>();
        let after = |k: usize| lines[k].instr.after.iter().filter(|r| r.section.is_none()).filter_map(|r| by_id.get(&(&r.binary, &r.id)).copied());
        // whether line k waits for line m; nearly always it names m itself, so the first look is enough
        let waits = |k: usize, m: usize| {
            let mut seen: HashSet<usize> = after(k).collect();
            let mut stack: Vec<usize> = seen.iter().copied().collect();
            while !seen.contains(&m) {
                let Some(p) = stack.pop() else { return false };
                stack.extend(after(p).filter(|q| seen.insert(*q)));
            }
            true
        };
        let unawaited = |k: usize| read(k).into_iter().filter(|(_, m)| !waits(k, *m)).collect::<Vec<_>>();
        // only the right names put all lines in their places
        let fits = |r: &InstrRef, m: usize| {
            let mut file = file.clone();
            file.sections[s].program.instrs.iter_mut().flat_map(|p| &mut p.instr.after).filter(|x| *x == r).for_each(|x| *x = named(m));
            file.order().into_iter().filter(|o| o.0 == s).map(|o| o.1).eq(0..lines.len())
        };
        let missing = lines.iter().enumerate().find_map(|(k, p)| Some((k, p.instr.after.iter().find(|r| gone(r))?)));
        let (k, reason) = match missing {
            Some((k, r)) => {
                let makers = unawaited(k);
                // with another binary, it can be the line itself that is wrong (L5)
                let moved = makers.iter().find(|(_, m)| lines[*m].instr.id == r.id).map_or(String::new(), |(_, m)| format!(", but there is `{}`", named(*m)));
                let what = format!("`{}` waits for `{r}`, which is no instruction of this program{moved}", named(k));
                let mut right = makers.into_iter().filter(|(_, m)| lines[*m].instr.id != r.id && fits(r, *m));
                match (right.next(), right.next()) {
                    (Some((_, m)), None) => (k, ParseReason::Instead { what, help: format!("write `{}` in place of `{r}`", named(m)) }),
                    _ => (k, ParseReason::Form(what)),
                }
            }
            None => {
                let mut all = (0..lines.len()).map(|k| (k, unawaited(k))).filter(|(_, makers)| !makers.is_empty());
                let (k, makers) = all.next()?;
                let (v, m) = makers[0];
                let more = match all.count() {
                    0 => String::new(),
                    1 => ". 1 other line does not wait for what it reads either".to_string(),
                    n => format!(". {n} other lines do not wait for what they read either"),
                };
                let what = format!("`{}` reads `{v}`, but does not wait for `{}`, which makes it{more}", named(k), named(m));
                // to wait for them would be a cycle, so there is no help
                if makers.iter().any(|(_, m)| *m == k || waits(*m, k)) {
                    (k, ParseReason::Form(what))
                } else {
                    let refs = |all: Vec<(_, usize)>| all.into_iter().map(|(_, m)| named(m)).collect::<Vec<_>>();
                    (k, ParseReason::Instead { what, help: format!("write `{}`", After(&lines[k].instr.waiting_for(&refs(makers), &refs(read(k))))) })
                }
            }
        };
        self.at = first + lines[..k].iter().map(|p| p.instr.height()).sum::<usize>();
        Some(self.refuse(0, reason))
    }

    /// Reads the `op` lines and the blank line after them.
    fn definitions(&mut self) -> Result<(), ParseError> {
        while let Some(def) = self.lines.get(self.at).and_then(|l| l.strip_prefix("op ")) {
            let dtypes = self.known.dtypes();
            let def = self.line_or(def, op_def(dtypes, Signs::One), |_, e| match mended(def, |l| read(l, op_def(dtypes, Signs::One)).map(|_| ()), |_, _| vec![]) {
                Some(right) => Some(format!("write `op {right}`")),
                None => e.expected.then(|| "an `op` line looks like this: `op largest x{*, over} → {*} whole over`".to_string()),
            })?;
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

    /// Reads one program. Also gives the number of its first instruction line.
    fn section(&mut self) -> Result<(usize, Section), ParseError> {
        let head = match self.lines.get(self.at).and_then(|l| l.strip_prefix("program ")) {
            Some(rest) => Some(self.line_or(rest, head, |_, e| e.expected.then(|| "the first line of a program looks like this: `program prep on cpu[0]`".to_string()))?),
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
                let what = "expected an instruction or `return <value>` indented by two spaces";
                return Err(self.refuse(1, self.not_indented(what.to_string(), "return ", &ops, 2)));
            };
            if let Some(v) = block_end(l, "return") {
                break self.names("return", v)?;
            }
            program.instrs.push(self.instruction(l, &ops, 1)?);
        };
        Ok((first, Section { head, program, returns }))
    }

    /// The values after `word`, which is `return` or `yield`.
    fn names(&mut self, word: &str, rest: &'a str) -> Result<Vec<ValueName>, ParseError> {
        let help = |_: &Reader, e: &Broken| match mended(rest, |l| read(l, list(", ", value_name)).map(|_| ()), |_, _| vec![]) {
            Some(right) => Some(format!("write `{word} {right}`")),
            None => e.expected.then(|| format!("the line looks like this: `{word} y, z`")),
        };
        self.line_or(rest, list(", ", value_name), help)
    }

    /// Why the next line does not belong to the block. The last line of the block begins with `last`: `return` or `yield`.
    fn not_indented(&self, what: String, last: &str, ops: &[Arc<OpDef>], spaces: usize) -> ParseReason {
        let Some(line) = self.lines.get(self.at).map(|l| l.trim_start()) else { return ParseReason::Form(what) };
        if line.starts_with(last) || read(line, placed(self.known, ops)).is_ok() {
            return ParseReason::Instead { what, help: format!("begin the line with {spaces} spaces") };
        }
        ParseReason::Form(what)
    }

    /// With the lines inside of it. `line` is the next line without its indentation, which is `depth` times two spaces.
    fn instruction(&mut self, line: &'a str, ops: &[Arc<OpDef>], depth: usize) -> Result<Placed, ParseError> {
        let mut p = self.line_or(line, placed(self.known, ops), |r, e| {
            let mender = Mender { known: r.known, ops, lines: &r.lines };
            match mender.instruction(line) {
                Some(right) if right == line.trim_start() => Some(format!("begin the line with {} spaces", 2 * depth)),
                Some(right) => Some(format!("write `{right}`")),
                None => e.expected.then(|| mender.example(line)),
            }
        })?;
        if !matches!(p.instr.op.kind(), Kind::Loop { .. }) {
            return Ok(p);
        }
        let (first, indent) = (self.at, "  ".repeat(depth + 1));
        let mut lines = vec![];
        loop {
            let Some(l) = self.lines.get(self.at).and_then(|l| l.strip_prefix(&indent[..])) else {
                let what = format!("expected an instruction or `yield <value>` inside of `{}:{}`, indented by {} spaces", p.binary, p.instr.id, indent.len());
                return Err(self.refuse(1, self.not_indented(what, "yield ", ops, indent.len())));
            };
            if let Some(v) = block_end(l, "yield") {
                if lines.is_empty() {
                    return Err(self.fail(0, format!("there must be an instruction inside of `{}:{}`", p.binary, p.instr.id)));
                }
                let yields = self.names("yield", v)?;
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

/// What follows `word` in a line that begins with it. It can be nothing, which is a mistake of that line.
fn block_end<'a>(line: &'a str, word: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(word)?;
    if rest.is_empty() { Some(rest) } else { rest.strip_prefix(' ') }
}

impl Placed {
    /// Reads an instruction of a program with the lines inside of it, if there are any. All lines have the indentation that they have in a file,
    /// two spaces for the first one, and end with a newline. The line in an error is counted from 1.
    pub fn read_lines(text: &str, ops: &[Arc<OpDef>], known: &Instructions) -> Result<Placed, ParseError> {
        let mut r = Reader::new("", text, known)?;
        let Some(first) = r.indented() else { return Err(r.fail(1, "expected an instruction indented by two spaces")) };
        let p = r.instruction(first, ops, 1).map_err(|e| r.or_comment(e))?;
        if r.at < r.lines.len() { Err(r.fail(1, format!("this line is not inside of `{}:{}`", p.binary, p.instr.id))) } else { Ok(p) }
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

    #[test_case("  return x\n  chip:e1: silu x[t] → y : {t:8} f32 ^  after(chip:ld1)\n" => "`return` must be the last line\n    help: move the line `return x` to the end of the program"; "a line")]
    #[test_case("  return x\n  return x\n" => "`return` must be the last line\n    help: leave out this line: it is there twice"; "the same")]
    #[test_case("  return x\n  return y\n" => "`return` must be the last line"; "another result")]
    fn after_the_return(end: &str) -> String {
        let text = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:ld1: load x ← ext → x : {{t:8}} f32 ^
{end}"#);
        System::parse("x", &text).unwrap_err().reason.to_string()
    }

    /// The topology has a reader of its own, which counts from its own first line and does not see the indentation.
    #[test_case("  level chip device\n  level node = chip × 2  nvswitch bw=900\n  levle pod\n", (4, 3); "the third line")]
    #[test_case("  level chip device\n  level node = chip × 0  nvswitch\n", (3, 23); "within a line")]
    #[test_case("  level node = chip × 2  nvswitch\n", (1, 0); "something is missing, which is on no line")]
    #[test_case("  level chip device\n  level node = chip × 2 nvswitch\n", (3, 25); "a space is missing")]
    #[test_case("  level chip device # c\n", (2, 21); "a comment")]
    fn errors_in_the_topology_are_at_their_place(lines: &str, at: (usize, usize)) {
        let (line, column, _) = refused(&format!(r#"topology
{lines}
program
  return x
"#));
        assert_eq!((line, column), at);
    }

    /// Lines are counted from 1 in the file. The reason is the same at every place, and so is the rule.
    #[test_case("topology", "# why\ntopology", (1, 1) => "remove this line"; "before the file")]
    #[test_case("  chip:l1", "  # why\n  chip:l1", (6, 3) => "remove this line"; "between two lines")]
    #[test_case("x : {a:4} f64 ^", "x : {a:4} f64 ^  # why", (6, 44) => "remove the `#`, the text after it and the spaces before it"; "after an instruction")]
    #[test_case("return x", "return x\n  # why", (8, 3) => "remove this line"; "after the last line")]
    #[test_case("return x", "return x  # why", (7, 13) => "remove the `#`, the text after it and the spaces before it"; "within the last line")]
    #[test_case("device", "device  # why", (2, 22) => "remove the `#`, the text after it and the spaces before it"; "in the topology")]
    fn a_comment_is_called_one(from: &str, to: &str, at: (usize, usize)) -> String {
        let plan = r#"topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:l1: load x ← ext → x : {a:4} f64 ^
  return x
"#;
        assert!(System::parse("x", plan).is_ok());
        let e = System::parse("x", &plan.replacen(from, to, 1)).unwrap_err();
        assert_eq!((e.line, e.column, e.rule), (at.0, at.1, Some(Rule::F1)));
        let ParseReason::Instead { what, help } = e.reason else { panic!("{e}") };
        assert_eq!(what, "comments (`#`) are not allowed in a plan");
        help
    }

    #[test_case(|t| t.replace('\n', "\r\n"), (1, 9); "everywhere")]
    #[test_case(|t| t.replace("f64 ^\n", "f64 ^\r\n"), (6, 42); "after an instruction")]
    #[test_case(|t| t.replace("return x\n", "return x\r\n"), (7, 11); "after the last line")]
    #[test_case(|t| t.replace("nvswitch\n", "nvswitch\r\n"), (3, 34); "in the topology")]
    fn other_line_ends_are_called_so(change: fn(&str) -> String, at: (usize, usize)) {
        let plan = r#"topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:l1: load x ← ext → x : {a:4} f64 ^
  return x
"#;
        let e = System::parse("x", &change(plan)).unwrap_err();
        assert!(e.reason.to_string().starts_with("this line ends with CRLF"), "{e}");
        assert_eq!((e.line, e.column), at);
    }

    #[test]
    fn a_mistake_of_another_rule_comes_before_the_comment() {
        let e = System::parse("x", r#"topology
  level chip device
  level node = chip × 2  nvswitch

program
  chip:l1: load x ← ext → x : {a:4} f63 ^  # why
  return x
"#).unwrap_err();
        assert!(e.rule != Some(Rule::F1) && !e.to_string().contains("comments"), "{e}");
    }

    #[test]
    fn a_definition_that_is_there_already_breaks_f2() {
        let def = "op twice x{*} → {*}\n";
        assert_eq!(refused(&format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch

{def}{def}
"#)), (6, 0, Some(Rule::F2)));
    }

    const LINES: [&str; 5] = [
        "  chip:ld1: load x ← ext → x : {t:8/chip} f32",
        "  chip:e1: silu x[t/chip] → a : {t:8/chip} f32  after(chip:ld1)",
        "  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → b : {t:8} f32 ^  after(chip:e1)",
        "  chip:e2: silu b[t] → c : {t:8} f32 ^  after(nvswitch:ag1)",
        "  return c",
    ];

    /// The order is right if `after` names what the line waits for.
    #[test_case([0, 1, 2, 3], "", "" => ""; "as it should be")]
    #[test_case([0, 2, 1, 3], "", "" => "7: `chip:e1` (line 8) has to stand here in the canonical order (SPEC 1.2) / move line 8 here"; "a line in another place")]
    #[test_case([0, 1, 2, 3], "after(chip:e1)", "after(chip:e9)" => "8: `nvswitch:ag1` waits for `chip:e9`, which is no instruction of this program / write `chip:e1` in place of `chip:e9`"; "a wrong name")]
    #[test_case([0, 1, 2, 3], "  after(chip:e1)", "" => "8: `nvswitch:ag1` reads `a`, but does not wait for `chip:e1`, which makes it / write `after(chip:e1)`"; "no after")]
    #[test_case([0, 1, 2, 3], "  chip:e1:", "  ib:e1:" => "8: `nvswitch:ag1` waits for `chip:e1`, which is no instruction of this program, but there is `ib:e1`"; "the other line has another binary")]
    #[test_case([0, 2, 1, 3], "after(chip:e1)", "after(chip:e9)" => "7: `nvswitch:ag1` waits for `chip:e9`, which is no instruction of this program"; "a wrong name, and a line in another place")]
    #[test_case([0, 2, 1, 3], "  after(chip:ld1)", "" => "8: `chip:e1` reads `x`, but does not wait for `chip:ld1`, which makes it / write `after(chip:ld1)`"; "no after, and a line in another place")]
    #[test_case([0, 2, 1, 3], "  after(chip:e1)\n  chip:e1: silu x[t/chip] → a : {t:8/chip} f32  after(chip:ld1)", "\n  chip:e1: silu x[t/chip] → a : {t:8/chip} f32" => "7: `nvswitch:ag1` reads `a`, but does not wait for `chip:e1`, which makes it. 1 other line does not wait for what it reads either / write `after(chip:e1)`"; "two without after")]
    #[test_case([0, 2, 1, 3], "after(chip:e1)", "after(chip:e2)" => "7: `nvswitch:ag1` reads `a`, but does not wait for `chip:e1`, which makes it / write `after(chip:e2, chip:e1)`"; "it waits for another line")]
    #[test_case([0, 1, 2, 3], "after(chip:ld1)\n  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → b : {t:8} f32 ^  after(chip:e1)", "after(chip:ld1, nvswitch:ag1)\n  nvswitch:ag1: all_gather a group=chip axis=t order=[0 1] → b : {t:8} f32 ^" => "8: `nvswitch:ag1` reads `a`, but does not wait for `chip:e1`, which makes it"; "it would be a cycle")]
    #[test_case([0, 2, 1, 3], "silu b[t] → c : {t:8} f32 ^", "silu x[t/chip] → c : {t:8/chip} f32" => "7: `chip:e1` (line 8) has to stand here in the canonical order (SPEC 1.2) / move line 8 here"; "it waits through other lines")]
    #[test_case([0, 2, 1, 3], "nvswitch:ag1)", "nvswitch:ag1, chip:e1)" => "7: `chip:e1` (line 8) has to stand here in the canonical order (SPEC 1.2) / move line 8 here"; "an after too many")]
    fn places(order: [usize; 4], from: &str, to: &str) -> String {
        let lines: Vec<&str> = order.iter().chain(&[4]).map(|k| LINES[*k]).collect();
        let text = format!(r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900

program
{}
"#, lines.join("\n").replacen(from, to, 1));
        System::parse("t", &text).map_or_else(|e| format!("{}: {}", e.line, e.reason).replace("\n    help: ", " / "), |_| String::new())
    }
}
