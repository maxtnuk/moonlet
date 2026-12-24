//! `moonlet check`: whether files keep the rules.

use crate::read;
use crate::error::Error;
use super::args::{Args, Opt};
use super::kind::Kind;
use super::Command;
use crate::model::Found;
use moonlet::error::ParseError;
use moonlet::{SystemFile, Topology};
use moonlet::verify::{Peak, Rule, SystemFinding};
use moonlet_device::read_folder;
use moonlet_split::SYSTEM;
use std::collections::BTreeMap;
use std::path::Path;

fn json(m: &BTreeMap<Rule, usize>) -> String {
    let each: Vec<_> = m.iter().map(|(r, n)| format!("\"{r}\": {n}")).collect();
    format!("{{\"n\": {}, \"rules\": {{{}}}}}", m.values().sum::<usize>(), each.join(", "))
}

pub struct Check;

impl Command for Check {
    fn name(&self) -> &'static str {
        "check"
    }
    fn about(&self) -> &'static str {
        "whether files keep the rules: models, topologies, placements, systems, and folders of split"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<file or folder> … [--memory]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::flag("--memory", "for a system, also what is in every memory when it is fullest")] }
    }
    fn more(&self) -> &'static str {
        "\
A system file must keep the rules of SPEC.md and print back unchanged. The programs of a folder must also make its system file.
A placement is checked together with its model and topology. Some mistakes are only found by moonlet compile.
The last line is JSON. The exit code is 1 if a rule is broken or a text cannot be read."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let files = a.some("file or folder")?;
        let kinds = files.iter().map(|f| Kind::of(f)).collect::<Result<Vec<_>, _>>()?;
        let memory = a.has("--memory");
        if memory && !kinds.iter().any(|k| matches!(k, Kind::System | Kind::Folder)) {
            return Err(Error::Usage { why: "--memory is for a system file or a folder of split".to_string() });
        }
        let mut c = Checked { memory, ..Checked::default() };
        for (file, kind) in files.iter().zip(&kinds) {
            match kind {
                Kind::System => c.system(file, &read(file)?)?,
                Kind::Topology => c.topology(file, &read(file)?)?,
                Kind::Model => c.found(file, |f| f.flat(file).map(|_| ()))?,
                Kind::Placement => c.found(file, |f| f.plan(file).map(|_| ()))?,
                Kind::Folder => {
                    let programs = read_folder(file)?;
                    let mut text = None;
                    c.found(file, |f| {
                        text = f.take(moonlet_split::join(&programs).map_err(Error::file(file)))?;
                        Ok(())
                    })?;
                    if let Some(text) = text {
                        c.system(&Path::new(file).join(SYSTEM).display().to_string(), &text)?;
                    }
                }
            }
        }
        println!("{}", c.json(files.len()));
        Ok(c.bad.is_empty() && c.differ == 0 && c.others.is_none_or(|o| o.0 == 0))
    }
}

/// What was found in all files.
#[derive(Default)]
struct Checked {
    memory: bool,
    instrs: usize,
    differ: usize,
    /// Files that cannot be read.
    errors: usize,
    bad: BTreeMap<Rule, usize>,
    notes: BTreeMap<Rule, usize>,
    /// Mistakes and warnings of models, placements and folders, if there was such a file. They have no rules of SPEC.md.
    others: Option<(usize, usize)>,
}

impl Checked {
    fn json(&self, files: usize) -> String {
        let others = self.others.map_or(String::new(), |(m, w)| format!(", \"mistakes\": {m}, \"warnings\": {w}"));
        format!(
            "{{\"files\": {files}, \"instrs\": {}, \"parse_errors\": {}, \"differ\": {}, \"violations\": {}, \"notes\": {}{others}}}",
            self.instrs, self.errors, self.differ, json(&self.bad), json(&self.notes)
        )
    }

    fn unreadable(&mut self, e: &ParseError) {
        self.errors += 1;
        let rule = e.rule.unwrap_or(Rule::F1);
        *self.bad.entry(rule).or_default() += 1;
        println!("cannot be read, so the other rules were not checked\n  violation {rule:<4} {e}");
    }

    fn found(&mut self, file: &str, look: impl FnOnce(&mut Found) -> Result<(), Error>) -> Result<(), Error> {
        let mut f = Found::default();
        look(&mut f)?;
        println!("{file}: {} mistakes, {} warnings", f.mistakes, f.warnings);
        f.shown.iter().for_each(|text| println!("{text}"));
        let (m, w) = self.others.unwrap_or_default();
        self.others = Some((m + f.mistakes, w + f.warnings));
        Ok(())
    }

    fn topology(&mut self, file: &str, text: &str) -> Result<(), Error> {
        match Topology::parse(file, text) {
            Ok(t) => {
                let g = t.graph()?;
                println!("{file}: {} elements, {} links, 0 violations", g.elements.len(), g.edges.len());
            }
            Err(e) => self.unreadable(&e),
        }
        Ok(())
    }

    fn system(&mut self, file: &str, text: &str) -> Result<(), Error> {
        let s = match SystemFile::parse(file, text) {
            Ok(s) => s,
            Err(e) => {
                self.unreadable(&e);
                return Ok(());
            }
        };
        let printed = s.to_string();
        if printed != text {
            self.differ += 1;
            match text.lines().zip(printed.lines()).enumerate().find(|(_, (a, b))| a != b) {
                Some((k, (_, want))) => println!("{file}:{}: prints back differently: the canonical form of this line is '{want}'", k + 1),
                None => println!("{file}: prints back differently"),
            }
        }
        let mut r = s.verify()?;
        if self.memory {
            r.notes.append(&mut r.uneven);
        }
        let n = s.sections.iter().map(|s| s.program.every().len()).sum::<usize>();
        self.instrs += n;
        println!("{file}: {n} instructions, {} violations, {} notes", r.violations.len(), r.notes.len());
        for h in s.sections.iter().filter_map(|s| s.head.as_ref()) {
            let sent: Vec<_> = s.sent(&h.name).iter().map(|(v, by)| format!("{v} (by {by})")).collect();
            println!("  program {h} sends {}", if sent.is_empty() { "nothing".to_string() } else { sent.join(", ") });
        }
        r.violations.iter().for_each(|f| println!("  violation {f}"));
        r.notes.iter().for_each(|f| println!("  note {f}"));
        r.peaks.iter().filter(|_| self.memory).for_each(|p| println!("  memory {}", used(p)));
        if self.memory && r.peaks.is_empty() {
            let why = if s.topology.memories.is_empty() { "the topology has no memory lines" } else { "the program has violations or no instructions" };
            println!("  memory is not counted: {why}");
        }
        count(&mut self.bad, &r.violations);
        count(&mut self.notes, &r.notes);
        Ok(())
    }
}

fn count(to: &mut BTreeMap<Rule, usize>, found: &[SystemFinding]) {
    found.iter().for_each(|f| *to.entry(f.rule).or_default() += 1);
}

/// `scratch: 589824 of 524288 bytes at core:m1 (line 13): product.s 262144, W.s 262144, x.s 65536`
fn used(p: &Peak) -> String {
    let of: String = p.of.iter().map(|c| format!(" {c}")).collect();
    let values = p.values.iter().map(|v| {
        let part = if v.cut { "part of " } else { "" };
        format!("{part}{} {}", v.value, if v.devices > 1 { format!("{} × {}", v.devices, v.each) } else { v.each.to_string() })
    });
    format!("{}{of}: {} of {} bytes at {} (line {}): {}", p.memory, p.bytes, p.size, p.round, p.line, values.collect::<Vec<_>>().join(", "))
}
