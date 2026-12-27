//! `moonlet check`: whether files keep the rules.

use crate::read;
use crate::bundle::{wanted, Call, Folder, Lack, Part, Pool, PLACE, PLACEMENT, TOPO, TOPOLOGY};
use crate::error::Error;
use super::args::{Args, Opt};
use super::kind::Kind;
use super::Command;
use crate::model::{Found, Sources, TextFile};
use crate::say::{self, say, Say, JSON};
use moonlet::error::ParseError;
use moonlet::{counted, SystemFile, Topology};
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
        "whether files keep the rules: models, topologies, placements, plans, and folders of split"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<file or folder> … [--memory] [--json]", "<folder> [--topo <name>] [--place <name>] [--json]"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::flag("--memory", "for a plan, also what is in every memory when it is fullest"), TOPO, PLACE, say::OPTION] }
    }
    fn more(&self) -> &'static str {
        "\
A plan must keep the rules of docs/spec.md and docs/spec/provisional.md, and print back unchanged. The programs of a folder must also make its plan.
A folder with a model, topologies and placements: all of them, and that every placement fits one of the topologies. --topo and --place pick some.
A placement is checked with the model and the topologies that are given with it. Some mistakes are only found by moonlet compile.
The exit code is 1 if a rule is broken or a text cannot be read."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let files = a.some("file or folder")?;
        let kinds = files.iter().map(|f| Kind::of(f)).collect::<Result<Vec<_>, _>>()?;
        if let Some((file, kind)) = files.iter().zip(&kinds).find(|(_, k)| **k == Kind::Run) {
            return Err(Error::OtherKind { file: file.clone(), kind: kind.name(), wanted: "something to check. moonlet follow compares it with a plan" });
        }
        let memory = a.has("--memory");
        if memory && !kinds.iter().any(|k| matches!(k, Kind::System | Kind::Folder)) {
            return Err(Error::Usage { why: "`--memory` is for a plan or a folder of split".to_string() });
        }
        let mut c = Checked { memory, say: Say { json: a.has(JSON) }, ..Checked::default() };
        let named = [TOPOLOGY, PLACEMENT].into_iter().find(|o| a.given(o));
        if let Some(o) = named.filter(|_| files.len() > 1 || kinds[0] != Kind::Bundle) {
            return Err(Error::Usage { why: format!("`{o}` is for one folder with a model, topologies and placements") });
        }
        // the files that were given themselves are together like those of a folder
        let mut loose = Pool::default();
        files.iter().zip(&kinds).filter(|(_, k)| matches!(k, Kind::Model | Kind::Topology | Kind::Placement)).for_each(|(f, _)| loose.add(f));
        let mut count = 0;
        for (file, kind) in files.iter().zip(&kinds) {
            let call = Call { command: self.name(), args: a, paths: vec![file] };
            count += if *kind == Kind::Bundle { c.folder(&call)? } else { 1 };
            match kind {
                Kind::System => c.system(file, &read(file)?)?,
                Kind::Topology => c.topology(file, &read(file)?)?,
                Kind::Model => c.found(file, |f| f.flat(file).map(|_| ()))?,
                Kind::Placement if loose.missing().is_empty() => match unreadable(&loose)? {
                    Some(other) => say!(c.say, "{file}: not checked, because of the mistakes in {other}"),
                    None => c.placement(file, &loose)?,
                },
                Kind::Placement => c.placement_alone(file, &call)?,
                Kind::Folder => c.programs(file)?,
                Kind::Bundle => {}
                Kind::Run => unreachable!("it is refused above"),
            }
        }
        c.total(count);
        c.say.json(|| c.json(count));
        Ok(c.bad.is_empty() && c.differ == 0 && c.others.is_none_or(|o| o.0 == 0))
    }
}

/// A model or topology that cannot be read. Its mistakes would be said again for every placement.
fn unreadable(pool: &Pool) -> Result<Option<&str>, Error> {
    for m in pool.of(Part::Model) {
        if Found::default().flat(&m.path)?.is_none() {
            return Ok(Some(&m.path));
        }
    }
    for t in pool.of(Part::Topology) {
        if Topology::parse(&t.path, &read(&t.path)?).is_err() {
            return Ok(Some(&t.path));
        }
    }
    Ok(None)
}

#[derive(Default)]
struct Checked {
    memory: bool,
    say: Say,
    instrs: usize,
    differ: usize,
    /// Files that cannot be read.
    errors: usize,
    bad: BTreeMap<Rule, usize>,
    notes: BTreeMap<Rule, usize>,
    /// Mistakes and warnings, if there was a file without rules in docs/spec.md: a model, a placement or a folder.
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

    /// For one file, its own line says it already.
    fn total(&self, files: usize) {
        if files < 2 {
            return;
        }
        let sum = |of: &BTreeMap<Rule, usize>| of.values().sum::<usize>();
        let others = self.others.map_or(String::new(), |(m, w)| format!(", {}, {}", counted(m, "mistake"), counted(w, "warning")));
        let differ = if self.differ > 0 { format!(", {} printed back differently", self.differ) } else { String::new() };
        say!(self.say, "{}: {}, {}{others}{differ}", counted(files, "file"), counted(sum(&self.bad), "violation"), counted(sum(&self.notes), "note"));
    }

    fn unreadable(&mut self, e: &ParseError) {
        self.errors += 1;
        let rule = e.rule.unwrap_or(Rule::F1);
        *self.bad.entry(rule).or_default() += 1;
        say!(self.say, "cannot be read, so the other rules were not checked\n  violation {rule:<4} {e}");
    }

    fn found(&mut self, file: &str, look: impl FnOnce(&mut Found) -> Result<(), Error>) -> Result<(), Error> {
        let mut f = Found::default();
        look(&mut f)?;
        self.say(file, &f, "");
        Ok(())
    }

    fn say(&mut self, file: &str, f: &Found, more: &str) {
        say!(self.say, "{file}: {}, {}{more}", counted(f.mistakes, "mistake"), counted(f.warnings, "warning"));
        f.shown.iter().for_each(|text| say!(self.say, "{text}"));
        self.count(f.mistakes, f.warnings);
    }

    fn count(&mut self, mistakes: usize, warnings: usize) {
        let (m, w) = self.others.unwrap_or_default();
        self.others = Some((m + mistakes, w + warnings));
    }

    /// Checks a folder with a model, topologies and placements. Returns the number of its files.
    fn folder(&mut self, call: &Call) -> Result<usize, Error> {
        let folder = Folder::read(call.paths[0])?;
        let wanted = wanted(call.args);
        let open = folder.pool.open(wanted);
        let files = |part: Part| open.of(part).iter().map(|e| e.path.as_str());
        let mut readable = true;
        for f in files(Part::Model) {
            self.found(f, |found| {
                readable &= found.flat(f)?.is_some();
                Ok(())
            })?;
        }
        for f in files(Part::Topology) {
            let before = self.errors;
            self.topology(f, &read(f)?)?;
            readable &= self.errors == before;
        }
        // several topologies or placements are no mistake here
        let lacks: Vec<_> = folder.pool.pick(wanted).err().unwrap_or_default().into_iter().filter(|l| !matches!(l, Lack::Several(_))).collect();
        if !lacks.is_empty() {
            self.open(&folder.path, &call.unclear(&folder, &lacks));
            return Ok(Part::ALL.iter().map(|p| open.of(*p).len()).sum());
        }
        for f in files(Part::Placement) {
            if !readable {
                say!(self.say, "{f}: not checked, because of the mistakes above");
                continue;
            }
            self.placement(f, &open)?;
        }
        Ok(Part::ALL.iter().map(|p| open.of(*p).len()).sum())
    }

    /// Notes that nobody can tell what a file or folder means. The next files are checked all the same.
    fn open(&mut self, file: &str, why: &Error) {
        self.say(file, &Found { mistakes: 1, shown: vec![why.to_string()], ..Found::default() }, "");
    }

    fn placement_alone(&mut self, file: &str, call: &Call) -> Result<(), Error> {
        let mut f = Found::default();
        match f.take(TextFile::read(file.to_string()).and_then(|t| t.placement()))? {
            Some(_) => self.open(file, &call.sources().err().expect("it is alone")),
            None => self.say(file, &f, ""),
        }
        Ok(())
    }

    /// A folder of `split`.
    fn programs(&mut self, folder: &str) -> Result<(), Error> {
        let programs = read_folder(folder)?;
        let mut text = None;
        self.found(folder, |f| {
            text = f.take(moonlet_split::join(&programs).map_err(Error::file(folder)))?;
            Ok(())
        })?;
        match text {
            Some(text) => self.system(&Path::new(folder).join(SYSTEM).display().to_string(), &text),
            None => Ok(()),
        }
    }

    /// A placement needs to fit only one of the topologies.
    fn placement(&mut self, file: &str, pool: &Pool) -> Result<(), Error> {
        let place = pool.of(Part::Placement).iter().find(|e| e.path == file).expect("it is one of them");
        let mut all = vec![];
        for m in pool.of(Part::Model) {
            for t in pool.of(Part::Topology) {
                let mut f = Found { model_told: true, ..Found::default() };
                f.plan(Sources::of(&[m.clone(), t.clone(), place.clone()]))?;
                all.push((t, f));
            }
        }
        let fit: Vec<&str> = all.iter().filter(|(_, f)| f.mistakes == 0).map(|(t, _)| t.name.as_str()).collect();
        // what is wrong with one is not wrong with the others
        if all.len() > 1 && fit.is_empty() {
            let each = all.iter().map(|(t, f)| format!("  with {}: {}", t.path, f.shown.first().map_or(String::new(), |s| s.replace('\n', "\n    "))));
            let shown = format!("{file}: 1 mistake, 0 warnings\nit fits none of the topologies\n{}", each.collect::<Vec<_>>().join("\n"));
            say!(self.say, "{shown}");
            self.count(1, 0);
            return Ok(());
        }
        let on = if all.len() > 1 { format!(", fits {}", fit.join(", ")) } else { String::new() };
        let (_, f) = all.into_iter().reduce(|a, b| if a.1.mistakes > 0 { b } else { a }).expect("nothing is missing");
        self.say(file, &f, &on);
        Ok(())
    }

    fn topology(&mut self, file: &str, text: &str) -> Result<(), Error> {
        match Topology::parse(file, text) {
            Ok(t) => {
                let g = t.graph()?;
                say!(self.say, "{file}: {}, {}, 0 violations", counted(g.elements.len(), "element"), counted(g.edges.len(), "link"));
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
                Some((k, (_, want))) => say!(self.say, "{file}:{}: prints back differently: the canonical form of this line is `{want}`", k + 1),
                None => say!(self.say, "{file}: prints back differently"),
            }
        }
        let mut r = s.verify()?;
        if self.memory {
            r.notes.append(&mut r.uneven);
        }
        let n = s.sections.iter().map(|s| s.program.every().len()).sum::<usize>();
        self.instrs += n;
        say!(self.say, "{file}: {}, {}, {}", counted(n, "instruction"), counted(r.violations.len(), "violation"), counted(r.notes.len(), "note"));
        for h in s.sections.iter().filter_map(|s| s.head.as_ref()) {
            let sent: Vec<_> = s.sent(&h.name).iter().map(|(v, by)| format!("`{v}` (by {by})")).collect();
            say!(self.say, "  program {h} sends {}", if sent.is_empty() { "nothing".to_string() } else { sent.join(", ") });
        }
        r.violations.iter().for_each(|f| say!(self.say, "  violation {f}"));
        if r.following > 0 {
            let from = if r.violations.len() == r.following + 1 { "the first" } else { "the others" };
            say!(self.say, "  {} of these can come from {from}", r.following);
        }
        r.notes.iter().for_each(|f| say!(self.say, "  note {f}"));
        r.peaks.iter().filter(|_| self.memory).for_each(|p| say!(self.say, "  memory {}", used(p)));
        if self.memory && r.peaks.is_empty() {
            let why = if s.topology.memories.is_empty() { "the topology has no memory lines" } else { "the program has violations or no instructions" };
            say!(self.say, "  memory is not counted: {why}");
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
