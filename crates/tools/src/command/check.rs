//! `moonlet check` and `moonlet topo`: whether files keep the rules.

use crate::read;
use crate::error::Error;
use super::args::{Args, Opt};
use super::Command;
use moonlet::{SystemFile, Topology};
use moonlet::verify::{Peak, Rule, SystemFinding};
use std::collections::BTreeMap;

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
        "whether system files keep the rules"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["[--memory] <system file> …"]
    }
    fn options(&self) -> &'static [Opt] {
        const { &[Opt::flag("--memory", "also what is in every memory when it is fullest")] }
    }
    fn more(&self) -> &'static str {
        "\
It tests that the text prints back unchanged, and applies the rules of SPEC.md. The last line is JSON.
The exit code is 1 if a rule is broken or a file cannot be read."
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let (memory, files) = (a.has("--memory"), a.some("system file")?);
        let (mut instrs, mut differ, mut errors, mut bad, mut notes) = (0, 0, 0, BTreeMap::new(), BTreeMap::new());
        let count = |to: &mut BTreeMap<Rule, usize>, found: &[SystemFinding]| found.iter().for_each(|f| *to.entry(f.rule).or_default() += 1);
        for file in files {
            let text = read(file)?;
            let s = match SystemFile::parse(file, &text) {
                Ok(s) => s,
                Err(e) => {
                    errors += 1;
                    *bad.entry(e.rule.unwrap_or(Rule::F1)).or_default() += 1;
                    println!("cannot be read, so the other rules were not checked\n  violation {:<4} {e}", e.rule.unwrap_or(Rule::F1));
                    continue;
                }
            };
            let printed = s.to_string();
            if printed != text {
                differ += 1;
                match text.lines().zip(printed.lines()).enumerate().find(|(_, (a, b))| a != b) {
                    Some((k, (_, want))) => println!("{file}:{}: prints back differently: the canonical form of this line is '{want}'", k + 1),
                    None => println!("{file}: prints back differently"),
                }
            }
            let mut r = s.verify()?;
            if memory {
                r.notes.append(&mut r.uneven);
            }
            let n = s.sections.iter().map(|s| s.program.every().len()).sum::<usize>();
            instrs += n;
            println!("{file}: {n} instructions, {} violations, {} notes", r.violations.len(), r.notes.len());
            for h in s.sections.iter().filter_map(|s| s.head.as_ref()) {
                let sent: Vec<_> = s.sent(&h.name).iter().map(|(v, by)| format!("{v} (by {by})")).collect();
                println!("  program {h} sends {}", if sent.is_empty() { "nothing".to_string() } else { sent.join(", ") });
            }
            r.violations.iter().for_each(|f| println!("  violation {f}"));
            r.notes.iter().for_each(|f| println!("  note {f}"));
            r.peaks.iter().filter(|_| memory).for_each(|p| println!("  memory {}", used(p)));
            if memory && r.peaks.is_empty() {
                let why = if s.topology.memories.is_empty() { "the topology has no memory lines" } else { "the program has violations or no instructions" };
                println!("  memory is not counted: {why}");
            }
            count(&mut bad, &r.violations);
            count(&mut notes, &r.notes);
        }
        println!(
            "{{\"files\": {}, \"instrs\": {instrs}, \"parse_errors\": {errors}, \"differ\": {differ}, \"violations\": {}, \"notes\": {}}}",
            files.len(),
            json(&bad),
            json(&notes)
        );
        Ok(bad.is_empty() && differ == 0)
    }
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

pub struct Topo;

impl Command for Topo {
    fn name(&self) -> &'static str {
        "topo"
    }
    fn about(&self) -> &'static str {
        "a topology in canonical form, with its levels and binaries"
    }
    fn usage(&self) -> &'static [&'static str] {
        &["<topology> …"]
    }
    fn run(&self, a: &Args) -> Result<bool, Error> {
        let mut ok = true;
        for file in a.some("topology")? {
            match topology(file) {
                Err(e) => {
                    ok = false;
                    println!("cannot be read: {e}");
                }
                Ok(t) => {
                    let g = t.graph()?;
                    // the levels of the graph are in the same order, and have the shape
                    let shapes = g.levels.iter().map(|l| l.shape.word().map_or(String::new(), |w| format!(" {w}")));
                    let levels: Vec<_> = t.levels()?.levels.iter().zip(shapes).map(|(l, s)| format!("{} {} {}{s}", l.name, l.count, l.link)).collect();
                    let bins: Vec<_> = g.binaries().iter().map(|b| b.to_string()).collect();
                    println!("{file}: {} elements, {} links, levels: {}; binaries: {}", g.elements.len(), g.edges.len(), levels.join(", "), bins.join(" "));
                    print!("{t}");
                }
            }
        }
        Ok(ok)
    }
}

fn topology(p: &str) -> Result<Topology, Error> {
    Ok(Topology::parse(p, &read(p)?)?)
}
