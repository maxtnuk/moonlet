//! So that the tables at the top of the files here stay true.

use super::walk::{Queued, Spans, Walk};
use crate::SystemFile;
use test_case::test_case;

const TOPOLOGY: &str = "topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  memory ram of chip  dram size=1MiB

program
";

/// The text block with this `# title` at the top of a file.
pub(super) fn block(file: &str, title: &str) -> String {
    let doc: String = file.lines().map_while(|l| l.strip_prefix("//!")).map(|l| format!("{}\n", l.strip_prefix(' ').unwrap_or(l))).collect();
    let (_, block) = doc.split_once(&format!("```text\n# {title}\n")).unwrap_or_else(|| panic!("no {title}"));
    block.split("```").next().unwrap().to_string()
}

fn program(file: &str, title: &str) -> SystemFile {
    let lines: String = block(file, title).lines().map(|l| format!("  {l}\n")).collect();
    SystemFile::parse("x", &format!("{TOPOLOGY}{lines}")).unwrap_or_else(|e| panic!("{e}"))
}

/// The program at the top of `mod.rs`.
pub(super) fn example() -> SystemFile {
    program(include_str!("mod.rs"), "program")
}

/// The lines of the example, as `moonlet run --overlap` does them: each after the one before it in its queue, and after those that it names.
pub(super) fn queued(file: &SystemFile) -> Vec<Queued<'_>> {
    let before: [&[usize]; 4] = [&[], &[0], &[0], &[2]];
    file.sections[0].program.instrs.iter().zip(before).map(|(line, before)| Queued { line, before, makes: true }).collect()
}

/// (line, values that are there, bytes) of every row, and whether a value stands in parentheses.
fn during(spans: &Spans, file: &SystemFile) -> Vec<String> {
    let names = ["x", "y", "u", "w"];
    let bytes = spans.during(0, &[1]);
    file.sections[0].program.instrs.iter().enumerate().map(|(i, p)| {
        let there = names.map(|n| {
            let all: Vec<_> = spans.all.iter().filter(|s| s.value.to_string() == n).collect();
            // the walk finds the first one, and the others are beside it
            let at = all.iter().position(|s| s.from <= i && i <= s.to);
            at.map_or("·".to_string(), |k| if k == 0 { all[k].each.to_string() } else { format!("({})", all[k].each) })
        });
        format!("{} {} {}", p.instr.id, there.join(" "), bytes[i])
    }).collect()
}

fn rows(file: &str, title: &str) -> Vec<String> {
    block(file, title).lines().skip(1).map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

#[test_case(include_str!("walk.rs"), "one after the other", false; "one after the other")]
#[test_case(include_str!("beside.rs"), "overlapped", true; "overlapped")]
fn what_is_there(text: &str, title: &str, overlap: bool) {
    let file = example();
    let levels = file.levels(0).unwrap();
    let count = |d: &crate::Digit| levels.count(d);
    let mut walk = Walk::new(&file.topology.memories, &count, 0);
    let lines = queued(&file);
    let returns = &file.sections[0].returns;
    let (_, spans) = if overlap {
        walk.queues(&lines, returns).unwrap();
        walk.end(&[])
    } else {
        file.sections[0].program.instrs.iter().enumerate().for_each(|(line, p)| walk.line(super::Step { line, text: p, round: p }).unwrap());
        walk.end(returns)
    };
    assert_eq!(during(&spans, &file), rows(text, title));
}

#[test]
fn steps_of_a_loop() {
    let text = include_str!("filled.rs");
    let file = program(text, "lines");
    assert_eq!(file.verify().unwrap().violations, []);
    let filled = file.filled(0).unwrap();
    let steps: Vec<String> = filled.lines().iter().map(|l| {
        let later = l.loops.iter().flat_map(|l| &l.later).map(|n| format!(" {n}")).collect::<String>();
        format!("{} {}{later}", l.id.id, l.first)
    }).collect();
    assert_eq!(steps, rows(text, "steps"));
    let at = |k| filled.at(k).map(|(l, rounds)| l.id.id.to_string() + &rounds.iter().map(|r| ["₀", "₁", "₂"][*r]).collect::<String>()).unwrap();
    let all = &filled.of(0)[0].bytes;
    let line = (0..all.len()).map(|k| format!(" {}", at(k))).collect::<String>();
    let bytes = all.iter().map(|b| format!(" {b}")).collect::<String>();
    assert_eq!([format!("line{line}"), format!("bytes{bytes}")], rows(text, "bytes")[..]);
}
