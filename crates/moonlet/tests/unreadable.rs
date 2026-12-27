//! Lines written as people write them who know another notation. The help gives the right line back, or an example, but never another line.

use moonlet::SystemFile;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use test_case::test_case;

fn plans(dir: &Path, all: &mut Vec<PathBuf>) {
    let mut here: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    here.sort();
    for p in here {
        if p.is_dir() { plans(&p, all) } else if p.to_string_lossy().ends_with(".system.moonlet") { all.push(p) }
    }
}

fn help(text: &str) -> Option<String> {
    let e = SystemFile::parse("t", text).err()?;
    Some(e.reason.to_string().split_once("\n    help: ").map_or(String::new(), |x| x.1.to_string()))
}

/// `least`: how many lines of the corpus have to get their text back.
#[test_case(|l| l.replace('→', "->"), 60; "an arrow in ascii")]
#[test_case(|l| l.replace('←', "<-"), 2; "an arrow to the left in ascii")]
#[test_case(|l| l.replace(", ", ","), 60; "no spaces after commas")]
#[test_case(|l| l.replace("  after(", " after("), 60; "one space before after")]
#[test_case(|l| l.replace(" : {", ": {"), 60; "no space before the colon")]
#[test_case(|l| l.replace("[", "[ "), 50; "spaces inside of brackets")]
#[test_case(|l| l.replace(" → ", " →"), 60; "no space after an arrow")]
#[test_case(|l| l.replace("over=", "over = ").replace("contract=", "contract = "), 10; "spaces around an equals sign")]
#[test_case(|l| l.replace("over=", "dim=").replace("contract=", "axes="), 10; "another name for a field")]
#[test_case(|l| l.replace(" ← ext", ""), 2; "no source of a load")]
#[test_case(|l| l.replace(" op=sum", ""), 3; "no op")]
#[test_case(|l| l.strip_suffix(')').unwrap_or(l).to_string(), 60; "no parenthesis at the end")]
#[test_case(|l| l.replacen('}', "", 1), 60; "no brace")]
#[test_case(|l| l.replacen(']', "", 1), 30; "no bracket")]
#[test_case(|l| format!("  {l}"), 60; "too far to the right")]
#[test_case(|l| l.trim_start().to_string(), 60; "no indentation")]
#[test_case(|l| format!("{l} "), 60; "a space at the end")]
fn a_line_written_in_another_way(change: fn(&str) -> String, least: usize) {
    let mut all = vec![];
    plans(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus"), &mut all);
    let (mut right, mut seen) = (0, HashMap::<String, usize>::new());
    for p in all {
        let text = fs::read_to_string(&p).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (k, line) in lines.iter().enumerate().filter(|(_, l)| l.starts_with("  ") && l.contains(" → ")) {
            let op = line.split_once(": ").unwrap().1.split(' ').next().unwrap().to_string();
            let new = change(line);
            // more lines of one instruction show nothing new
            if new == *line || *seen.entry(op.clone()).and_modify(|n| *n += 1).or_insert(1) > 3 {
                continue;
            }
            let mut broken = lines.clone();
            broken[k] = &new;
            let help = help(&(broken.join("\n") + "\n")).unwrap_or_else(|| panic!("{new} can be read"));
            if help == format!("write `{}`", line.trim_start()) || help.starts_with("begin the line with") && line.trim_start() == new.trim_start() {
                right += 1;
            } else {
                assert!(help.is_empty() || help.contains(" looks like this: "), "{}\n{new}\n{help}", p.display());
            }
        }
    }
    assert!(right >= least, "{right}");
}

const PLAN: &str = r#"topology
  level chip device
  level node = chip × 2  nvswitch

op twice x{*} → {*}

program
  chip:ld1: load x ← ext → x : {t:8} f32 ^
  chip:e1: twice x[t] → y : {t:8} f32 ^  after(chip:ld1)
  return x, y
"#;

/// The lines around the instructions, and what is said of them.
#[test_case("op twice x{*} →", "op twice x{*} ->" => "write `op twice x{*} → {*}`"; "an arrow in an op line")]
#[test_case("op twice x{*} → {*}", "op twice(x)" => "an `op` line looks like this: `op largest x{*, over} → {*} whole over`"; "an op line that is a call")]
#[test_case("program\n", "program p\n" => "the first line of a program looks like this: `program prep on cpu[0]`"; "a program without devices")]
#[test_case("return x, y", "return x,y" => "write `return x, y`"; "no space in return")]
#[test_case("return x, y", "return x y" => "the line looks like this: `return y, z`"; "no comma in return")]
#[test_case("return x, y", "return" => "the line looks like this: `return y, z`"; "return without a value")]
#[test_case("  return x, y", "return x, y" => "begin the line with 2 spaces"; "return without its indentation")]
#[test_case("  return x, y\n", "" => ""; "nothing is returned")]
#[test_case("after(chip:ld1)", "after(chip:ld1)  # why" => "remove the `#`, the text after it and the spaces before it"; "a comment")]
fn lines_around(from: &str, to: &str) -> String {
    assert_eq!(help(PLAN), None);
    help(&PLAN.replacen(from, to, 1)).unwrap()
}

/// Inside of a loop, lines begin with four spaces.
#[test_case("    chip:e1@l", "  chip:e1@l" => "begin the line with 4 spaces"; "an instruction")]
#[test_case("    yield", "  yield" => "begin the line with 4 spaces"; "the end")]
#[test_case("    chip:e1@l", "      chip:e1@l" => "begin the line with 4 spaces"; "too many")]
fn lines_of_a_loop(from: &str, to: &str) -> String {
    let text = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus/loops/layers.system.moonlet")).unwrap();
    assert!(text.contains(from));
    help(&text.replacen(from, to, 1)).unwrap()
}
