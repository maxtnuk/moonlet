//! `standard.ops` holds the standard instructions that need only the axis rules. They are shown in SPEC 3.3, and are judged like
//! those that a file defines. `mistakes` compares its samples too.

#[path = "common/mod.rs"]
mod common;

use common::twins::{names, same_judgement, Differs, ALL, LINES};
use moonlet::ops::{known, Instructions};
use moonlet::verify::{Rule, SystemFinding};
use moonlet::dtype::Precision;
use moonlet::{DType, SystemFile};
use std::collections::BTreeSet;
use std::path::Path;

const SPEC: &str = include_str!("../../../docs/spec.md");

#[test]
fn the_specification_shows_the_same_lines() {
    assert!(SPEC.contains(&format!("```\n{LINES}```")), "SPEC 3.3 must have the lines of standard.ops");
}

/// All system files of the corpus and of the examples.
#[test]
fn samples_are_judged_the_same() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (mut folders, mut n) = (vec![root.join("tests/corpus"), root.join("../../examples")], 0);
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else if path.to_string_lossy().ends_with(".system.moonlet") {
                let text = std::fs::read_to_string(&path).unwrap();
                // some examples need instructions or element types that their program adds
                if SystemFile::parse("t", &text).is_ok() {
                    same_judgement(&text, &known());
                    n += 1;
                }
            }
        }
    }
    assert!(n >= 35, "only {n} files");
}

/// An element type whose values cannot be added.
struct Odd;

impl DType for Odd {
    fn name(&self) -> &str {
        "odd"
    }

    fn bytes(&self, cells: u64) -> u64 {
        cells
    }

    fn block_size(&self) -> usize {
        1
    }

    fn supports_addition(&self) -> bool {
        false
    }

    fn precision(&self) -> Precision {
        Precision::Digits(2)
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % n
    }

    fn one<'a>(&mut self, all: &[&'a str]) -> &'a str {
        all[self.below(all.len())]
    }

    /// A type, right or wrong, and how it is read. The first of `all` are the most likely.
    fn value(&mut self) -> (String, String) {
        let mut names = vec!["a", "b", "c"];
        let (mut axes, mut read) = (vec![], vec![]);
        for _ in 0..1 + self.below(3) {
            let name = names.remove(self.below(names.len()));
            let size = self.one(&["4", "4", "4", "4", "4", "4", "3▹4", "..4", "..4▹×2", "3"]);
            let split = self.one(&["", "", "", "", "/chip", "/node"]);
            axes.push(format!("{name}:{size}{split}"));
            // now and then a piece of a value that is not split
            let cut = if split.is_empty() && self.below(12) == 0 { "/chip" } else { split };
            read.push(format!("{name}{cut}"));
        }
        let elem = self.one(&["f32", "f32", "f32", "f32", "f32", "f32", "f64", "i32", "odd"]);
        let free: Vec<_> = ["chip", "node"].into_iter().filter(|d| !axes.iter().any(|a| a.ends_with(&format!("/{d}")))).collect();
        let partial = if !free.is_empty() && self.below(5) == 0 { format!(" +{}", self.one(&free)) } else { String::new() };
        (format!("{{{}}} {elem}{partial}", axes.join(", ")), read.join(", "))
    }
}

/// With `^` for each level that it does not name.
fn placed(ty: &str) -> String {
    if ty.contains('^') {
        return ty.to_string();
    }
    let free: Vec<_> = ["node", "chip"].into_iter().filter(|d| !ty.contains(&format!("/{d}")) && !ty.contains(&format!("+{d}"))).collect();
    if free.len() == 2 { format!("{ty} ^") } else { free.iter().fold(ty.to_string(), |t, d| format!("{t} ^{d}")) }
}

/// Programs of three loads and one line for each instruction, most with mistakes. The type of a result is the one that the
/// verifier asks for, or any.
#[test]
fn programs_made_at_random_are_judged_the_same() {
    let mut known = Instructions::standard();
    known.dtypes_mut().add(Odd).unwrap();
    let (mut reasons, mut right, mut wrong) = (BTreeSet::<Differs>::new(), BTreeSet::new(), BTreeSet::new());
    let mut pasted = 0;
    for seed in 0..400 {
        let mut r = Random(seed);
        let mut text = r#"topology
  level chip device
  level node = chip × 2  nvswitch bw=900
  level pod = node × 2  ib bw=50

program
"#.to_string();
        let values: Vec<_> = (0..3).map(|_| r.value()).collect();
        for (k, (ty, _)) in values.iter().enumerate() {
            text += &format!("  chip:ld{k}: load x{k} ← ext → x{k} : {}\n", placed(ty));
        }
        let loads = text.clone();
        for (k, name) in names().enumerate() {
            let mut operand = || {
                let v = r.below(3);
                format!("x{v}[{}]", values[v].1)
            };
            let operands = if ["matmul", "mul", "add", "sub", "div", "maximum", "minimum"].contains(&name) { format!("{}, {}", operand(), operand()) } else { operand() };
            let axis = r.one(&["a", "b", "c"]);
            let attrs = match name {
                "matmul" => format!(" contract={}", r.one(&["a", "b", "c", "a,b"])),
                "softmax" | "amax" | "sum" | "sumsq" => format!(" over={axis}"),
                "topk" => format!(" over={axis} k={}:{}", r.one(&["d", "d", "a"]), r.below(4) + 1),
                "rmsnorm" => format!(" over={axis} eps=1e-5"),
                "scale" | "offset" | "clamp_min" | "clamp_max" => " by=-0.5".to_string(),
                "rotate_half" => format!(" axis={axis}"),
                "select" => format!(" axis={axis} index={}", r.below(5)),
                _ => String::new(),
            };
            // the second result is like the first one, with whole numbers
            let more = |ty: &str| if name == "topk" { format!(", n{k} : {}", ["f64", "f32", "odd"].iter().fold(ty.to_string(), |t, e| t.replace(&format!("}} {e}"), "} i32"))) } else { String::new() };
            let line = |ty: &str| format!("  chip:e{k}: {name} {operands}{attrs} → y{k} : {}{}  after(chip:ld0, chip:ld1, chip:ld2)\n", placed(ty), more(&placed(ty)));
            // OP2 says what the result must be
            let mut ty = r.value().0;
            if r.below(4) != 0 {
                let file = SystemFile::parse_with("t", &format!("{loads}{}  return y{k}\n", line(&ty)), &known).unwrap_or_else(|e| panic!("{e}"));
                let found = file.verify().unwrap().violations;
                for ty in found.iter().filter_map(|f| f.help.as_deref()?.strip_prefix(&format!("write `y{k} : "))?.strip_suffix('`')) {
                    let again = SystemFile::parse_with("t", &format!("{loads}{}  return y{k}\n", line(ty)), &known).unwrap_or_else(|e| panic!("{e}"));
                    let marks = again.verify().unwrap().violations.into_iter().find(|f| f.rule == Rule::N1 && f.at.as_ref().is_some_and(|a| a.id.to_string() == format!("e{k}")) && !f.detail.contains(" is read cut as "));
                    assert!(marks.is_none(), "the help is refused: {}", marks.unwrap());
                    pasted += 1;
                }
                let here = |f: &&SystemFinding| f.at.as_ref().is_some_and(|a| a.id.to_string() == format!("e{k}")) && f.rule != Rule::DT5 && !f.detail.contains(&format!(" for n{k},"));
                if let Some((_, want)) = found.iter().filter(here).find_map(|f| f.detail.split_once(" of these inputs gives ")) {
                    ty = want.split_once(", but the line says").unwrap().0.split(" for ").next().unwrap().trim_matches('`').to_string();
                    // if there is no type to write, any element type will do
                    let end = ty.rfind('}').unwrap() + 1;
                    if ty[end..].is_empty() || ty[end..].starts_with(" +") {
                        ty.insert_str(end, " f32");
                    }
                }
            }
            text += &line(&ty);
        }
        text += "  return y0\n";
        let file = SystemFile::parse_with("t", &text, &known).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let bad: BTreeSet<_> = file.verify().unwrap().violations.iter().filter_map(|f| f.at.as_ref().map(|a| a.id.to_string())).collect();
        for (k, name) in names().enumerate() {
            if bad.contains(&format!("e{k}")) { wrong.insert(name) } else { right.insert(name) };
        }
        reasons.extend(same_judgement(&text, &known));
    }
    // or the test says little
    assert!(pasted > 500, "{pasted}");
    assert_eq!((&right, &wrong), (&names().collect(), &names().collect()));
    assert_eq!(reasons, ALL.into_iter().collect(), "a difference that does not occur");
}
