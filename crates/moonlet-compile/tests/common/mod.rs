//! What all test files need.
#![allow(dead_code)]

use moonlet::Topology;
use moonlet_compile::{bind, Placement, Plan, Problem};
use moonlet_logical::{flatten, File, Flat, Options};
use std::path::{Path, PathBuf};

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

pub fn text(file: &Path) -> String {
    std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

pub fn flat(text: &str) -> Flat {
    flatten(&File::parse(text).unwrap_or_else(|p| panic!("{p:?}\n{text}")), Options::default()).unwrap_or_else(|p| panic!("{p:?}\n{text}")).0
}

pub fn topology(text: &str) -> Topology {
    Topology::parse("t", text).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

pub fn shown(all: &[Problem], text: &str) -> String {
    all.iter().map(|p| p.show("x", text)).collect()
}

/// All that `placement` says about the files that it uses.
pub fn check(dir: &Path, text_of: &str) -> Result<(Plan, Vec<Problem>), Vec<Problem>> {
    let p = Placement::parse(text_of)?;
    let uses = p.uses.clone().expect("it has use lines");
    bind(&p, &flat(&text(&dir.join(&uses.logical.file))), &topology(&text(&dir.join(&uses.topology.file))))
}

/// A placement in a file of `tests/mistakes`.
pub struct Case {
    pub title: String,
    /// The use lines of the file, if the case has none.
    pub uses: String,
    pub lines: String,
}

/// The beginning of such a file, and its cases. What `mistakes.rs` has written into it is left out.
pub fn cases(file: &str) -> (String, Vec<Case>) {
    let said = |l: &str| l.strip_prefix('#').is_some_and(|l| ["^", "help: "].iter().any(|s| l.trim_start().starts_with(s)));
    let rest: String = file.lines().filter(|l| !said(l)).map(|l| format!("{l}\n")).collect();
    let mut parts = rest.split("\n--- ");
    let top = parts.next().unwrap().to_string();
    let uses: String = top.lines().filter(|l| l.starts_with("use ")).map(|l| format!("{l}\n")).collect();
    let case = |part: &str| {
        let (title, lines) = part.split_once('\n').unwrap();
        let uses = if lines.starts_with("use ") { String::new() } else { uses.clone() };
        Case { title: title.to_string(), uses, lines: format!("{}\n", lines.trim_end()) }
    };
    let all = parts.map(case).collect();
    (top, all)
}

/// The placements in a folder, sorted.
pub fn placements(dir: &Path) -> Vec<PathBuf> {
    files(dir, ".place.moonlet")
}

pub fn files(dir: &Path, end: &str) -> Vec<PathBuf> {
    let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().ends_with(end)).collect();
    all.sort();
    all
}

pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n.max(1) as u64) as usize
    }
}
