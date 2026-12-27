//! What all test files need.
#![allow(dead_code)]

#[path = "../../../../frontend/logical/tests/common/changes.rs"]
pub mod changes;

use moonlet::Topology;
use moonlet_compile::{Placement, Plan, Problem};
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

/// The model and the topology of a placement in `tests`. Comments name them: `# model: ` and `# topology: `, with paths that begin
/// at the folder of the placement.
pub fn files_of(dir: &Path, placement: &str) -> [String; 2] {
    ["# model: ", "# topology: "].map(|w| text(&dir.join(placement.lines().find_map(|l| l.strip_prefix(w)).unwrap_or_else(|| panic!("no {w}in\n{placement}")))))
}

/// All that is said about a placement with its model and topology.
pub fn check(dir: &Path, text_of: &str) -> Result<(Plan, Vec<Problem>), Vec<Problem>> {
    let p = Placement::parse(text_of)?;
    let [model, machine] = files_of(dir, text_of);
    p.bind(&flat(&model), &topology(&machine))
}

/// A placement in a file of `tests/mistakes`.
pub struct Case {
    pub title: String,
    /// The comments of the file that name the model and the topology, if the case has none.
    pub named: String,
    pub lines: String,
}

/// The beginning of such a file, and its cases. What `mistakes.rs` has written into it is left out.
pub fn cases(file: &str) -> (String, Vec<Case>) {
    let said = |l: &str| l.strip_prefix('#').is_some_and(|l| ["^", "| ", "help: "].iter().any(|s| l.trim_start().starts_with(s)));
    let rest: String = file.lines().filter(|l| !said(l)).map(|l| format!("{l}\n")).collect();
    let mut parts = rest.split("\n--- ");
    let top = parts.next().unwrap().to_string();
    let names = |l: &str| l.starts_with("# model: ") || l.starts_with("# topology: ");
    let named: String = top.lines().filter(|l| names(l)).map(|l| format!("{l}\n")).collect();
    let case = |part: &str| {
        let (title, lines) = part.split_once('\n').unwrap();
        let named = if names(lines) { String::new() } else { named.clone() };
        Case { title: title.to_string(), named, lines: format!("{}\n", lines.trim_end()) }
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
