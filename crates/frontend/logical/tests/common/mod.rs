//! What several test files need.
#![allow(dead_code)]

pub mod changes;

use std::path::{Path, PathBuf};

pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

pub fn text(file: &Path) -> String {
    std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

/// The files in a folder with this end, sorted.
pub fn files(dir: &Path, end: &str) -> Vec<PathBuf> {
    let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().ends_with(end)).collect();
    all.sort();
    all
}

/// A program in a file of `tests/mistakes`.
pub struct Case {
    pub title: String,
    /// The dim and params lines of the file, if the case has no dim line at its start.
    pub shared: String,
    pub lines: String,
}

/// The beginning of such a file, and its cases. What `mistakes.rs` has written into it is left out.
pub fn cases(file: &str) -> (String, Vec<Case>) {
    let said = |l: &str| {
        let l = l.strip_prefix('#').map_or("", |l| l.trim_start());
        l.starts_with('^') || l.starts_with("| ") || l.starts_with("help: ") || l.starts_with("in ") && l.contains(", called in: ")
    };
    let rest: String = file.lines().filter(|l| !said(l)).map(|l| format!("{l}\n")).collect();
    let mut parts = rest.split("\n--- ");
    let top = parts.next().unwrap().to_string();
    let shared: String = top.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(|l| format!("{l}\n")).collect();
    let case = |part: &str| {
        let (title, lines) = part.split_once('\n').unwrap();
        let shared = if lines.starts_with("dim ") { String::new() } else { shared.clone() };
        Case { title: title.to_string(), shared, lines: format!("{}\n", lines.trim_end()) }
    };
    let all = parts.map(case).collect();
    (top, all)
}
