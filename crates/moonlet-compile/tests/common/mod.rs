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

/// The placements in a folder, sorted.
pub fn placements(dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().ends_with(".place.moonlet")).collect();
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
