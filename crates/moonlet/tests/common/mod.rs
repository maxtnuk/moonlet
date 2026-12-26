//! The sample corpus: `corpus/valid` holds programs without mistakes. `mistakes` changes them, one mistake each.
#![allow(dead_code)] // every test file is a crate of its own, and uses only a part of this

pub mod twins;

use moonlet::{Program, System, Topology};
use std::collections::HashMap;
use std::path::Path;

pub fn text(file: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus").join(file);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// A table with a header line, as one map per row.
pub fn rows(file: &str) -> Vec<HashMap<String, String>> {
    let text = text(file);
    let mut ls = text.lines().map(|l| l.split('\t').map(str::to_string).collect::<Vec<_>>());
    let head = ls.next().unwrap();
    ls.map(|l| head.iter().cloned().zip(l).collect()).collect()
}

/// Reads `valid/<name>`. The text must print back unchanged.
pub fn valid(name: &str) -> System {
    let t = text(&format!("valid/{name}.system.moonlet"));
    let s = System::parse(name, &t).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(s.to_string(), t, "{name}");
    s
}

/// A program of these lines (`chip:ld1: load …`), in any order.
pub fn system(topology: Topology, lines: &[String], returns: &str) -> System {
    let instrs = lines.iter().map(|l| l.parse().unwrap_or_else(|e| panic!("{l}\n{e}"))).collect();
    System::new(topology, Program { splits: vec![], instrs }, vec![returns.parse().unwrap()])
}
