//! The sample corpus: `corpus/valid` holds programs without mistakes, `corpus/invalid` holds copies with one mistake each.
#![allow(dead_code)] // each test file uses a part of this

use moonlet::*;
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

/// Reads `valid/<name>` or `invalid/<name>`. Text that can be read must print back unchanged.
pub fn sample(name: &str) -> Result<System, ParseError> {
    let t = text(&format!("{name}.system.moonlet"));
    let s = System::parse(name, &t)?;
    assert_eq!(s.to_string(), t, "{name}");
    Ok(s)
}

pub fn valid(name: &str) -> System {
    sample(&format!("valid/{name}")).unwrap_or_else(|e| panic!("{e}"))
}

/// A program of these lines (`chip:ld1: load …`), in any order.
pub fn system(topology: Topology, lines: &[String], returns: &str) -> System {
    let instrs = lines.iter().map(|l| l.parse().unwrap_or_else(|e| panic!("{l}\n{e}"))).collect();
    System::new(topology, Program { splits: vec![], instrs }, returns.parse().unwrap())
}
