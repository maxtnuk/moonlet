//! `moonlet follow`: what it prints, and its exit code. What it finds is tested in `moonlet-follow`.

mod common;

use common::*;
use std::path::Path;
use test_case::test_case;

const SYSTEM: &str = "examples/matmul-2-chips.system.moonlet";

fn example(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(name).display().to_string()
}

#[test_case(SYSTEM, "examples/followed/right", 0, "matches, if ", ""; "matches")]
#[test_case(SYSTEM, "examples/followed/twice", 1, "different\n", "rank 0 1, matmul.py:27: all_reduce of y, which every rank has whole"; "different")]
#[test_case("examples/matmul-4-cores.system.moonlet", "examples/followed/right", 1, "unclear\n", "4 devices, and there are logs of 2 ranks"; "another number of devices")]
#[test_case("examples/matmul-2-chips-broken.system.moonlet", "examples/followed/right", 1, "unclear\n", "2 violations, so its types say nothing"; "violations")]
#[test_case(SYSTEM, "examples/followed", 2, "", "ends in .log. A program writes one for each rank"; "no logs")]
#[test_case(SYSTEM, "examples/nothing", 2, "", "examples/nothing"; "no such folder")]
fn answers(system: &str, logs: &str, code: i32, first: &str, says: &str) {
    let (c, out, err) = moonlet(&["follow", &example(system), &example(logs)]);
    assert!(c == code && out.starts_with(first) && (out.clone() + &err).contains(says), "{c} {out} {err}");
}
