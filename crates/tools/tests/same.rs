//! `moonlet same`: what it prints, and its exit code. What it finds is tested in `moonlet-same`.

mod common;

use common::*;
use std::path::Path;
use test_case::test_case;

const MODEL: &str = "examples/two-products.place.moonlet";

fn example(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(name).display().to_string()
}

#[test_case("examples/two-products.system.moonlet", 0, "same\n", ""; "the same")]
#[test_case("examples/two-products-wrong.system.moonlet", 1, "different\n", "it reads v here and u in the model"; "another value")]
#[test_case("examples/matmul-2-chips-broken.system.moonlet", 1, "unclear\n", "2 violations, so its types say nothing"; "violations")]
#[test_case("examples/prep-2-chips.system.moonlet", 1, "", "only a file with one unnamed program is supported here"; "several programs")]
#[test_case("examples/nothing.system.moonlet", 2, "", "nothing.system.moonlet"; "no such file")]
fn answers(system: &str, code: i32, first: &str, says: &str) {
    let (c, out, err) = moonlet(&["same", &example(MODEL), &example(system)]);
    assert!(c == code && out.starts_with(first) && (out + &err).contains(says), "{c} {err}");
}
