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
#[test_case("examples/two-products-in-one.system.moonlet", 1, "unclear\n", "--assume chain takes it for that value"; "several instructions in one")]
#[test_case("examples/nothing.system.moonlet", 2, "", "nothing.system.moonlet"; "no such file")]
fn answers(system: &str, code: i32, first: &str, says: &str) {
    let (c, out, err) = moonlet(&["same", &example(MODEL), &example(system)]);
    assert!(c == code && out.starts_with(first) && (out + &err).contains(says), "{c} {err}");
}

/// The pieces of the devices together are what the model returns.
#[test]
fn a_result_in_pieces() {
    let folder = folder("same-pieces");
    let file = |name: &str| folder.join(name).display().to_string();
    std::fs::write(file("m.logical.moonlet"), "f(x : {t:8}):\n  y = silu(x)\n  return y\n").unwrap();
    std::fs::write(file("g.topo.moonlet"), "level chip device\nlevel node = chip × 2  nvswitch bw=900\n").unwrap();
    std::fs::write(file("p.place.moonlet"), "use m.logical.moonlet\nuse g.topo.moonlet\n\nplace f on G:\n  chip: t\n  chip: y.t\n").unwrap();
    let (code, _, err) = moonlet(&["compile", &file("p.place.moonlet"), "-o", &file("s.system.moonlet")]);
    assert_eq!((code, err.as_str()), (0, ""));
    let (code, out, _) = moonlet(&["same", &file("p.place.moonlet"), &file("s.system.moonlet")]);
    assert_eq!((code, out.as_str()), (0, "same\n  the result f is in pieces, which together are the value of the model: {t:8/chip} f32\n"));
}

#[test]
fn an_instruction_on_trust() {
    let (model, system) = (example(MODEL), example("examples/two-products-in-one.system.moonlet"));
    let (code, out, _) = moonlet(&["same", &model, &system, "--assume", "chain"]);
    assert_eq!((code, out.as_str()), (0, "same, if this is what these instructions compute, which was not checked:\n\nchain at chip:c1\n  chain(x, V, W):\n    return x *[a] V *[b] W\n"));
    let (code, out, _) = moonlet(&["same", &model, &system, "--assume", "chain", "--assume", "matmul"]);
    assert!(code == 1 && out.contains("matmul cannot be taken on trust, because it is compared"), "{out}");
}
