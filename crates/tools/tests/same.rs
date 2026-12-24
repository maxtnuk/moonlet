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

const RIGHT: &str = "examples/two-products.system.moonlet";

/// The kinds of the files say which of the two ways it is.
#[test_case(&[RIGHT, "examples/two-products-wrong.system.moonlet"], "two systems are compared by running both. Say with which inputs: --random 1, or --inputs <folder>"; "two systems without inputs")]
#[test_case(&[RIGHT, RIGHT, "--random", "1", "--assume", "chain"], "--assume does not go with two systems: there is no model"; "two systems and an instruction of the model")]
#[test_case(&[MODEL, RIGHT, "--random", "1"], "--random does not go with a placement: nothing is run"; "a placement and inputs")]
#[test_case(&[MODEL, RIGHT, "--tolerance", "0.1"], "--tolerance does not go with a placement: nothing is run"; "a placement and a tolerance")]
#[test_case(&["examples/two-products.logical.moonlet", RIGHT], "two-products.logical.moonlet is a model. A placement or a system file comes first, and then the system file to compare with it"; "a model")]
#[test_case(&[RIGHT, MODEL], "two-products.place.moonlet is a placement, and not a system file. The system file to compare comes last"; "the placement last")]
fn what_does_not_go_together(args: &[&str], says: &str) {
    let args: Vec<String> = args.iter().map(|a| if a.starts_with("examples/") { example(a) } else { a.to_string() }).collect();
    let (code, out, err) = moonlet(&[&["same"], &args.iter().map(|a| a.as_str()).collect::<Vec<_>>()[..]].concat());
    assert!(code == 2 && out.is_empty() && err.contains(says) && err.contains("\n  moonlet same <placement>"), "{code}: {out}{err}");
}
